"""GRPO post-training of an OCSR checkpoint with a chemistry reward (#156).

    # Week 2 of the issue (GPU node): ~5k VERDICT-PMC train images, group size 8, KL to v2 A
    python scripts/grpo_finetune.py --ckpt checkpoints/ouroboros-v2-A.pt \
        --train-shards real/pmc_train --train-split train --max-train 5000 \
        --anchor-smiles anchor_pool.txt --val-shards real/pmc_val --val-split val \
        --group-size 8 --kl-coef 0.04 --steps 2000 --eval-every 250 --out runs/grpo-v2A

    # CPU smoke run on synthetic renders only (no real data needed)
    python scripts/grpo_finetune.py --ckpt checkpoints/ouroboros-v2-A.pt \
        --synthetic-smiles smiles.txt --steps 2 --batch-size 1 --group-size 4 --out /tmp/grpo

Training images come from labelled shards (``--train-shards``/``--train-split``; evaluation
splits and frozen test paths are refused) or are rendered on the fly from ``--synthetic-smiles``.
The supervised anchor batch is rendered from ``--anchor-smiles`` (defaults to the synthetic
pool). Checkpoints are selected on the ``select`` half of the validation shards only
(``ouroboros.train.grpo_data.val_half``): the score is greedy strict exact on ``has_stereo``,
and a candidate is only eligible while its overall exact on that half stays within
``--max-overall-drop`` of the starting checkpoint. The ``report`` half is never read here.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts.* however invoked

from ouroboros.data.loader import ShardDataset
from ouroboros.eval.metrics import aggregate, score_pair
from ouroboros.train.grpo import (
    GRPOConfig,
    decoder_parameters,
    frozen_reference,
    grpo_step,
)
from ouroboros.train.grpo_data import (
    SyntheticAnchor,
    check_training_source,
    encode_batch,
    val_half,
)
from ouroboros.train.grpo_reward import RewardWeights, make_reward_fn


def _read_smiles(path: str | None) -> list[str]:
    if not path:
        return []
    return [ln.split()[0] for ln in Path(path).read_text().splitlines() if ln.strip()]


@torch.no_grad()
def evaluate_select_half(model, ds: ShardDataset, idx: list[int], batch_size: int = 16) -> dict:
    """Greedy exact on the ``select`` half: overall and on the ``has_stereo`` group."""
    model.eval()
    scores = []
    for start in range(0, len(idx), batch_size):
        chunk = idx[start : start + batch_size]
        preds = model.generate(torch.stack([ds[i]["image"] for i in chunk]))
        for i, p in zip(chunk, preds, strict=True):
            try:
                scores.append(score_pair(p, ds.meta(i)["smiles"]))
            except ValueError:
                continue
    agg = aggregate(scores)
    return {
        "n": agg.get("n", 0),
        "exact": float(agg.get("exact", float("nan"))),
        "has_stereo_n": agg.get("n_with_stereo", 0),
        "has_stereo_exact": float(agg.get("exact_on_stereo_subset", float("nan"))),
    }


def save_checkpoint(path: Path, model, cfg: dict, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": cfg, "vocab": model.tokenizer.itos, "model": model.state_dict(), **extra}, path
    )


def main(argv=None) -> int:
    from scripts.predict_real import load_checkpoint

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train-shards", default=None)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--synthetic-smiles", default=None)
    ap.add_argument("--anchor-smiles", default=None)
    ap.add_argument("--anchor-batch", type=int, default=4)
    ap.add_argument("--val-shards", default=None)
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument(
        "--advantage-mode",
        choices=("group_std", "group_mean", "group_std_floor"),
        default="group_std_floor",
    )
    ap.add_argument("--adv-std-floor", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl-coef", type=float, default=0.04)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--anchor-weight", type=float, default=0.1)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--reward", choices=["week2", "full"], default="week2")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--max-overall-drop", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if not a.train_shards and not a.synthetic_smiles:
        ap.error("need --train-shards or --synthetic-smiles")
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, cfg = load_checkpoint(a.ckpt, dev)
    size = cfg["data"]["image_size"]
    reference = frozen_reference(policy)
    params = decoder_parameters(policy)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    gcfg = GRPOConfig(
        group_size=a.group_size,
        temperature=a.temperature,
        advantage_mode=a.advantage_mode,
        adv_std_floor=a.adv_std_floor,
        clip_eps=a.clip_eps,
        kl_coef=a.kl_coef,
        anchor_weight=a.anchor_weight,
        label_smoothing=a.label_smoothing,
    )
    reward_fn = make_reward_fn(getattr(RewardWeights, a.reward)())

    train_ds = None
    if a.train_shards:
        try:
            check_training_source(a.train_shards, a.train_split)
        except ValueError as exc:
            ap.error(str(exc))
        train_ds = ShardDataset(a.train_shards, a.train_split, image_size=size,
                                max_samples=a.max_train)
    synth_pool = _read_smiles(a.synthetic_smiles)
    synth = SyntheticAnchor(synth_pool, size, seed=a.seed) if synth_pool else None
    anchor_pool = _read_smiles(a.anchor_smiles) or synth_pool
    anchor = (
        SyntheticAnchor(anchor_pool, size, seed=a.seed + 1)
        if anchor_pool and a.anchor_weight > 0
        else None
    )

    val_ds, val_idx = None, []
    if a.val_shards:
        if "frozen-test" in a.val_shards or a.val_split == "test":
            ap.error("checkpoint selection uses validation shards only")
        val_ds = ShardDataset(a.val_shards, a.val_split, image_size=size)
        val_idx = [i for i in range(len(val_ds))
                   if val_half(str(val_ds.meta(i).get("id", i))) == "select"][: a.val_limit]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("a")
    history = []
    base = evaluate_select_half(policy, val_ds, val_idx) if val_ds is not None else None
    best = {"step": 0, **(base or {})}
    if base is not None:
        log.write(json.dumps({"step": 0, "eval": base}) + "\n")
    t0 = time.time()
    for step in range(1, a.steps + 1):
        if train_ds is not None:
            pick = [rng.randrange(len(train_ds)) for _ in range(a.batch_size)]
            images = torch.stack([train_ds[i]["image"] for i in pick])
            golds = [train_ds.meta(i)["smiles"] for i in pick]
        else:
            images, golds = synth.sample(a.batch_size)
        anchor_batch = None
        if anchor is not None:
            a_img, a_smi = anchor.sample(a.anchor_batch)
            anchor_batch = (a_img.to(dev), encode_batch(policy.tokenizer, a_smi).to(dev))
        stats = grpo_step(policy, reference, images.to(dev), golds, reward_fn, opt, gcfg,
                          anchor=anchor_batch)
        stats["step"], stats["seconds"] = step, round(time.time() - t0, 1)
        history.append(stats)
        log.write(json.dumps(stats) + "\n")
        log.flush()
        print(json.dumps(stats), flush=True)
        if val_ds is not None and (step % a.eval_every == 0 or step == a.steps):
            ev = evaluate_select_half(policy, val_ds, val_idx)
            log.write(json.dumps({"step": step, "eval": ev}) + "\n")
            eligible = ev["exact"] >= base["exact"] - a.max_overall_drop
            if eligible and ev["has_stereo_exact"] > best.get("has_stereo_exact", -1.0):
                best = {"step": step, **ev}
                save_checkpoint(out / "best.pt", policy, cfg, {"grpo": {"step": step, **ev}})
    save_checkpoint(out / "last.pt", policy, cfg, {"grpo": {"step": a.steps}})
    summary = {
        "ckpt": a.ckpt,
        "steps": a.steps,
        "group_size": a.group_size,
        "kl_coef": a.kl_coef,
        "reward": a.reward,
        "baseline_select_half": base,
        "best_select_half": best if base is not None else None,
        "final_reward_mean": history[-1]["reward_mean"] if history else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log.close()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
