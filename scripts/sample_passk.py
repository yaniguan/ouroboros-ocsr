"""Measure the reward ceiling for GRPO: pass@k of temperature samples on real val shards (#156).

    OMP_NUM_THREADS=1 python scripts/sample_passk.py --ckpt checkpoints/ouroboros-v2-A.pt \
        --shards real/pmc_val --split val --subset has_stereo --num-samples 16 --temperature 1.0 \
        --out benchmarks/grpo-passk/pmc_val_has_stereo_v2A_T1.0_n16.json

For every selected image the script decodes greedily once and samples ``--num-samples``
sequences from the KV-cached decoder, then reports pass@k (unbiased estimator) for strict exact,
stereo-free exact and "stereo-F1 == 1" (``ouroboros.train.grpo_reward.summarize_groups``), the
greedy scores of the same images, the mean and best-of-group reward and the share of groups whose
rewards are all equal (no GRPO signal). With ``--beam K`` it also reports the same statistics
over the beam ``K``-best list, i.e. beam n-best reranked by the gold-aware reward (an oracle).

``--subset has_stereo`` keeps images whose gold defines at least one stereo element (the
``has_stereo`` group of ``scripts/eval_predictions.py``); ``--half select|report`` keeps one
deterministic half of the ids (``ouroboros.train.grpo_data.val_half``) for checkpoint
selection vs. reporting. Use validation shards only; never point this at a held-out test split.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts.* however invoked

from ouroboros.data.loader import ShardDataset
from ouroboros.decode.sampling import sample_smiles
from ouroboros.eval.metrics import stereo_element_counts
from ouroboros.eval.standardize import standardize
from ouroboros.train.grpo_data import val_half
from ouroboros.train.grpo_reward import RewardWeights, summarize_groups


def select_indices(ds, subset: str, half: str | None, limit: int | None) -> list[int]:
    keep = []
    for i in range(len(ds)):
        meta = ds.meta(i)
        if half is not None and val_half(str(meta.get("id", i))) != half:
            continue
        if subset != "all":
            g = standardize(meta["smiles"])
            if not g.valid:
                continue
            has = stereo_element_counts(g, g)[0] > 0
            if (subset == "has_stereo") != has:
                continue
        keep.append(i)
    return keep[:limit] if limit else keep


def main(argv=None) -> int:
    from scripts.predict_real import load_checkpoint

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--subset", choices=["all", "has_stereo", "no_stereo"], default="has_stereo")
    ap.add_argument("--half", choices=["select", "report"], default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N selected images only")
    ap.add_argument("--num-samples", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--ks", default="1,8,16")
    ap.add_argument("--beam", type=int, default=0, help="also score the beam K-best list")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward", choices=["week2", "full"], default="week2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples-out", default=None, help="JSON lines of every sample")
    a = ap.parse_args(argv)

    ks = [int(k) for k in a.ks.split(",") if k]
    weights = getattr(RewardWeights, a.reward)()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(a.ckpt, dev)
    ds = ShardDataset(a.shards, a.split, image_size=cfg["data"]["image_size"])
    idx = select_indices(ds, a.subset, a.half, a.limit)
    golds, groups, greedy, beams, ids = [], [], [], [], []
    t0 = time.time()
    sf = open(a.samples_out, "w") if a.samples_out else None  # noqa: SIM115
    try:
        for start in range(0, len(idx), a.batch_size):
            chunk = idx[start : start + a.batch_size]
            imgs = torch.stack([ds[i]["image"] for i in chunk]).to(dev)
            with torch.inference_mode():
                g_pred = model.generate(imgs)
                sampled = sample_smiles(
                    model,
                    imgs,
                    num_samples=a.num_samples,
                    temperature=a.temperature,
                    top_k=a.top_k,
                    top_p=a.top_p,
                    seed=a.seed + start,
                )
                nbest = model.generate_nbest(imgs, beam_size=a.beam) if a.beam > 0 else None
            for j, i in enumerate(chunk):
                meta = ds.meta(i)
                golds.append(meta["smiles"])
                ids.append(str(meta.get("id", i)))
                greedy.append([g_pred[j]])
                groups.append([s.smiles for s in sampled[j]])
                if nbest is not None:
                    cands = [c[0] for c in nbest[j]]
                    beams.append(cands + [None] * (a.beam - len(cands)))
                if sf is not None:
                    sf.write(json.dumps({"id": ids[-1], "gold": golds[-1], "greedy": g_pred[j],
                                         "samples": groups[-1]}) + "\n")
            print(f"{min(len(idx), start + a.batch_size)}/{len(idx)}  {time.time() - t0:.0f}s",
                  flush=True)
    finally:
        if sf is not None:
            sf.close()
    report = {
        "ckpt": str(a.ckpt),
        "shards": str(a.shards),
        "split": a.split,
        "subset": a.subset,
        "half": a.half,
        "limit": a.limit,
        "n_images": len(idx),
        "num_samples": a.num_samples,
        "temperature": a.temperature,
        "top_k": a.top_k,
        "top_p": a.top_p,
        "seed": a.seed,
        "device": str(dev),
        "torch_threads": torch.get_num_threads(),
        "seconds": round(time.time() - t0, 1),
        "greedy": summarize_groups(greedy, golds, ks=[1], weights=weights),
        "sampled": summarize_groups(groups, golds, ks=ks, weights=weights),
    }
    if beams:
        # top-1 of the beam list, and "any of K correct" = the reward-reranked oracle
        report[f"beam{a.beam}_top1"] = summarize_groups(
            [b[:1] for b in beams], golds, ks=[1], weights=weights
        )
        report[f"beam{a.beam}_oracle"] = summarize_groups(
            beams, golds, ks=[a.beam], weights=weights
        )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
