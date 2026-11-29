"""CPU check that the stereo head learns once its targets reach the loss.

    python scripts/stereo_smoke.py --out runs/stereo_smoke [--steps 300]

Builds a small synthetic set (rendered with the shard builder, so each row stores its drawn
MolBlock), then trains the same tiny model twice from the same seed:

* ``before``: the Trainer loss call without ``stereo_targets`` (the call used before #142 was
  fixed). The stereo head gets no gradient, so its held-out loss stays where it started.
* ``after``: the current Trainer, which passes ``stereo_targets`` and ``stereo_valid``.

Writes ``curves.csv`` (step, run, token loss, train stereo loss, held-out stereo loss and peak
hit rate), ``summary.json`` and, if matplotlib is installed, ``curves.png``. The run also counts
how often the old label-only target layout disagrees with the drawn MolBlock layout.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from ouroboros.data import build
from ouroboros.decode.tokenizer import SmilesTokenizer

FRAGS = ["C", "CC", "O", "N", "C(O)", "C(N)", "C(F)", "C(Cl)", "C(C)", "C=CC", "C1CCCC1",
         "c1ccccc1", "C(=O)N", "C(C)(O)"]  # fmt: skip


def make_dataset(
    root: Path, size: int, n_train: int, n_val: int, seed: int, source: str, cache: str
) -> None:
    if (root / "DONE").exists():
        return
    rng = random.Random(seed)
    if source == "fragments":
        smiles = []
        while len(smiles) < 6 * (n_train + n_val):
            smiles.append("CC" + "".join(rng.choice(FRAGS) for _ in range(rng.randint(3, 7))))
    else:  # a public source from ouroboros.data.sources, e.g. zinc250k
        from ouroboros.data.sources import iter_source

        smiles = list(iter_source(source, cache))
        rng.shuffle(smiles)
        smiles = smiles[: 10 * (n_train + n_val)]
    build.prepare_pool([(source, smiles)], root / "pool.tsv.gz", workers=4)
    pool = build.read_pool(root / "pool.tsv.gz")
    cfg = build.ComposeConfig(
        stereo_fraction=0.7,
        sizes={"train": n_train, "val": n_val, "test": 8},
        val_frac=0.15,
        test_frac=0.02,
    )
    build.compose(pool, cfg, root / "manifests")
    for split in build.SPLITS:
        rows = build.read_manifest(root / "manifests" / f"{split}.tsv")
        build.render_shards(
            rows,
            split,
            root / "shards",
            shard_size=200,
            size=size,
            workers=4,
            # same rendering recipe as the v2 fine-tune shards when using a real source
            rgroup_probability=0.5 if source != "fragments" else 0.0,
            real_style=source != "fragments",
            max_tokens=96,
        )
    (root / "DONE").write_text("ok\n")


def layout_mismatch(root: Path, size: int, grid: int, limit: int = 400) -> dict:
    """Old targets re-drew the label SMILES; compare them with targets from the drawn MolBlock."""
    from ouroboros.data.loader import ShardDataset
    from ouroboros.data.render import stereo_heatmap_from_meta

    ds = ShardDataset(root / "shards", "train")
    n = differ = with_stereo = 0
    for i in range(min(limit, len(ds))):
        meta = ds.meta(i)
        if not meta.get("stereo"):
            continue
        with_stereo += 1
        a, _ = stereo_heatmap_from_meta(meta, raw_size=size, grid_size=grid)
        b, _ = stereo_heatmap_from_meta(
            {k: v for k, v in meta.items() if k != "molblock"}, raw_size=size, grid_size=grid
        )
        n += 1
        differ += float(np.abs(a - b).max()) > 0.25
    return {"stereo_rows_checked": n, "rows_where_targets_differ": differ,
            "fraction": differ / n if n else None}  # fmt: skip


def run(mode: str, root: Path, out: Path, args) -> list[dict]:
    from ouroboros.train import trainer as trainer_mod

    rows = build.read_manifest(root / "manifests" / "train.tsv")
    vocab = out / "vocab.json"
    SmilesTokenizer.build(r["smiles"] for r in rows).save(vocab)
    cfg = {
        "seed": 11,
        "data": {
            "synthetic_root": str(root / "shards"),
            "synthetic_max_samples": None,
            "real_roots": [],
            "real_fraction": 0.0,
            "image_size": args.size,
            "vocab": str(vocab),
            "num_workers": 0,
        },
        "model": {
            "encoder": {"type": "baseline", "widths": [16, 32, 48, 64], "blocks": [1, 1, 1, 1],
                        "mixer_layers": 1, "mixer_heads": 2, "mixer_ff": 128},  # fmt: skip
            "decoder": {"d_model": 64, "n_layers": 2, "n_heads": 4, "d_ff": 128, "max_len": 96},
            "stereo_head": {"enabled": True, "hidden": 32, "loss_weight": 0.5},
        },
        "train": {
            "device": "cpu",
            "batch_size": args.batch,
            "steps": args.steps,
            "lr": 1e-3,
            "warmup": 20,
            "amp": "none",
            "grad_clip": 1.0,
            "rotation_aug": False,
            "log_every": args.log_every,
            "ckpt_every": args.steps,
            "stereo_probe_samples": args.probe,
            "stereo_probe_batch_size": 32,
        },
    }
    run_dir = out / mode
    original = trainer_mod.Trainer._loss_step
    if mode == "before":

        def old_loss_step(self, images, ids, angles, stereo_targets=None, stereo_valid=None):
            return original(self, images, ids, angles, None, None)

        trainer_mod.Trainer._loss_step = old_loss_step
    try:
        tr = trainer_mod.Trainer(cfg, run_dir)
        head0 = {k: v.detach().clone() for k, v in tr.model.stereo_head.state_dict().items()}
        start = tr.stereo_probe_metrics()
        t0 = time.perf_counter()
        tr.fit()
        wall = time.perf_counter() - t0
        moved = max(
            float((v - head0[k]).abs().max()) for k, v in tr.model.stereo_head.state_dict().items()
        )
    finally:
        trainer_mod.Trainer._loss_step = original
    recs = [json.loads(x) for x in (run_dir / "log.jsonl").read_text().splitlines()]
    out_rows = [{"step": 0, "run": mode, "token_loss": None, "train_stereo_loss": None,
                 "probe_stereo_loss": start["stereo_probe_loss"],
                 "probe_peak_hit": start["stereo_probe_hit"]}]  # fmt: skip
    for r in recs:
        if "token_loss" in r:
            out_rows.append({
                "step": r["step"], "run": mode, "token_loss": r["token_loss"],
                # before the fix the stereo term is never computed, so the train value is empty
                "train_stereo_loss": r["stereo_loss"] if mode == "after" else None,
                "probe_stereo_loss": r["stereo_probe_loss"],
                "probe_peak_hit": r["stereo_probe_hit"],
            })  # fmt: skip
    (run_dir / "result.json").write_text(json.dumps(
        {"wall_s": round(wall, 1), "head_max_param_change": moved}, indent=1))  # fmt: skip
    return out_rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="runs/stereo_smoke")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--n-val", type=int, default=128)
    ap.add_argument("--probe", type=int, default=128)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--source", default="fragments", help="fragments (offline) or zinc250k")
    ap.add_argument("--cache", default="data_cache", help="download folder for --source")
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = out / "data"
    make_dataset(root, a.size, a.n_train, a.n_val, seed=5, source=a.source, cache=a.cache)
    mismatch = layout_mismatch(root, a.size, grid=a.size // 32)
    rows = run("before", root, out, a) + run("after", root, out, a)
    with open(out / "curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def ends(mode, key):
        vals = [r[key] for r in rows if r["run"] == mode and r[key] is not None]
        return {"first": vals[0], "last": vals[-1]} if vals else None

    summary = {
        "source": a.source, "steps": a.steps, "batch": a.batch, "image_size": a.size,
        "probe_rows": a.probe,
        "layout_mismatch_label_vs_molblock": mismatch,
        "before": {k: ends("before", k) for k in ("token_loss", "probe_stereo_loss",
                                                  "probe_peak_hit")},
        "after": {k: ends("after", k) for k in ("token_loss", "train_stereo_loss",
                                                 "probe_stereo_loss", "probe_peak_hit")},
        "runs": {m: json.loads((out / m / "result.json").read_text()) for m in ("before", "after")},
    }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for mode, style in (("before", "--"), ("after", "-")):
        rs = [r for r in rows if r["run"] == mode]
        for ax, key, title in (
            (axes[0], "probe_stereo_loss", "held-out stereo loss"),
            (axes[1], "probe_peak_hit", "held-out stereo peak hit rate"),
            (axes[2], "token_loss", "train token loss"),
        ):
            pts = [(r["step"], r[key]) for r in rs if r[key] is not None]
            ax.plot(*zip(*pts, strict=True), style, label=mode)
            ax.set_title(title)
            ax.set_xlabel("step")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)


if __name__ == "__main__":
    main()
