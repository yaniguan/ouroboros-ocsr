"""Build a dataset: pool -> compose -> render shards.

Examples
--------
Local 50k (train prefixes give the 10k set too):
    python scripts/build_dataset.py --out data/ds --train-size 50000
1k dry run of the 1M recipe:
    python scripts/build_dataset.py --out /tmp/dry --preset 1m --dry-run 1000
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from ouroboros.data import build
from ouroboros.data.sources import iter_source

PRESETS = {  # train sizes; val/test are shared by every size so results are comparable
    "10k": 10_000,
    "50k": 50_000,
    "200k": 200_000,
    "1m": 1_000_000,
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True, help="output root (pool, manifests/, shards/)")
    ap.add_argument("--cache", default="data_cache", help="where raw source files are downloaded")
    ap.add_argument("--sources", nargs="+", default=["zinc250k", "moses"])
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None)
    ap.add_argument("--train-size", type=int, default=50_000)
    ap.add_argument("--val-size", type=int, default=5_000)
    ap.add_argument("--test-size", type=int, default=10_000)
    ap.add_argument("--stereo-fraction", type=float, default=0.40)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--image-size", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--pool-limit", type=int, default=None, help="max input SMILES for the pool")
    ap.add_argument(
        "--dry-run",
        type=int,
        default=None,
        metavar="N",
        help="render only the first N train samples (val/test N//10) of the recipe",
    )
    ap.add_argument(
        "--train-limit",
        type=int,
        default=None,
        help="render only the first N train rows (prefix of the nested manifest)",
    )
    ap.add_argument("--pool", default=None, help="reuse an existing pool.tsv.gz (default: OUT/)")
    ap.add_argument(
        "--exclude-keys",
        default=None,
        help="text file of InChIKeys (one per line) to keep out of every split, e.g. the "
        "molecules of real eval sets (produced by scripts/check_leakage.py --dump-eval-keys)",
    )
    ap.add_argument("--stages", nargs="+", default=["pool", "compose", "render"])
    ap.add_argument("--rgroup-probability", type=float, default=0.0)
    ap.add_argument(
        "--extended-attachments",
        type=float,
        default=0.0,
        metavar="P",
        help="probability of replacing a sample with an extended-SMILES attachment example",
    )
    ap.add_argument("--real-style", action="store_true")
    ap.add_argument(
        "--mirror-pairs",
        action="store_true",
        help="render both normal and mirrored enantiomer depictions for chiral rows",
    )
    ap.add_argument(
        "--handdrawn-probability",
        type=float,
        default=0.0,
        help="probability of applying hand-drawn stroke/paper augmentation per sample",
    )
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="drop labels whose decoder input exceeds this length (counted)")
    args = ap.parse_args(argv)
    if not 0.0 <= args.extended_attachments <= 1.0:
        ap.error("--extended-attachments must be in [0, 1]")
    if args.extended_attachments > 0.0 and args.rgroup_probability > 0.0:
        ap.error("--extended-attachments cannot be combined with --rgroup-probability")
    if args.extended_attachments > 0.0 and args.mirror_pairs:
        ap.error("--extended-attachments cannot be combined with --mirror-pairs")

    out = Path(args.out)
    train_size = PRESETS[args.preset] if args.preset else args.train_size
    sizes = {"train": train_size, "val": args.val_size, "test": args.test_size}
    pool_path = Path(args.pool) if args.pool else out / "pool.tsv.gz"
    t_all = time.time()

    if "pool" in args.stages and not (args.pool and pool_path.exists()):
        srcs = [(name, iter_source(name, args.cache)) for name in args.sources]
        print("pool:", build.prepare_pool(srcs, pool_path, args.workers, args.pool_limit))

    if "compose" in args.stages:
        excl = frozenset()
        if args.exclude_keys:
            lines = Path(args.exclude_keys).read_text().split()
            excl = frozenset(k.strip()[:14] for k in lines if k.strip())
        cfg = build.ComposeConfig(
            stereo_fraction=args.stereo_fraction, sizes=sizes, seed=args.seed, exclude_key14=excl
        )
        manifests = out / "manifests"
        done = manifests / "compose.json"  # written last: marks a complete composition
        pool = build.read_pool(pool_path)
        want = build.composition_identity(pool, cfg)
        if done.exists() and json.loads(done.read_text()).get("identity") == want:
            print("compose: already done with the same inputs and config, skipping")
        else:
            print("compose:", build.compose(pool, cfg, manifests, args.workers))

    if "render" in args.stages:
        for split in build.SPLITS:
            rows = build.read_manifest(out / "manifests" / f"{split}.tsv")
            if args.dry_run is not None:
                rows = rows[: args.dry_run if split == "train" else max(1, args.dry_run // 10)]
            elif split == "train" and args.train_limit is not None:
                rows = rows[: args.train_limit]
            st = build.render_shards(
                rows,
                split,
                out / "shards",
                shard_size=args.shard_size,
                size=args.image_size,
                seed=args.seed,
                workers=args.workers,
                rgroup_probability=args.rgroup_probability,
                real_style=args.real_style,
                max_tokens=args.max_tokens,
                mirror_pairs=args.mirror_pairs,
                handdrawn_probability=args.handdrawn_probability,
                extended_attachments=args.extended_attachments,
            )
            print("render:", json.dumps(st))
    print(f"total wall time {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
