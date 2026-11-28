"""Leakage check: InChIKey overlap between every eval set and every training set (Am1-A).

A set is given as ``NAME=SPEC`` where SPEC is one of
  * ``path/to/manifest.tsv[:N]``         synthetic TSV manifest, optional first-N prefix
  * ``path/to/manifest.csv[:SPLIT][:N]`` real CSV manifest, optional split and prefix
  * ``path/to/shards_dir:SPLIT[:N]``     WebDataset shards, optional prefix
  * ``source:NAME[:N]``                  pinned source in ``ouroboros.data.sources.SOURCES``
                                         (e.g. ``source:zinc250k``, ``source:moses``)

Labelled dummy molecules use canonical-label SHA256 identities because InChI cannot
represent them; these are overlap keys only, never InChI metric values. Their first
14 characters are digest prefixes, not connectivity layers.

Prints a table of overlap counts (full standard InChIKey, and connectivity block for
information) and exits with status 1 if ANY full-InChIKey overlap is > 0.

    python scripts/check_leakage.py \
        --eval  frozen_test_v2=benchmarks/frozen-test-v2/manifest.csv \
        --train zinc250k=source:zinc250k moses=source:moses
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import RDLogger

from ouroboros.eval.standardize import flat_smiles, leakage_key, standardize

RDLogger.DisableLog("rdApp.*")


class LoadedSet:
    def __init__(
        self,
        keys: set[str],
        items: list[dict],
        flat_set: set[str] | None = None,
        source_sha256: str | None = None,
        raw_rows: int | None = None,
    ) -> None:
        self.keys = keys
        self.items = items
        self.flat_set = flat_set
        self.source_sha256 = source_sha256
        self.raw_rows = raw_rows


def _key(smiles: str) -> str | None:
    return leakage_key(standardize(smiles))


def _keys_batch(smiles: list[str], workers: int = 1) -> list[str | None]:
    if workers <= 1 or len(smiles) < 5000:
        return [_key(s) for s in smiles]
    chunk = max(500, len(smiles) // (4 * workers))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_key, smiles, chunksize=chunk))


def _load_set(spec: str, *, cache_dir: Path, keep_items: bool, workers: int) -> LoadedSet:
    if spec.startswith("source:"):
        from ouroboros.data.sources import SOURCES, fetch, iter_smiles
        from ouroboros.provenance import file_sha256

        parts = spec.split(":")
        src_name = parts[1]
        limit = int(parts[2]) if len(parts) > 2 else None
        if src_name not in SOURCES:
            raise KeyError(f"unknown source {src_name!r}; known: {sorted(SOURCES)}")
        src = SOURCES[src_name]
        csv_path = fetch(src_name, cache_dir)
        sha = file_sha256(csv_path)
        smiles = list(iter_smiles(csv_path, src.smiles_column, src.delimiter))
        if limit is not None:
            smiles = smiles[:limit]
        computed = _keys_batch(smiles, workers=workers)
        keys = {k for k in computed if k is not None}
        items = (
            [
                {"id": str(i), "subset": src_name, "smiles": s, "key": k}
                for i, (s, k) in enumerate(zip(smiles, computed, strict=True))
                if k is not None
            ]
            if keep_items
            else []
        )
        return LoadedSet(
            keys=keys,
            items=items,
            flat_set=set(smiles),
            source_sha256=sha,
            raw_rows=len(smiles),
        )

    drive, rest = os.path.splitdrive(spec)
    parts = rest.split(":")
    path = Path(drive + parts[0])
    raw_records: list[tuple[str, str | None, str]] = []
    if path.suffix == ".tsv":
        limit = int(parts[1]) if len(parts) > 1 else None
        with open(path, newline="", encoding="utf-8") as f:
            trows = list(csv.DictReader(f, delimiter="\t"))
        trows = trows[:limit] if limit else trows
        for idx, r in enumerate(trows):
            raw_records.append((str(r.get("idx", idx)), r.get("src"), r["smiles"]))
    elif path.suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as f:
            crows = list(csv.DictReader(f))
        if len(parts) > 1 and not parts[1].isdigit():
            split = parts[1]
            crows = [r for r in crows if (r.get("split") or "test").strip() == split]
            limit = int(parts[2]) if len(parts) > 2 else None
        else:
            limit = int(parts[1]) if len(parts) > 1 else None
        crows = crows[:limit] if limit else crows
        for idx, r in enumerate(crows):
            smi = r.get("smiles") or r.get("SMILES") or ""
            rid = str(r.get("id") if r.get("id") not in (None, "") else idx)
            raw_records.append((rid, r.get("source") or r.get("subset"), smi))
    else:
        from ouroboros.data.loader import ShardDataset

        split = parts[1] if len(parts) > 1 else "test"
        limit = int(parts[2]) if len(parts) > 2 else None
        with ShardDataset(path, split, max_samples=limit) as ds:
            for i in range(len(ds)):
                m = ds.meta(i)
                rid = str(m.get("id") if m.get("id") not in (None, "") else i)
                raw_records.append((rid, m.get("source"), m["smiles"]))

    smiles = [rec[2] for rec in raw_records]
    computed = _keys_batch(smiles, workers=workers)
    keys = {k for k in computed if k is not None}
    items = (
        [
            {"id": rid, "subset": sub, "smiles": smi, "key": k}
            for (rid, sub, smi), k in zip(raw_records, computed, strict=True)
            if k is not None
        ]
        if keep_items
        else []
    )
    return LoadedSet(keys=keys, items=items, raw_rows=len(raw_records))


def load_keys(spec: str, *, cache_dir: str | Path = "data_cache", workers: int = 1) -> set[str]:
    return _load_set(spec, cache_dir=Path(cache_dir), keep_items=False, workers=workers).keys


def _overlap_detail(item: dict, train_keys: set[str], train_flat: set[str] | None = None) -> dict:
    from ouroboros.data.build import ComposeConfig, _hash01, _pool_row, split_of

    key = item["key"]
    key14 = key[:14]
    status, _ = _pool_row(("audit", item["smiles"]))
    split_u = _hash01(key14, "split")
    detail = {
        "id": item["id"],
        "subset": item["subset"],
        "key14": key14,
        "inchikey_match": key in train_keys,
        "passes_pool_filter": status == "ok",
        "split_hash": round(split_u, 6),
        "assigned_split": split_of(key14, ComposeConfig()),
    }
    if train_flat is not None:
        fl = flat_smiles(standardize(item["smiles"]))
        detail["stereo_free_smiles_match"] = bool(fl and fl in train_flat)
    return detail


def overlap_table(
    evals: dict[str, set[str] | LoadedSet],
    trains: dict[str, set[str] | LoadedSet],
) -> list[dict]:
    rows = []
    for en, ev in evals.items():
        ek = ev.keys if isinstance(ev, LoadedSet) else ev
        ev_items = ev.items if isinstance(ev, LoadedSet) else []
        e14 = {k[:14] for k in ek}
        for tn, tr in trains.items():
            tk = tr.keys if isinstance(tr, LoadedSet) else tr
            t14 = {k[:14] for k in tk}
            n_ik = len(ek & tk)
            n_c14 = len(e14 & t14)
            rec: dict = {
                "eval": en,
                "train": tn,
                "n_eval": len(ek),
                "n_train": len(tk),
                "overlap_inchikey": n_ik,
                "overlap_connectivity": n_c14,
            }
            if isinstance(tr, LoadedSet) and tr.source_sha256 is not None:
                rec["source_sha256"] = tr.source_sha256
                if tr.raw_rows is not None:
                    rec["n_train_rows"] = tr.raw_rows
            if (n_ik > 0 or n_c14 > 0) and ev_items:
                t_flat = tr.flat_set if isinstance(tr, LoadedSet) else None
                matched = [it for it in ev_items if it["key"] in tk or it["key"][:14] in t14]
                details = [_overlap_detail(it, tk, t_flat) for it in matched]
                if t_flat is not None:
                    rec["overlap_flat_smiles"] = sum(
                        1 for d in details if d.get("stereo_free_smiles_match")
                    )
                rec["overlap_eval_ids"] = [it["id"] for it in matched]
                rec["overlap_details"] = details
            rows.append(rec)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--eval", nargs="+", required=True, metavar="NAME=SPEC")
    ap.add_argument("--train", nargs="*", default=[], metavar="NAME=SPEC")
    ap.add_argument("--dump-eval-keys", default=None)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data_cache"),
        help="cache directory for source:NAME downloads (gitignored)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 1, 12),
        help="worker processes for large (>5k) source CSVs",
    )
    ap.add_argument(
        "--fail-on-connectivity",
        action="store_true",
        help="also exit 1 on any connectivity-block (first 14 chars) overlap, i.e. stereoisomers",
    )
    ap.add_argument("--json", default=None, help="write the overlap table to this JSON file")
    a = ap.parse_args(argv)

    def _parse_pairs(items: list[str], *, keep_items: bool) -> dict[str, LoadedSet]:
        parsed: dict[str, LoadedSet] = {}
        for item in items:
            if "=" not in item:
                ap.error(f"expected NAME=SPEC, got {item!r}")
            name, spec = item.split("=", 1)
            parsed[name] = _load_set(
                spec, cache_dir=a.cache_dir, keep_items=keep_items, workers=a.workers
            )
        return parsed

    evals = _parse_pairs(a.eval, keep_items=True)
    trains = _parse_pairs(a.train, keep_items=False)
    if a.dump_eval_keys:
        keys = sorted(set().union(*(s.keys for s in evals.values())))
        Path(a.dump_eval_keys).write_text("\n".join(keys) + "\n", encoding="utf-8")
        print(f"wrote {len(keys)} eval InChIKeys to {a.dump_eval_keys}")
    rows = overlap_table(evals, trains)
    hdr = f"{'eval':<16}{'train':<16}{'n_eval':>9}{'n_train':>10}{'InChIKey':>10}{'connect.':>10}"
    print(hdr)
    for r in rows:
        print(
            f"{r['eval']:<16}{r['train']:<16}{r['n_eval']:>9}{r['n_train']:>10}"
            f"{r['overlap_inchikey']:>10}{r['overlap_connectivity']:>10}"
        )
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    bad = [r for r in rows if r["overlap_inchikey"] > 0]
    if bad:
        print(f"LEAKAGE: {len(bad)} eval/train pair(s) share InChIKeys", file=sys.stderr)
        return 1
    if a.fail_on_connectivity:
        bad = [r for r in rows if r["overlap_connectivity"] > 0]
        if bad:
            print(
                f"LEAKAGE: {len(bad)} eval/train pair(s) share connectivity blocks",
                file=sys.stderr,
            )
            return 1
        print("OK: 0 InChIKey and 0 connectivity-block overlap for every eval/train pair")
        return 0
    print("OK: 0 InChIKey overlap for every eval/train pair")
    return 0


if __name__ == "__main__":
    sys.exit(main())
