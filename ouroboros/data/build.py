"""Dataset construction: pool -> splits -> stereo-controlled composition -> rendered shards.

Pipeline (each stage writes a file so it can be resumed / inspected):

1. ``prepare_pool``   : sources -> filtered, standardized, stereo-free, deduplicated pool
                         (dedup + split key = InChIKey connectivity block, so all stereoisomers
                         of one constitution land in the same split).
2. ``compose``        : pool -> per-split manifests with a target stereo fraction. The train
                         manifest is ordered so that EVERY prefix has the target fraction, which
                         makes the size ladder 10k < 50k < 200k < 1M nested prefixes.
3. ``render_shards``  : manifest -> WebDataset tar shards (``{key}.png`` + ``{key}.json``).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import inspect
import io
import json
import os
import random
import tarfile
import tempfile
import time
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from multiprocessing import Pool
from pathlib import Path

from rdkit import Chem

from ouroboros.data import render as rendering_module
from ouroboros.data.filter import FilterConfig, filter_smiles
from ouroboros.data.render import encode_png, render, sample_style
from ouroboros.data.stereo import assign_random_stereo, has_stereo, potential_stereo
from ouroboros.provenance import atomic_json, file_sha256, json_sha256

SPLITS = ("train", "val", "test")


def _pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _hash01(s: str, salt: str = "") -> float:
    h = hashlib.sha1(f"{salt}|{s}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def _hash_int(s: str, salt: str = "") -> int:
    return int.from_bytes(hashlib.sha1(f"{salt}|{s}".encode()).digest()[:8], "big")


# --------------------------------------------------------------------------- 1. pool


def _pool_row(item: tuple[str, str]) -> tuple[str, dict | str]:
    src_name, smi = item
    mol, why = filter_smiles(smi, FilterConfig())
    if mol is None:
        return "reject", why
    Chem.RemoveStereochemistry(mol)
    flat = Chem.MolToSmiles(mol)
    key = Chem.MolToInchiKey(mol)
    if not key:
        return "reject", "inchikey_failed"
    n_tet, n_db = potential_stereo(mol)
    return "ok", {"key14": key[:14], "flat": flat, "n_tet": n_tet, "n_db": n_db, "src": src_name}


def prepare_pool(
    sources: Iterable[tuple[str, Iterable[str]]],
    out_path: str | Path,
    workers: int = os.cpu_count() or 1,
    limit: int | None = None,
    batch_size: int = 1000,
) -> dict:
    """Filter and deduplicate molecules in SQLite batches so interrupted runs resume safely."""
    from ouroboros.data import chem, pool_cache, stereo
    from ouroboros.data import filter as filtering

    identity = {
        "schema": 1,
        "rdkit": version("rdkit"),
        "code": json_sha256(
            [
                inspect.getsource(_pool_row),
                inspect.getsource(filtering),
                inspect.getsource(chem),
                inspect.getsource(stereo),
            ]
        ),
    }
    return pool_cache.prepare(sources, out_path, workers, limit, _pool_row, identity, batch_size)


def read_pool(path: str | Path) -> list[dict]:
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["n_tet"] = int(r["n_tet"])
        r["n_db"] = int(r["n_db"])
    return rows


# --------------------------------------------------------------------------- 2. compose


@dataclass
class ComposeConfig:
    stereo_fraction: float = 0.40  # target fraction of molecules with >= 1 defined stereo element
    sizes: dict = field(default_factory=lambda: {"train": 50_000, "val": 5_000, "test": 10_000})
    # fractions of the connectivity-key hash space reserved for val / test
    val_frac: float = 0.02
    test_frac: float = 0.02
    seed: int = 0
    # InChIKey connectivity blocks (first 14 chars) that must never enter ANY split, e.g. the
    # molecules of real-document eval sets (leakage control, Am1-A). Stereoisomers are excluded too.
    exclude_key14: frozenset = frozenset()


def split_of(key14: str, cfg: ComposeConfig) -> str:
    u = _hash01(key14, "split")  # independent of cfg.seed: splits never move between runs
    if u < cfg.test_frac:
        return "test"
    if u < cfg.test_frac + cfg.val_frac:
        return "val"
    return "train"


def _assign_row(r: dict) -> str:
    """Stereo-assigned SMILES of a pool row; a pure function of the row (seeded by its key)."""
    m = assign_random_stereo(
        Chem.MolFromSmiles(r["flat"]), random.Random(_hash_int(r["key14"], "st")), True
    )
    return Chem.MolToSmiles(m)


class _Assigner:
    """Yields ``_assign_row`` results for ``rows`` in order; the first ``prefetch`` rows are
    computed in parallel ahead of time (identical results to the serial path)."""

    def __init__(self, rows: list[dict], pool, prefetch: int):
        self.rows, self.i = rows, 0
        self.it = pool.imap(_assign_row, rows[:prefetch], chunksize=64) if pool else None
        self.prefetch = prefetch if pool else 0

    def next(self) -> str:
        r = self.rows[self.i]
        out = next(self.it) if self.i < self.prefetch else _assign_row(r)
        self.i += 1
        return out


def _compose_split(
    rows: list[dict], n: int, cfg: ComposeConfig, split: str, workers: int = 1
) -> list[dict]:
    """Pick ``n`` molecules; every prefix of the output has stereo fraction ~= target.

    Buckets: ``ez`` (has a potential E/Z bond: its drawing always depicts E or Z, so it can
    only be a stereo sample), ``none`` (no potential stereo: non-stereo only) and ``tet``
    (tetrahedral only: usable as either, wedges drawn or not).
    """
    order = sorted(rows, key=lambda r: _hash_int(r["key14"], f"order{cfg.seed}"))
    ez = [r for r in order if r["n_db"] > 0]
    none = [r for r in order if r["n_db"] == 0 and r["n_tet"] == 0]
    tet = [r for r in order if r["n_db"] == 0 and r["n_tet"] > 0]
    pool = Pool(workers) if workers > 1 else None
    try:
        # Stereo assignments for ez / tet rows, consumed in the order the rows are popped.
        # Prefetch roughly the expected number of pops (+5% +1000); later pops fall back to serial.
        f, E, T, Z = cfg.stereo_fraction, len(ez), len(tet), len(none)
        exp_ez = f * n * E / max(1, E + T)
        exp_tet = f * n * T / max(1, E + T) + (1 - f) * n * T / max(1, Z + T)
        ez_assign = _Assigner(list(ez), pool, min(E, int(1.05 * exp_ez) + 1000))
        tet_assign = _Assigner(list(tet), pool, min(T, int(1.05 * exp_tet) + 1000))
        for bucket in (ez, none, tet):
            bucket.reverse()  # pop() from the end == take in hash order
        rng = random.Random(f"{cfg.seed}-{split}")
        out: list[dict] = []
        n_stereo = 0
        while len(out) < n:
            want_stereo = n_stereo < cfg.stereo_fraction * (len(out) + 1)
            if want_stereo:
                if not ez and not tet:
                    raise RuntimeError(f"{split}: ran out of stereo-capable molecules")
                use_ez = bool(ez) and (not tet or rng.random() < len(ez) / (len(ez) + len(tet)))
                r = (ez if use_ez else tet).pop()
                smi = (ez_assign if use_ez else tet_assign).next()
                if not has_stereo(smi):  # degenerate (e.g. para-stereo collapsed): skip
                    continue
            else:
                if not none and not tet:
                    raise RuntimeError(f"{split}: ran out of non-stereo molecules")
                use_none = bool(none) and (
                    not tet or rng.random() < len(none) / (len(none) + len(tet))
                )
                r = (none if use_none else tet).pop()
                if not use_none:
                    tet_assign.i += 1  # keep the assigner aligned with the tet pops
                    if tet_assign.i <= tet_assign.prefetch:
                        next(tet_assign.it)
                smi = r["flat"]
            is_st = has_stereo(smi)
            n_stereo += is_st
            out.append({"key14": r["key14"], "smiles": smi, "stereo": int(is_st), "src": r["src"]})
        return out
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()


def composition_identity(pool: list[dict], cfg: ComposeConfig) -> dict:
    return {
        "pool": json_sha256(pool),
        "config": {k: v for k, v in cfg.__dict__.items() if k != "exclude_key14"},
        "excluded": sorted(cfg.exclude_key14),
        "code": json_sha256(
            [
                inspect.getsource(_compose_split),
                inspect.getsource(_assign_row),
                inspect.getsource(assign_random_stereo),
            ]
        ),
        "rdkit": version("rdkit"),
    }


def compose(pool: list[dict], cfg: ComposeConfig, out_dir: str | Path, workers: int = 1) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[dict]] = {s: [] for s in SPLITS}
    n_excluded = 0
    for r in pool:
        if r["key14"] in cfg.exclude_key14:
            n_excluded += 1
            continue
        by_split[split_of(r["key14"], cfg)].append(r)
    stats = {}
    for split in SPLITS:
        n = cfg.sizes.get(split, 0)
        if n <= 0:
            continue
        rows = _compose_split(by_split[split], n, cfg, split, workers)
        path = out_dir / f"{split}.tsv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["idx", "key14", "smiles", "stereo", "src"])
            for i, r in enumerate(rows):
                w.writerow([i, r["key14"], r["smiles"], r["stereo"], r["src"]])
        stats[split] = {
            "n": len(rows),
            "available": len(by_split[split]),
            "stereo_fraction": sum(r["stereo"] for r in rows) / max(1, len(rows)),
        }
    stats["excluded_from_pool"] = n_excluded
    conf = {k: v for k, v in cfg.__dict__.items() if k != "exclude_key14"}
    conf["n_exclude_key14"] = len(cfg.exclude_key14)
    atomic_json(
        out_dir / "compose.json",
        {"config": conf, "stats": stats, "identity": composition_identity(pool, cfg)},
    )
    return stats


def read_manifest(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


# --------------------------------------------------------------------------- 3. shards


def sample_key(split: str, idx: int) -> str:
    return f"{split}_{idx:08d}"


def _attachment_split_for(split: str) -> str:
    return {"train": "train", "val": "val", "test": "heldout"}.get(split, split)


def render_row(
    row: dict,
    split: str,
    size: int,
    seed: int,
    rgroup_probability: float = 0.0,
    real_style: bool = False,
    max_tokens: int | None = None,
    handdrawn_probability: float = 0.0,
    extended_attachments: float = 0.0,
) -> tuple[str, bytes, dict] | str:
    """Render one manifest row. Returns (key, png, meta) or a drop reason."""
    key = sample_key(split, int(row["idx"]))
    mol = Chem.MolFromSmiles(row["smiles"])
    if mol is None:
        return "unparsable"
    style = sample_style(random.Random(_hash_int(key, f"style{seed}")))
    style.real_style = real_style
    if handdrawn_probability > 0.0:
        hd_rng = random.Random(_hash_int(key, f"handdrawn{seed}"))
        if hd_rng.random() < handdrawn_probability:
            style.handdrawn = True
    post_seed = _hash_int(key, f"noise{seed}") % 2**32
    if extended_attachments > 0.0:
        from collections import Counter

        from ouroboros.data.extended_smiles import (
            attachment_example,
            attachment_split,
            markush_match,
            parse_extended,
            render_extended,
            tokenize_extended,
        )

        ext_rng = random.Random(_hash_int(key, f"ext{seed}"))
        if ext_rng.random() < extended_attachments:
            example = attachment_example(row["smiles"], ext_rng)
            if example is not None:
                _, es0 = example
                try:
                    r_ext, es = render_extended(
                        es0, style, size=size, seed=post_seed, apply_postprocess=False
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"rendering extended {key} ({row['smiles']}) failed: {e!r}"
                    ) from e
                got_split = attachment_split(es.core)
                want_split = _attachment_split_for(split)
                if got_split == want_split:
                    label = es.format()
                    try:
                        parsed = parse_extended(label)
                    except ValueError:
                        return "ext_parse_failed"
                    if Counter(parsed.atom_labels.values()) != Counter(es0.atom_labels.values()):
                        return "ext_label_mismatch"
                    if not markush_match(parsed, row["smiles"]):
                        return "ext_markush_mismatch"
                    if max_tokens is not None and len(tokenize_extended(label)) + 1 > max_tokens:
                        return "label_too_long"
                    meta = {
                        "smiles": label,
                        "gold_smiles": row["smiles"],
                        "extended": True,
                        "attachment_split": got_split,
                        "key14": row["key14"],
                        "stereo": int(row["stereo"]),
                        "style": style.to_dict(),
                        "molblock": r_ext.molblock,
                        "post": {"deferred": True, "seed": post_seed},
                    }
                    return key, encode_png(r_ext.image), meta
    if rgroup_probability:
        from ouroboros.data.rgroups import substitute
        rng = random.Random(_hash_int(key, f"rgroup{seed}"))
        if rng.random() < rgroup_probability:
            mol = substitute(mol, rng)
    try:
        r = render(mol, style, size=size, seed=post_seed, apply_postprocess=False)
    except Exception as e:
        # Never drop silently: an environment problem (e.g. a broken matplotlib/font setup) would
        # otherwise remove a biased subset of samples (none failed in 65k local renders).
        raise RuntimeError(f"rendering {key} ({row['smiles']}) failed: {e!r}") from e
    from ouroboros.labels import labelled_smiles
    source = labelled_smiles(mol)
    if r.label != source:
        return "label_mismatch"
    if max_tokens is not None:
        from ouroboros.decode.tokenizer import tokenize
        if len(tokenize(r.label)) + 1 > max_tokens:
            return "label_too_long"
    meta = {"smiles": r.label, "key14": row["key14"], "stereo": int(row["stereo"])}
    meta["style"] = style.to_dict()
    # exact drawn coordinates + wedges: 2D stereo targets must match this picture, and a fresh
    # layout of the label SMILES can come out flipped or rotated
    meta["molblock"] = r.molblock
    # degradation (blur / noise / JPEG) is deferred to load time, deterministically seeded
    meta["post"] = {"deferred": True, "seed": post_seed}
    return key, encode_png(r.image), meta


def _render_mirror_partner(
    row: dict,
    key: str,
    normal_meta: dict,
    size: int,
    seed: int,
    max_tokens: int | None,
) -> tuple[str, bytes, dict] | None:
    """Render the enantiomer mirror depiction when a stereo molecule is genuinely chiral."""
    if int(row["stereo"]) <= 0:
        return None
    from ouroboros.labels import parse_labelled

    mol = parse_labelled(normal_meta["smiles"])
    if mol is None:
        return None
    style = rendering_module.RenderStyle(**normal_meta["style"])
    mirr_seed = _hash_int(key, f"noise_mirror{seed}") % 2**32
    r_mirr = render(mol, style, size=size, mirror=True, seed=mirr_seed, apply_postprocess=False)
    if not r_mirr.label or r_mirr.label == normal_meta["smiles"]:
        return None  # achiral E/Z-only or meso structure: reflection does not change stereoisomer
    if max_tokens is not None:
        from ouroboros.decode.tokenizer import tokenize

        if len(tokenize(r_mirr.label)) + 1 > max_tokens:
            return None
    mirr_meta = {
        "smiles": r_mirr.label,
        "key14": row["key14"],
        "stereo": int(row["stereo"]),
        "mirror": True,
        "style": normal_meta["style"],
        "molblock": r_mirr.molblock,
        "post": {"deferred": True, "seed": mirr_seed},
    }
    return f"{key}_m", encode_png(r_mirr.image), mirr_meta


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    info.mode = 0o444
    tar.addfile(info, io.BytesIO(data))


def _render_shard(args) -> dict:
    (
        rows,
        split,
        shard_path,
        size,
        seed,
        rgroup_probability,
        real_style,
        max_tokens,
        mirror_pairs,
        handdrawn_probability,
        extended_attachments,
    ) = args
    t0 = time.time()
    drops: Counter = Counter()
    n = 0
    n_mirrored = 0
    n_extended = 0
    want_att_split = _attachment_split_for(split)
    shard_path = Path(shard_path)
    with tempfile.NamedTemporaryFile(dir=shard_path.parent, suffix=".part", delete=False) as f:
        tmp = Path(f.name)
    try:
        with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tar:
            for row in rows:
                res = render_row(
                    row,
                    split,
                    size,
                    seed,
                    rgroup_probability,
                    real_style,
                    max_tokens,
                    handdrawn_probability=handdrawn_probability,
                    extended_attachments=extended_attachments,
                )
                if isinstance(res, str):
                    drops[res] += 1
                    continue
                key, png, meta = res
                if meta.get("extended"):
                    if meta.get("attachment_split") != want_att_split:
                        raise RuntimeError(
                            f"refusing to write attachment_split={meta.get('attachment_split')!r} "
                            f"into split {split!r}"
                        )
                    n_extended += 1
                _add(tar, f"{key}.png", png)
                _add(tar, f"{key}.json", json.dumps(meta).encode())
                n += 1
                if mirror_pairs:
                    mirr = _render_mirror_partner(row, key, meta, size, seed, max_tokens)
                    if mirr is not None:
                        m_key, m_png, m_meta = mirr
                        _add(tar, f"{m_key}.png", m_png)
                        _add(tar, f"{m_key}.json", json.dumps(m_meta).encode())
                        n += 1
                        n_mirrored += 1
        receipt = {"sha256": file_sha256(tmp), "n": n, "drops": dict(drops)}
        if mirror_pairs:
            receipt["n_mirrored"] = n_mirrored
        if extended_attachments > 0.0:
            receipt["n_extended"] = n_extended
        atomic_json(shard_path.with_suffix(".receipt.json"), receipt)
        os.replace(tmp, shard_path)
        shard_path.with_suffix(".idx.json").unlink(missing_ok=True)
    finally:
        tmp.unlink(missing_ok=True)
    return {
        "shard": shard_path.name,
        "n": n,
        "n_mirrored": n_mirrored,
        "drops": dict(drops),
        "sec": time.time() - t0,
    }


def render_shards(
    manifest: list[dict],
    split: str,
    out_dir: str | Path,
    shard_size: int = 1000,
    size: int = 384,
    seed: int = 0,
    workers: int = os.cpu_count() or 1,
    skip_existing: bool = True,
    rgroup_probability: float = 0.0,
    real_style: bool = False,
    max_tokens: int | None = None,
    mirror_pairs: bool = False,
    handdrawn_probability: float = 0.0,
    extended_attachments: float = 0.0,
) -> dict:
    """Resume only matching input/settings and checksum-verified completed shards.

    Legacy outputs without manifests/receipts require a new output directory.
    A single writer owns each output directory; .part files are never trusted.
    """
    if max_tokens is not None and max_tokens < 2:
        raise ValueError("max_tokens must be at least 2")
    if not 0 <= rgroup_probability <= 1:
        raise ValueError("rgroup_probability must be in [0, 1]")
    if not 0 <= handdrawn_probability <= 1:
        raise ValueError("handdrawn_probability must be in [0, 1]")
    if not 0 <= extended_attachments <= 1:
        raise ValueError("extended_attachments must be in [0, 1]")
    if extended_attachments > 0.0 and rgroup_probability > 0.0:
        raise ValueError("extended_attachments and rgroup_probability cannot both be > 0")
    if extended_attachments > 0.0 and mirror_pairs:
        raise ValueError("extended_attachments cannot be combined with mirror_pairs")
    if shard_size < 1 or workers < 1:
        raise ValueError("shard_size and workers must be positive")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import ouroboros.labels as labels_module
    from ouroboros.data import augment, rgroups

    identity = {
        "schema": 1,
        "rgroup_probability": rgroup_probability,
        "real_style": real_style,
        "max_tokens": max_tokens,
        "rows_sha256": json_sha256(manifest),
        "rows": len(manifest),
        "split": split,
        "shard_size": shard_size,
        "size": size,
        "seed": seed,
        "renderer": json_sha256(
            [
                inspect.getsource(rendering_module),
                inspect.getsource(augment),
                inspect.getsource(rgroups),
                inspect.getsource(labels_module),
                inspect.getsource(render_row),
                inspect.getsource(_add),
            ]
        ),
        "versions": {
            name: _pkg_version(name) for name in ("rdkit", "pillow", "numpy", "matplotlib")
        },
    }
    if mirror_pairs:
        identity["mirror_pairs"] = True
    if handdrawn_probability > 0.0:
        identity["handdrawn_probability"] = handdrawn_probability
    if extended_attachments > 0.0:
        from ouroboros.data import extended_smiles as ext_module

        identity["extended_attachments"] = extended_attachments
        identity["extended_code"] = json_sha256([inspect.getsource(ext_module)])
    metadata = out_dir / f"{split}.generation.json"
    existing = set(out_dir.glob(f"{split}-*.tar"))
    if metadata.exists():
        if json.loads(metadata.read_text()) != identity:
            raise ValueError("Rendering identity changed; choose a new output directory")
    elif existing:
        raise ValueError("Existing shards have no generation identity; choose a new directory")
    else:
        atomic_json(metadata, identity)
    expected = {
        out_dir / f"{split}-{i // shard_size:06d}.tar" for i in range(0, len(manifest), shard_size)
    }
    if existing - expected:
        raise ValueError("Unexpected shards in output directory")
    jobs = []
    for i in range(0, len(manifest), shard_size):
        path = out_dir / f"{split}-{i // shard_size:06d}.tar"
        if skip_existing and path.exists():
            receipt = path.with_suffix(".receipt.json")
            if not receipt.exists() or json.loads(receipt.read_text())["sha256"] != file_sha256(
                path
            ):
                raise ValueError(f"Unverified or corrupt shard: {path}")
            continue
        jobs.append(
            (
                manifest[i : i + shard_size],
                split,
                path,
                size,
                seed,
                rgroup_probability,
                real_style,
                max_tokens,
                mirror_pairs,
                handdrawn_probability,
                extended_attachments,
            )
        )
    t0 = time.time()
    results = []
    if workers == 1:
        results = [_render_shard(job) for job in jobs]
    elif jobs:
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(_render_shard, jobs))
    drops: Counter = Counter()
    for r in results:
        drops.update(r["drops"])
    stats = {
        "split": split,
        "shards_written": len(results),
        "samples_written": sum(r["n"] for r in results),
        "drops": dict(drops),
        "wall_sec": round(time.time() - t0, 1),
        "workers": workers,
    }
    if mirror_pairs:
        stats["mirrored_written"] = sum(r.get("n_mirrored", 0) for r in results)
    log = out_dir / f"{split}.render.jsonl"
    with open(log, "a") as f:
        f.write(json.dumps(stats) + "\n")
    return stats
