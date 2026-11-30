"""Evaluate stereo mirror-pair consistency across released OCSR checkpoints (#137).

    python scripts/eval_mirror_pairs.py --ckpt A --n 200
    python scripts/eval_mirror_pairs.py --ckpt all --n 200 \
        --out benchmarks/stereo-mirror/summary.json \
        --md benchmarks/stereo-mirror/README.md

Given N genuinely chiral molecules (default: 200 molecules from the synthetic ZINC250k test split
committed in ``benchmarks/stereo-mirror/chiral_200.tsv``), renders each molecule normally and
mirrored (``render(..., mirror=True)``) at 0 and 90 degrees on the 384x384 canvas.

For each arm and angle, reports:
  * per-drawing exact match (full stereo) and connectivity accuracy (stereo-free),
  * pair connectivity rate (both normal and mirror drawings get the right connectivity),
  * mirror consistency (among right-connectivity pairs, predicted labels are true enantiomers),
  * both-exact rate (among right-connectivity pairs, both drawings match their true enantiomers),
  * collapse rate (among right-connectivity pairs, both drawings receive the identical SMILES),
  * exact combinatorial chance baseline over RDKit stereoisomers of each molecule,
  * raw integer counts behind every rate.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

from ouroboros.data.build import ComposeConfig, split_of
from ouroboros.data.filter import filter_smiles
from ouroboros.data.render import RenderStyle, render
from ouroboros.data.stereo import defined_stereo
from ouroboros.eval.metrics import bootstrap_ci
from ouroboros.eval.standardize import flat_smiles, standardize
from ouroboros.geometry.propagation import mirror_smiles
from ouroboros.infer import load_checkpoint
from ouroboros.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SMILES_FILE = ROOT / "benchmarks" / "stereo-mirror" / "chiral_200.tsv"
DEFAULT_ANGLES = (0, 90)

ARM_CHECKPOINTS = {
    "A": Path("checkpoints/ouroboros-A.pt"),
    "B": Path("checkpoints/ouroboros-B.pt"),
    "C": Path("checkpoints/ouroboros-C-pure.pt"),
    "C-pure": Path("checkpoints/ouroboros-C-pure.pt"),
    "C_pure": Path("checkpoints/ouroboros-C-pure.pt"),
}


@dataclass(frozen=True)
class ChiralPairItem:
    id: str
    source_smiles: str
    gold_normal: str
    gold_mirror: str
    flat_gold: str
    n_tet: int
    n_stereoisomers: int
    n_chiral_isomers: int
    img_normal: torch.Tensor  # [1, H, W] ink float32 in [0, 1]
    img_mirror: torch.Tensor  # [1, H, W] ink float32 in [0, 1]


def _pil_to_ink_tensor(img) -> torch.Tensor:
    return torch.from_numpy(1.0 - np.asarray(img, dtype=np.float32) / 255.0)[None]


def _stereoisomer_counts(mol: Chem.Mol) -> tuple[int, int]:
    """Return ``(total_tet_isomers, chiral_non_meso_isomers)`` fixing existing E/Z bonds."""
    base = Chem.Mol(mol)
    for atom in base.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    opts = StereoEnumerationOptions(
        tryEmbedding=False,
        onlyUnassigned=True,
        maxIsomers=64,
        unique=True,
    )
    isos = []
    for iso in EnumerateStereoisomers(base, options=opts):
        std = standardize(Chem.MolToSmiles(iso, isomericSmiles=True))
        if std.valid and std.smiles is not None:
            isos.append(std.smiles)
    unique_isos = sorted(set(isos))
    if not unique_isos:
        std0 = standardize(Chem.MolToSmiles(mol, isomericSmiles=True))
        if std0.valid and std0.smiles:
            unique_isos = [std0.smiles]
    n_total = max(len(unique_isos), 1)
    n_chiral = sum(1 for smi in unique_isos if mirror_smiles(smi) != smi)
    return n_total, n_chiral


def build_chiral_pair_items(
    smiles_rows: Sequence[tuple[str, str]],
    *,
    image_size: int = 384,
    style: RenderStyle | None = None,
) -> list[ChiralPairItem]:
    """Render normal and mirrored drawings for each chiral molecule and verify enantiomer labels."""
    draw_style = style or RenderStyle()
    items: list[ChiralPairItem] = []
    for item_id, raw_smi in smiles_rows:
        std = standardize(raw_smi)
        if not std.valid or std.mol is None or std.smiles is None:
            raise ValueError(f"{item_id}: SMILES failed standardization")
        n_tet, _ = defined_stereo(std.mol)
        if n_tet < 1:
            raise ValueError(f"{item_id}: molecule has no defined tetrahedral stereocenter")
        r_norm = render(
            std.mol, draw_style, size=image_size, mirror=False, seed=0, apply_postprocess=False
        )
        r_mirr = render(
            std.mol, draw_style, size=image_size, mirror=True, seed=0, apply_postprocess=False
        )
        std_norm = standardize(r_norm.label)
        std_mirr = standardize(r_mirr.label)
        if not (std_norm.valid and std_mirr.valid and std_norm.smiles and std_mirr.smiles):
            raise ValueError(f"{item_id}: rendered label failed standardization")
        if std_norm.smiles == std_mirr.smiles:
            raise ValueError(f"{item_id}: molecule equals its mirror image (meso/achiral)")
        if mirror_smiles(std_norm.smiles) != std_mirr.smiles:
            raise ValueError(f"{item_id}: mirror rendering did not produce exact enantiomer")
        fg = flat_smiles(std_norm)
        if fg is None or fg != flat_smiles(std_mirr):
            raise ValueError(f"{item_id}: normal and mirror constitutions disagree")
        n_iso, n_chiral_iso = _stereoisomer_counts(std_norm.mol)
        items.append(
            ChiralPairItem(
                id=item_id,
                source_smiles=std.smiles,
                gold_normal=std_norm.smiles,
                gold_mirror=std_mirr.smiles,
                flat_gold=fg,
                n_tet=n_tet,
                n_stereoisomers=n_iso,
                n_chiral_isomers=n_chiral_iso,
                img_normal=_pil_to_ink_tensor(r_norm.image),
                img_mirror=_pil_to_ink_tensor(r_mirr.image),
            )
        )
    return items


def _chance_summary(items: Sequence[ChiralPairItem]) -> dict:
    if not items:
        return {
            "n_pairs": 0,
            "drawing_exact_given_connectivity": None,
            "mirror_consistency": None,
            "collapse_rate": None,
            "both_exact_rate": None,
        }
    draw_ex = [1.0 / it.n_stereoisomers for it in items]
    mirr_con = [it.n_chiral_isomers / float(it.n_stereoisomers**2) for it in items]
    collapse = [1.0 / it.n_stereoisomers for it in items]
    both_ex = [1.0 / float(it.n_stereoisomers**2) for it in items]
    return {
        "n_pairs": len(items),
        "drawing_exact_given_connectivity": round(sum(draw_ex) / len(items), 4),
        "mirror_consistency": round(sum(mirr_con) / len(items), 4),
        "collapse_rate": round(sum(collapse) / len(items), 4),
        "both_exact_rate": round(sum(both_ex) / len(items), 4),
    }


def _rotate_grid(images: torch.Tensor, angle: int) -> torch.Tensor:
    if angle % 90 != 0:
        from ouroboros.data.loader import rotate_images

        ang_t = torch.full((images.shape[0],), float(angle), dtype=torch.float32)
        return rotate_images(images, ang_t)
    k = (angle // 90) % 4
    return images if k == 0 else torch.rot90(images, k=k, dims=(-2, -1))


def evaluate_mirror_pairs(
    items: Sequence[ChiralPairItem],
    predict_fn: Callable[[torch.Tensor], list[str]],
    *,
    angles: Sequence[int] = DEFAULT_ANGLES,
    batch_size: int = 20,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Evaluate ``predict_fn`` on ``items`` across ``angles`` and compute mirror-pair metrics."""
    n_pairs = len(items)
    if n_pairs == 0:
        raise ValueError("items must be non-empty")

    base_norm = torch.stack([it.img_normal for it in items])
    base_mirr = torch.stack([it.img_mirror for it in items])

    by_angle: dict[str, dict] = {}
    t0 = time.perf_counter()
    for angle in angles:
        t_ang = time.perf_counter()
        rot_norm = _rotate_grid(base_norm, int(angle))
        rot_mirr = _rotate_grid(base_mirr, int(angle))
        # Interleave or batch [normal_0..N-1, mirror_0..N-1] for deterministic batched inference
        stacked = torch.cat([rot_norm, rot_mirr], dim=0)
        preds_all: list[str] = []
        with torch.inference_mode():
            for start in range(0, stacked.shape[0], batch_size):
                preds_all.extend(predict_fn(stacked[start : start + batch_size]))
        preds_norm = preds_all[:n_pairs]
        preds_mirr = preds_all[n_pairs:]

        n_drawings = 2 * n_pairs
        n_valid = 0
        n_exact_norm = 0
        n_exact_mirr = 0
        n_conn_norm = 0
        n_conn_mirr = 0
        drawing_exact_flags: list[float] = []
        drawing_conn_flags: list[float] = []

        right_conn_items: list[ChiralPairItem] = []
        n_mirror_consistent = 0
        n_both_exact = 0
        n_inverted_pair = 0
        n_collapsed = 0
        n_collapsed_with_stereo = 0
        n_collapsed_dropped_stereo = 0
        n_other_stereo = 0
        pair_mirror_flags: list[float] = []
        pair_collapse_flags: list[float] = []

        for it, p_norm_raw, p_mirr_raw in zip(items, preds_norm, preds_mirr, strict=True):
            sp_n = standardize(p_norm_raw)
            sp_m = standardize(p_mirr_raw)
            v_n = bool(sp_n.valid and sp_n.smiles is not None)
            v_m = bool(sp_m.valid and sp_m.smiles is not None)
            n_valid += int(v_n) + int(v_m)

            ex_n = bool(v_n and sp_n.smiles == it.gold_normal)
            ex_m = bool(v_m and sp_m.smiles == it.gold_mirror)
            n_exact_norm += int(ex_n)
            n_exact_mirr += int(ex_m)
            drawing_exact_flags.extend([float(ex_n), float(ex_m)])

            c_n = bool(v_n and flat_smiles(sp_n) == it.flat_gold)
            c_m = bool(v_m and flat_smiles(sp_m) == it.flat_gold)
            n_conn_norm += int(c_n)
            n_conn_mirr += int(c_m)
            drawing_conn_flags.extend([float(c_n), float(c_m)])

            if c_n and c_m:
                right_conn_items.append(it)
                assert sp_n.smiles is not None and sp_m.smiles is not None
                if sp_n.smiles == sp_m.smiles:
                    n_collapsed += 1
                    pair_mirror_flags.append(0.0)
                    pair_collapse_flags.append(1.0)
                    n_tet_pred = defined_stereo(sp_n.mol)[0] if sp_n.mol is not None else 0
                    if n_tet_pred > 0:
                        n_collapsed_with_stereo += 1
                    else:
                        n_collapsed_dropped_stereo += 1
                elif mirror_smiles(sp_n.smiles) == sp_m.smiles:
                    n_mirror_consistent += 1
                    pair_mirror_flags.append(1.0)
                    pair_collapse_flags.append(0.0)
                    if ex_n and ex_m:
                        n_both_exact += 1
                    elif sp_n.smiles == it.gold_mirror and sp_m.smiles == it.gold_normal:
                        n_inverted_pair += 1
                else:
                    n_other_stereo += 1
                    pair_mirror_flags.append(0.0)
                    pair_collapse_flags.append(0.0)

        n_exact = n_exact_norm + n_exact_mirr
        n_conn = n_conn_norm + n_conn_mirr
        k_conn_pairs = len(right_conn_items)
        _, ex_lo, ex_hi = bootstrap_ci(drawing_exact_flags, n_resamples=n_boot, seed=seed)
        _, cn_lo, cn_hi = bootstrap_ci(drawing_conn_flags, n_resamples=n_boot, seed=seed)

        if k_conn_pairs > 0:
            mc_rate = round(n_mirror_consistent / k_conn_pairs, 4)
            col_rate = round(n_collapsed / k_conn_pairs, 4)
            be_rate = round(n_both_exact / k_conn_pairs, 4)
            oth_rate = round(n_other_stereo / k_conn_pairs, 4)
            if k_conn_pairs >= 2:
                _, mc_lo, mc_hi = bootstrap_ci(pair_mirror_flags, n_resamples=n_boot, seed=seed)
                _, cl_lo, cl_hi = bootstrap_ci(pair_collapse_flags, n_resamples=n_boot, seed=seed)
                mc_ci = [round(mc_lo, 4), round(mc_hi, 4)]
                cl_ci = [round(cl_lo, 4), round(cl_hi, 4)]
            else:
                mc_ci = [mc_rate, mc_rate]
                cl_ci = [col_rate, col_rate]
        else:
            mc_rate = None
            col_rate = None
            be_rate = None
            oth_rate = None
            mc_ci = None
            cl_ci = None

        by_angle[str(angle)] = {
            "angle": int(angle),
            "n_pairs": n_pairs,
            "n_drawings": n_drawings,
            "counts": {
                "valid_drawings": n_valid,
                "exact_drawings": n_exact,
                "exact_normal": n_exact_norm,
                "exact_mirror": n_exact_mirr,
                "connectivity_drawings": n_conn,
                "connectivity_normal": n_conn_norm,
                "connectivity_mirror": n_conn_mirr,
                "pairs_both_connectivity_correct": k_conn_pairs,
                "pairs_mirror_consistent": n_mirror_consistent,
                "pairs_both_exact": n_both_exact,
                "pairs_inverted_enantiomers": n_inverted_pair,
                "pairs_collapsed_same_label": n_collapsed,
                "pairs_collapsed_with_stereo": n_collapsed_with_stereo,
                "pairs_collapsed_dropped_stereo": n_collapsed_dropped_stereo,
                "pairs_other_stereo_mismatch": n_other_stereo,
            },
            "rates": {
                "valid_rate": round(n_valid / n_drawings, 4),
                "exact_rate": round(n_exact / n_drawings, 4),
                "exact_ci95": [round(ex_lo, 4), round(ex_hi, 4)],
                "connectivity_rate": round(n_conn / n_drawings, 4),
                "connectivity_ci95": [round(cn_lo, 4), round(cn_hi, 4)],
                "pair_connectivity_rate": round(k_conn_pairs / n_pairs, 4),
                "mirror_consistency": mc_rate,
                "mirror_consistency_ci95": mc_ci,
                "both_exact_rate": be_rate,
                "collapse_rate": col_rate,
                "collapse_ci95": cl_ci,
                "other_stereo_rate": oth_rate,
                "unconditional_mirror_consistent_rate": round(n_mirror_consistent / n_pairs, 4),
                "unconditional_both_exact_rate": round(n_both_exact / n_pairs, 4),
            },
            "chance_baseline_all_pairs": _chance_summary(items),
            "chance_baseline_right_connectivity_pairs": _chance_summary(right_conn_items),
            "elapsed_seconds": round(time.perf_counter() - t_ang, 2),
        }

    return {
        "n_pairs": n_pairs,
        "angles": [int(a) for a in angles],
        "chance_baseline_all_pairs": _chance_summary(items),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "by_angle": by_angle,
    }


def read_chiral_list(path: Path, limit: int | None = None) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with path.open(newline="", encoding="utf-8") as f:
        first = f.readline()
        if not first:
            raise ValueError(f"empty chiral list: {path}")
        f.seek(0)
        if "\t" in first and "smiles" in first.lower():
            reader = csv.DictReader(f, delimiter="\t")
            for idx, r in enumerate(reader):
                rid = str(r.get("id") or f"chiral_{idx:03d}").strip()
                smi = str(r["smiles"]).strip()
                rows.append((rid, smi))
                if limit is not None and len(rows) >= limit:
                    break
        elif "," in first and "smiles" in first.lower():
            reader = csv.DictReader(f)
            for idx, r in enumerate(reader):
                rid = str(r.get("id") or f"chiral_{idx:03d}").strip()
                smi = str(r["smiles"]).strip()
                rows.append((rid, smi))
                if limit is not None and len(rows) >= limit:
                    break
        else:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                smi = parts[0]
                rid = parts[1] if len(parts) > 1 else f"chiral_{idx:03d}"
                rows.append((rid, smi))
                if limit is not None and len(rows) >= limit:
                    break
    if limit is not None and len(rows) < limit:
        raise ValueError(f"requested {limit} chiral molecules from {path}, found {len(rows)}")
    return rows


def build_chiral_list_from_zinc_test(
    out_path: Path, n: int = 200, cache_dir: Path = Path("data_cache")
) -> Path:
    """Deterministically extract ``n`` chiral ZINC250k synthetic-test-split molecules."""
    from ouroboros.data.sources import SOURCES, fetch, iter_smiles
    from ouroboros.decode.tokenizer import SmilesTokenizer

    tok = SmilesTokenizer.load(ROOT / "configs" / "vocab.json")
    compose_cfg = ComposeConfig()
    zinc_csv = fetch("zinc250k", cache_dir)
    style = RenderStyle()
    seen_key14: set[str] = set()
    picked: list[dict] = []
    for raw_smi in iter_smiles(zinc_csv, smiles_column=SOURCES["zinc250k"].smiles_column):
        mol_f, why = filter_smiles(raw_smi)
        if mol_f is None or why != "ok":
            continue
        std = standardize(Chem.MolToSmiles(mol_f, isomericSmiles=True))
        if not std.valid or std.mol is None or std.smiles is None:
            continue
        n_tet, n_db = defined_stereo(std.mol)
        if n_tet < 1:
            continue
        flat_mol = Chem.Mol(std.mol)
        Chem.RemoveStereochemistry(flat_mol)
        ik = Chem.MolToInchiKey(flat_mol)
        if not ik:
            continue
        key14 = ik[:14]
        if key14 in seen_key14 or split_of(key14, compose_cfg) != "test":
            continue
        try:
            ids = tok.encode(std.smiles)
        except ValueError:
            continue
        if tok.unk_id in ids or len(ids) > 120:
            continue
        try:
            r0 = render(std.mol, style, size=384, mirror=False, seed=0, apply_postprocess=False)
            r1 = render(std.mol, style, size=384, mirror=True, seed=0, apply_postprocess=False)
        except Exception:  # noqa: BLE001
            continue
        s0, s1 = standardize(r0.label), standardize(r1.label)
        if not (s0.valid and s1.valid and s0.smiles == std.smiles):
            continue
        if s0.smiles == s1.smiles or mirror_smiles(s0.smiles) != s1.smiles:
            continue
        seen_key14.add(key14)
        picked.append(
            {
                "id": f"zinc_test_{len(picked):03d}",
                "key14": key14,
                "n_tet": n_tet,
                "n_db": n_db,
                "smiles": std.smiles,
            }
        )
        if len(picked) >= n:
            break
    if len(picked) < n:
        raise RuntimeError(f"only found {len(picked)} chiral test molecules (wanted {n})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["id", "key14", "n_tet", "n_db", "smiles"],
            delimiter="\t",
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(picked)
    return out_path


def _resolve_arm_spec(spec: str) -> tuple[str, Path]:
    if spec in ARM_CHECKPOINTS:
        canonical_name = "C_pure" if spec in ("C", "C-pure", "C_pure") else spec
        return canonical_name, ROOT / ARM_CHECKPOINTS[spec]
    p = Path(spec)
    return p.stem, p


def render_markdown(summary: dict) -> str:
    n_pairs = summary["n_pairs"]
    chance = summary["chance_baseline_all_pairs"]
    lines = [
        f"# Stereo Mirror-Pair Consistency (`n = {n_pairs}` chiral test molecules)",
        "",
        "Tests whether released `v0.1.0-alpha` checkpoints read 2D wedge/hash bond direction at",
        f"all. Each of `{n_pairs}` chiral molecules from the molecule-disjoint ZINC250k synthetic",
        "`test` split (`benchmarks/stereo-mirror/chiral_200.tsv`, zero train/val overlap) is",
        "rendered normally and mirrored (`render(..., mirror=True)`, which reflects `x -> -x`",
        "while keeping wedge/hash flags so every tetrahedral center inverts to the true",
        "enantiomer) at `0°` and `90°`.",
        "",
        (
            "| Arm | Angle | Exact / 400 drawings | Drawing conn. | "
            "Both-pair conn. (`K / 200`) | Mirror consistency (`n / K`) | "
            "Both exact (`n / K`) | Collapse same label (`n / K`) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, arm_data in summary["arms"].items():
        for ang_key, r in arm_data["by_angle"].items():
            c = r["counts"]
            rt = r["rates"]
            k = c["pairs_both_connectivity_correct"]
            mc = (
                f"**{rt['mirror_consistency']:.1%}** (`{c['pairs_mirror_consistent']}/{k}`)"
                if rt["mirror_consistency"] is not None
                else f"– (`0/{k}`)"
            )
            be = (
                f"{rt['both_exact_rate']:.1%} (`{c['pairs_both_exact']}/{k}`)"
                if rt["both_exact_rate"] is not None
                else f"– (`0/{k}`)"
            )
            col = (
                f"**{rt['collapse_rate']:.1%}** (`{c['pairs_collapsed_same_label']}/{k}`)"
                if rt["collapse_rate"] is not None
                else f"– (`0/{k}`)"
            )
            conn_str = (
                f"{rt['connectivity_rate']:.1%} "
                f"(`{c['connectivity_drawings']}/{r['n_drawings']}`)"
            )
            lines.append(
                f"| **`{arm_name}`** | `{ang_key}°` | "
                f"{rt['exact_rate']:.1%} (`{c['exact_drawings']}/{r['n_drawings']}`) | "
                f"{conn_str} | "
                f"{rt['pair_connectivity_rate']:.1%} (`{k}/{r['n_pairs']}`) | "
                f"{mc} | {be} | {col} |"
            )
    draw_ch = chance["drawing_exact_given_connectivity"]
    mirr_ch = chance["mirror_consistency"]
    lines += [
        "",
        "## Chance Baseline (Uniform Random Stereoisomer Assignment Given Connectivity)",
        "",
        f"Across all `{n_pairs}` chiral molecules (mean `1 / M_i` over RDKit-enumerated",
        "tetrahedral stereoisomers):",
        f"- Per-drawing exact match given connectivity: **`{draw_ch:.1%}`**",
        f"- Pair mirror consistency (`pred_mirror == mirror(pred_normal)`): **`{mirr_ch:.1%}`**",
        f"- Pair both-exact rate: **`{chance['both_exact_rate']:.1%}`**",
        f"- Pair same-label collapse rate: **`{chance['collapse_rate']:.1%}`**",
        "",
        "## Interpretation",
        "",
        "- A model that genuinely reads wedge/hash orientation has high **mirror consistency**",
        "  (approaching `100%`) and near-zero **collapse rate**.",
        "- A model that ignores visual wedges and emits its memorized training-prior stereoisomer",
        "  for a given molecular graph outputs the **identical** label on both normal and mirrored",
        "  drawings (`collapse_rate -> 100%`, `mirror_consistency -> 0%`, while single-drawing",
        "  exact match given connectivity still hovers near the `~40%` stereoisomer chance rate!).",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python -m ouroboros.weights fetch --arm A",
        "python -m ouroboros.weights fetch --arm B",
        "python -m ouroboros.weights fetch --arm C --pure-torch",
        "python scripts/eval_mirror_pairs.py --ckpt all --n 200 \\",
        "    --out benchmarks/stereo-mirror/summary.json \\",
        "    --md benchmarks/stereo-mirror/README.md",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--ckpt",
        action="append",
        required=False,
        help="arm name (A, B, C, C-pure, all) or checkpoint path; repeatable",
    )
    ap.add_argument("--n", type=int, default=200, help="number of chiral molecules (default: 200)")
    ap.add_argument("--angles", type=int, nargs="+", default=list(DEFAULT_ANGLES))
    ap.add_argument("--smiles-file", type=Path, default=DEFAULT_SMILES_FILE)
    ap.add_argument(
        "--build-smiles-from-zinc",
        action="store_true",
        help="build --smiles-file deterministically from the ZINC250k synthetic test split",
    )
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument(
        "--align-stereo",
        action="store_true",
        help="reconcile decoded SMILES stereochemistry with SpatialStereoHead / TokenAtomCIPHead",
    )
    ap.add_argument(
        "--align-stereo-mode",
        choices=("none", "net_count", "bipartite", "token_cip_fusion"),
        default=None,
        help="explicit stereo alignment mode (overrides --align-stereo default)",
    )
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--md", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.build_smiles_from_zinc:
        built = build_chiral_list_from_zinc_test(args.smiles_file, n=args.n)
        print(json.dumps({"built_smiles_file": str(built), "n": args.n}, indent=2))
        if not args.ckpt:
            return 0

    ckpts_raw = args.ckpt or ["C-pure"]
    expanded: list[tuple[str, Path]] = []
    for spec in ckpts_raw:
        if spec == "all":
            for arm_key in ("A", "B", "C-pure"):
                expanded.append(_resolve_arm_spec(arm_key))
        else:
            expanded.append(_resolve_arm_spec(spec))

    if not args.smiles_file.is_file():
        raise FileNotFoundError(
            f"Chiral molecule list not found: {args.smiles_file}. "
            "Pass --build-smiles-from-zinc to materialize it from ZINC250k."
        )

    torch.set_num_threads(args.threads)
    smiles_rows = read_chiral_list(args.smiles_file, limit=args.n)
    items = build_chiral_pair_items(smiles_rows, image_size=384)

    arms_out: dict[str, dict] = {}
    for arm_name, ckpt_path in expanded:
        model, _ = load_checkpoint(ckpt_path, device="cpu", apply_int8=True)
        model.eval()
        if args.align_stereo_mode is not None:
            pred_fn = lambda imgs, m=model, mode=args.align_stereo_mode: m.generate(
                imgs, align_stereo=(mode != "none"), align_mode=mode
            )
        elif args.align_stereo:
            pred_fn = lambda imgs, m=model: m.generate(imgs, align_stereo=True)
        else:
            pred_fn = model.generate
        res = evaluate_mirror_pairs(
            items,
            pred_fn,
            angles=args.angles,
            batch_size=args.batch_size,
        )
        arms_out[arm_name] = {
            "checkpoint": ckpt_path.name,
            "checkpoint_sha256": file_sha256(ckpt_path),
            **res,
        }

    summary = {
        "benchmark": "stereo-mirror-pairs",
        "smiles_file": str(args.smiles_file.relative_to(ROOT)).replace("\\", "/")
        if args.smiles_file.resolve().is_relative_to(ROOT)
        else str(args.smiles_file),
        "smiles_file_sha256": file_sha256(args.smiles_file),
        "n_pairs": len(items),
        "angles": [int(a) for a in args.angles],
        "threads": args.threads,
        "int8_decoder": True,
        "chance_baseline_all_pairs": _chance_summary(items),
        "arms": arms_out,
    }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(render_markdown(summary), encoding="utf-8")

    compact = {
        arm: {
            ang: {
                "exact_rate": d["rates"]["exact_rate"],
                "pair_connectivity_rate": d["rates"]["pair_connectivity_rate"],
                "mirror_consistency": d["rates"]["mirror_consistency"],
                "collapse_rate": d["rates"]["collapse_rate"],
            }
            for ang, d in data["by_angle"].items()
        }
        for arm, data in arms_out.items()
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
