"""Oracle study for wedge/hash-based stereo (#157): how many gold CIP labels come back when the
gold wedges are copied onto *registered* 2D atom positions?

    python scripts/oracle_bond_dirs.py --out benchmarks/stereo-bond-dir/oracle_chiral200.json

For every ``chiral_200`` molecule the normal and the mirrored 0-degree drawing are rendered
exactly as in ``scripts/eval_mirror_pairs.py``. The drawn molecule (MolBlock wedges) gives the
gold bond classes and gold CIP labels. Two coordinate sources are compared:

  drawn       the drawing's own 2D coordinates (sanity control, should recover everything)
  registered  ``register_mol_2d_to_image`` of the gold graph onto the rendered image (the
              positions a decoder-side bond head would get at inference)

The gold wedges are then applied with ``apply_bond_labels`` (all chiral tags cleared first) and
RDKit ``AssignChiralTypesFromBondDirs`` assigns the centres. Reported: share of gold R/S centres
recovered, share of drawings with every centre recovered, share with the full stereo SMILES
(E/Z perceived from the same coordinates) equal, and how often the registration picked a
reflected layout. The issue's kill bar is < 90% of centres recovered with registered positions.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from ouroboros.data.render import RenderStyle, depict, label_of, render
from ouroboros.decode.bond_direction import (
    apply_bond_labels,
    drawn_bond_labels,
    is_reflection,
    resolve_registration_reflection,
)
from ouroboros.decode.stereo_align import atom_cip_map, register_mol_2d_to_image
from ouroboros.eval.standardize import standardize
from ouroboros.labels import labelled_smiles

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TSV = ROOT / "benchmarks" / "stereo-mirror" / "chiral_200.tsv"


ARMS = ("drawn", "registered", "registered_rc")
DIAGNOSES = ("wrong_atom", "local_flip", "other")


def _uv_to_xy(uv) -> np.ndarray | None:
    if uv is None:
        return None
    uv = np.asarray(uv, dtype=np.float64)
    return np.stack([uv[:, 0], -uv[:, 1]], axis=1)


def _rigid_align(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """``src`` mapped onto ``dst`` by the least-squares rotation + uniform scale + shift."""
    a = src - src.mean(axis=0)
    b = dst - dst.mean(axis=0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    rot = u @ np.diag([1.0, d]) @ vt
    scale = (s[0] + d * s[1]) / max(float((a**2).sum()), 1e-12)
    return dst.mean(axis=0) + scale * a @ rot


def _cyclic_order(xy: np.ndarray, centre: int, nbrs: list[int]) -> list[int]:
    v = xy[nbrs] - xy[centre]
    return [nbrs[i] for i in np.argsort(np.arctan2(v[:, 1], v[:, 0]))]


def _same_cycle(a: list[int], b: list[int]) -> bool:
    return any(a == b[k:] + b[:k] for k in range(len(b)))


def diagnose_centers(
    heavy: Chem.Mol, drawn_xy: np.ndarray, arm_xy: np.ndarray, wrong: list[int]
) -> tuple[dict[int, str], float]:
    """Classify each wrong centre of a non-reflected layout; also its RMSD in bond lengths.

    After the best proper similarity fit of ``arm_xy`` onto the drawing, a centre is
    ``wrong_atom`` when it or one of its heavy neighbours lands nearest to a different drawn
    atom, ``local_flip`` when its neighbours go round it in the opposite cyclic order (or, for
    two neighbours, on the opposite side), and ``other`` otherwise.
    """
    aligned = _rigid_align(arm_xy, drawn_xy)
    lens = [float(np.linalg.norm(drawn_xy[b.GetBeginAtomIdx()] - drawn_xy[b.GetEndAtomIdx()]))
            for b in heavy.GetBonds()]
    bond = float(np.median(lens)) if lens else 1.0
    rmsd = float(np.sqrt(((aligned - drawn_xy) ** 2).sum(axis=1).mean())) / bond
    nearest = np.linalg.norm(aligned[:, None] - drawn_xy[None], axis=-1).argmin(axis=1)
    out = {}
    for c in wrong:
        nbrs = [a.GetIdx() for a in heavy.GetAtomWithIdx(c).GetNeighbors()]
        if any(int(nearest[i]) != i for i in (c, *nbrs)):
            out[c] = "wrong_atom"
            continue
        flip = False
        if len(nbrs) == 2:
            u0, v0 = drawn_xy[nbrs[0]] - drawn_xy[c], drawn_xy[nbrs[1]] - drawn_xy[c]
            u1, v1 = aligned[nbrs[0]] - aligned[c], aligned[nbrs[1]] - aligned[c]
            s0 = np.sign(u0[0] * v0[1] - u0[1] * v0[0])
            s1 = np.sign(u1[0] * v1[1] - u1[1] * v1[0])
            flip = bool(s0 * s1 < 0)
        elif len(nbrs) >= 3:
            d_ord = _cyclic_order(drawn_xy, c, nbrs)
            a_ord = _cyclic_order(aligned, c, nbrs)
            flip = not _same_cycle(d_ord, a_ord) and _same_cycle(d_ord, a_ord[::-1])
        out[c] = "local_flip" if flip else "other"
    return out, rmsd


def oracle_one(smiles: str, mirror: bool, image_size: int = 384) -> dict:
    std = standardize(smiles)
    style = RenderStyle()
    drawn = depict(std.mol, style, mirror=mirror)
    r = render(std.mol, style, size=image_size, mirror=mirror, seed=0, apply_postprocess=False)
    if r.label != label_of(drawn):
        raise RuntimeError(f"render and depict disagree for {smiles}")
    gold = standardize(r.label).smiles
    heavy = Chem.RemoveHs(drawn)
    gold_cip = atom_cip_map(heavy)
    labels = drawn_bond_labels(drawn)
    img = torch.from_numpy(1.0 - np.asarray(r.image, dtype=np.float32) / 255.0)
    drawn_xy = heavy.GetConformer().GetPositions()[:, :2]
    uv = register_mol_2d_to_image(heavy, list(range(heavy.GetNumAtoms())), image=img)
    rc_uv, flipped = resolve_registration_reflection(heavy, img, uv, style=style)
    coords = {"drawn": drawn_xy, "registered": _uv_to_xy(uv), "registered_rc": _uv_to_xy(rc_uv)}
    out = {"n_centers": len(gold_cip), "n_wedges": len(labels)}
    for name, xy in coords.items():
        if xy is None:
            out[name] = {"failed": True, "centers_ok": 0, "all_ok": False, "smiles_ok": False,
                         "reflected": None}
            continue
        mol = apply_bond_labels(heavy, xy, labels, keep_existing=False, ez_from_coords=True)
        cip = atom_cip_map(mol)
        wrong = sorted(a for a, c in gold_cip.items() if cip.get(a) != c)
        reflected = False if name == "drawn" else is_reflection(drawn_xy, xy)
        out[name] = {
            "failed": False,
            "centers_ok": len(gold_cip) - len(wrong),
            "all_ok": not wrong,
            "smiles_ok": standardize(labelled_smiles(mol)).smiles == gold,
            "reflected": reflected,
        }
        if wrong and not reflected and name != "drawn":
            kinds, rmsd = diagnose_centers(heavy, drawn_xy, xy, wrong)
            out[name]["diagnosis"] = {str(a): k for a, k in kinds.items()}
            out[name]["rmsd_bonds"] = round(rmsd, 4)
    out["registered_reflected"] = out["registered"]["reflected"]
    out["registered_rc_reflected"] = out["registered_rc"]["reflected"]
    out["rc_flipped"] = bool(flipped)
    return out


def _rate(values) -> float:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else float("nan")


def summarize(rows: list[dict]) -> dict:
    n_centers = sum(r["n_centers"] for r in rows)
    out = {"n_drawings": len(rows), "n_centers": n_centers}
    arms = [a for a in ARMS if rows and all(a in r for r in rows)]
    for name in arms:
        ok = sum(r[name]["centers_ok"] for r in rows)
        out[name] = {
            "center_recovery": ok / n_centers if n_centers else float("nan"),
            "all_centers_recovered": sum(r[name]["all_ok"] for r in rows) / len(rows),
            "full_stereo_smiles_equal": sum(r[name]["smiles_ok"] for r in rows) / len(rows),
            "registration_failed": sum(r[name]["failed"] for r in rows),
            "reflection_rate": _rate(r[name].get("reflected") for r in rows),
        }
    out["registered_reflection_rate"] = _rate(r.get("registered_reflected") for r in rows)
    if "registered_rc" not in arms:
        return out
    out["registered_rc_reflection_rate"] = _rate(r["registered_rc_reflected"] for r in rows)
    out["rc_fixed"] = sum(r["registered_rc"]["all_ok"] and not r["registered"]["all_ok"]
                          for r in rows)
    out["rc_broke"] = sum(r["registered"]["all_ok"] and not r["registered_rc"]["all_ok"]
                          for r in rows)
    out["rc_flip_rate"] = _rate(r.get("rc_flipped") for r in rows)
    diag = {}
    for name in ("registered", "registered_rc"):
        hit = [r[name] for r in rows if "diagnosis" in r[name]]
        kinds = [k for h in hit for k in h["diagnosis"].values()]
        rmsd = [h["rmsd_bonds"] for h in hit]
        diag[name] = {
            "n_drawings": len(hit),
            "n_wrong_centers": len(kinds),
            **{k: kinds.count(k) for k in DIAGNOSES},
            "median_rmsd_bonds": float(np.median(rmsd)) if rmsd else float("nan"),
        }
    out["nonreflected_failure_diagnosis"] = diag
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tsv", default=str(DEFAULT_TSV))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    with open(a.tsv, newline="", encoding="utf-8") as f:
        items = list(csv.DictReader(f, delimiter="\t"))[: a.n]
    t0 = time.time()
    per: dict[str, list[dict]] = {"normal": [], "mirror": []}
    for it in items:
        for key, mirror in (("normal", False), ("mirror", True)):
            per[key].append({"id": it["id"], **oracle_one(it["smiles"], mirror)})
    rows = per["normal"] + per["mirror"]
    summary = summarize(rows)
    report = {
        "tsv": str(Path(a.tsv).relative_to(ROOT)) if Path(a.tsv).is_relative_to(ROOT) else a.tsv,
        "angle_deg": 0,
        "n_molecules": len(items),
        "seconds": round(time.time() - t0, 1),
        "all": summary,
        "normal": summarize(per["normal"]),
        "mirror": summarize(per["mirror"]),
        "kill_threshold_center_recovery": a.threshold,
        "registered_passes_threshold": summary["registered"]["center_recovery"] >= a.threshold,
        "registered_rc_passes_threshold": (
            summary["registered_rc"]["center_recovery"] >= a.threshold
        ),
        "failures_registered": [
            {"id": r["id"], **r["registered"]} for r in rows if not r["registered"]["all_ok"]
        ],
        "failures_registered_rc": [
            {"id": r["id"], **r["registered_rc"], "rc_flipped": r["rc_flipped"]}
            for r in rows if not r["registered_rc"]["all_ok"]
        ],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("failures_")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
