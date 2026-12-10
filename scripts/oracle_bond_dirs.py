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
    registered_coordinates,
)
from ouroboros.decode.stereo_align import atom_cip_map
from ouroboros.eval.standardize import standardize
from ouroboros.labels import labelled_smiles

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TSV = ROOT / "benchmarks" / "stereo-mirror" / "chiral_200.tsv"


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
    reg_xy = registered_coordinates(heavy, img)
    out = {"n_centers": len(gold_cip), "n_wedges": len(labels)}
    for name, xy in (("drawn", drawn_xy), ("registered", reg_xy)):
        if xy is None:
            out[name] = {"failed": True, "centers_ok": 0, "all_ok": False, "smiles_ok": False}
            continue
        mol = apply_bond_labels(heavy, xy, labels, keep_existing=False, ez_from_coords=True)
        cip = atom_cip_map(mol)
        ok = sum(cip.get(a) == c for a, c in gold_cip.items())
        out[name] = {
            "failed": False,
            "centers_ok": ok,
            "all_ok": ok == len(gold_cip),
            "smiles_ok": standardize(labelled_smiles(mol)).smiles == gold,
        }
    out["registered_reflected"] = (
        None if reg_xy is None else is_reflection(drawn_xy, reg_xy)
    )
    return out


def summarize(rows: list[dict]) -> dict:
    n_centers = sum(r["n_centers"] for r in rows)
    out = {"n_drawings": len(rows), "n_centers": n_centers}
    for name in ("drawn", "registered"):
        ok = sum(r[name]["centers_ok"] for r in rows)
        out[name] = {
            "center_recovery": ok / n_centers if n_centers else float("nan"),
            "all_centers_recovered": sum(r[name]["all_ok"] for r in rows) / len(rows),
            "full_stereo_smiles_equal": sum(r[name]["smiles_ok"] for r in rows) / len(rows),
            "registration_failed": sum(r[name]["failed"] for r in rows),
        }
    refl = [r["registered_reflected"] for r in rows if r["registered_reflected"] is not None]
    out["registered_reflection_rate"] = sum(refl) / len(refl) if refl else float("nan")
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
        "failures_registered": [
            {"id": r["id"], **r["registered"], "reflected": r["registered_reflected"]}
            for r in rows if not r["registered"]["all_ok"]
        ],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "failures_registered"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
