"""Map OCSR predictions to a molecule context for the lab reasoner (YLM).

Input: the predictions CSV written by ``scripts/predict_real.py``
(columns ``id,pred,subset`` and, with ``--min-margin``/``--max-disagreement``,
``accepted,rejection_reason,margin,disagreement``). The ``gold`` column is
never copied: the reasoner must not see reference answers.

Output: one JSON object per image, plus an optional short text block for a prompt.

    python -m lab.molecule_context runs/preds.csv --out runs/context.jsonl --prompt

Status rules (simple and strict; the reasoner should only trust ``ok``):
  invalid   RDKit cannot parse or standardize the prediction
  rejected  the confidence gate in predict_real.py rejected it
  review    parsed, but has R-group/alias pseudo-atoms or unassigned stereo
  ok        none of the above
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDepictor, rdMolDescriptors

from ouroboros.eval.standardize import flat_smiles, standard_inchikey, standardize
from ouroboros.labels import ISOTOPE_LABELS

SCHEMA = "ouroboros.molecule_context/v1"
SCHEMA_FROZEN = True
STATUSES = ("ok", "review", "rejected", "invalid")
SCHEMA_FIELDS = (
    "id",
    "status",
    "usable",
    "pred_raw",
    "subset",
    "smiles",
    "smiles_no_stereo",
    "inchikey",
    "formula",
    "heavy_atoms",
    "stereo_specified",
    "stereo_unassigned",
    "pseudo_atoms",
    "reasons",
    "gate",
    "molfile",
    "schema",
)


@dataclass
class MoleculeContext:
    id: str
    status: str
    usable: bool
    pred_raw: str
    subset: str = ""
    smiles: str | None = None  # standardized, with stereo
    smiles_no_stereo: str | None = None
    inchikey: str | None = None
    formula: str | None = None
    heavy_atoms: int | None = None
    stereo_specified: int = 0
    stereo_unassigned: int = 0
    pseudo_atoms: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    gate: dict = field(default_factory=dict)
    molfile: str | None = None
    schema: str = SCHEMA

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def _as_bool(text: str | None) -> bool | None:
    if text is None or str(text).strip() == "":
        return None
    low = str(text).strip().lower()
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    raise ValueError(f"invalid boolean value: {text!r}")


def _as_float(text: str | None) -> float | None:
    if text is None or str(text).strip() in ("", "None"):
        return None
    return float(text)


def _stereo_counts(mol: Chem.Mol) -> tuple[int, int]:
    specified = unassigned = 0
    for info in Chem.FindPotentialStereo(Chem.Mol(mol)):
        if info.specified == Chem.StereoSpecified.Specified:
            specified += 1
        else:
            unassigned += 1
    return specified, unassigned


def _molfile(mol: Chem.Mol) -> str:
    m = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(m)
    return Chem.MolToMolBlock(m)


def from_prediction(row: dict, *, with_molfile: bool = False) -> MoleculeContext:
    """Build one context record from one predictions-CSV row (a dict)."""
    pred = (row.get("pred") or "").strip()
    ctx = MoleculeContext(id=str(row.get("id", "")), status="invalid", usable=False,
                          pred_raw=pred, subset=row.get("subset", "") or "")
    accepted = _as_bool(row.get("accepted"))
    if accepted is not None:
        ctx.gate = {"accepted": accepted,
                    "rejection_reason": row.get("rejection_reason", "") or "",
                    "margin": _as_float(row.get("margin")),
                    "disagreement": _as_float(row.get("disagreement"))}

    std = standardize(pred)
    if not std.valid:
        ctx.reasons.append(std.reason)
        return ctx

    mol = std.mol
    ctx.smiles = std.smiles
    ctx.smiles_no_stereo = flat_smiles(std)
    ctx.inchikey = standard_inchikey(std)
    ctx.formula = rdMolDescriptors.CalcMolFormula(mol)
    ctx.heavy_atoms = mol.GetNumHeavyAtoms()
    ctx.stereo_specified, ctx.stereo_unassigned = _stereo_counts(mol)
    ctx.pseudo_atoms = sorted({ISOTOPE_LABELS.get(a.GetIsotope(), "*")
                               for a in mol.GetAtoms() if a.GetAtomicNum() == 0})
    if with_molfile:
        ctx.molfile = _molfile(mol)

    if accepted is False:
        ctx.status = "rejected"
        ctx.reasons.extend(r for r in ctx.gate["rejection_reason"].split(";") if r)
        if not ctx.reasons:
            ctx.reasons.append("gate_rejected")
        return ctx
    if ctx.pseudo_atoms:
        ctx.reasons.append("pseudo_atoms")
    if ctx.stereo_unassigned:
        ctx.reasons.append("unassigned_stereo")
    ctx.status = "review" if ctx.reasons else "ok"
    ctx.usable = ctx.status == "ok"
    return ctx


def read_predictions(path: str | Path, *, with_molfile: bool = False) -> list[MoleculeContext]:
    with open(path, encoding="utf-8", newline="") as f:
        return [from_prediction(r, with_molfile=with_molfile) for r in csv.DictReader(f)]


def from_json_dict(data: dict) -> MoleculeContext:
    """Validate and load one frozen ``ouroboros.molecule_context/v1`` record."""
    if "gold" in data:
        raise ValueError("gold field is forbidden in molecule_context records")
    if data.get("schema") != SCHEMA:
        raise ValueError(f"unsupported schema {data.get('schema')!r}; expected {SCHEMA!r}")
    extra = sorted(set(data) - set(SCHEMA_FIELDS))
    if extra:
        raise ValueError(f"unknown field(s) in molecule_context record: {extra}")
    status = data.get("status")
    if status not in STATUSES:
        raise ValueError(f"invalid status {status!r}; expected one of {STATUSES}")
    usable = data.get("usable")
    if not isinstance(usable, bool):
        raise ValueError(f"usable must be a bool, got {usable!r}")
    if usable != (status == "ok"):
        raise ValueError(f"usable={usable} disagrees with status={status!r}")
    if status == "ok" and not data.get("smiles"):
        raise ValueError("status='ok' record must carry a non-empty smiles")
    return MoleculeContext(
        id=str(data["id"]),
        status=status,
        usable=usable,
        pred_raw=str(data.get("pred_raw") or ""),
        subset=str(data.get("subset") or ""),
        smiles=data.get("smiles"),
        smiles_no_stereo=data.get("smiles_no_stereo"),
        inchikey=data.get("inchikey"),
        formula=data.get("formula"),
        heavy_atoms=data.get("heavy_atoms"),
        stereo_specified=int(data.get("stereo_specified", 0)),
        stereo_unassigned=int(data.get("stereo_unassigned", 0)),
        pseudo_atoms=list(data.get("pseudo_atoms") or []),
        reasons=list(data.get("reasons") or []),
        gate=dict(data.get("gate") or {}),
        molfile=data.get("molfile"),
        schema=SCHEMA,
    )


def read_context_jsonl(path: str | Path) -> list[MoleculeContext]:
    """Read a context JSONL file for YLM, enforcing the frozen v1 schema and no ``gold`` field."""
    text = Path(path).read_text(encoding="utf-8")
    return [from_json_dict(json.loads(line)) for line in text.splitlines() if line.strip()]


def _extract_shard_pngs(
    source_shards: str, wanted_ids: set[str], out_dir: Path
) -> dict[str, str]:
    """Extract raw PNG bytes for ``wanted_ids`` from ``shards_dir[:split]``."""
    import os
    import re

    from ouroboros.data.loader import ShardDataset

    drive, rest = os.path.splitdrive(source_shards)
    parts = rest.split(":", 1)
    root = Path(drive + parts[0])
    split = parts[1] if len(parts) > 1 else "train"
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, str] = {}
    used_rel: set[str] = set()
    with ShardDataset(root, split, labeled=False) as ds:
        for i, (shard, entry) in enumerate(ds.entries):
            meta = ds.meta(i)
            rid = str(meta.get("id") if meta.get("id") not in (None, "") else i)
            if rid not in wanted_ids:
                continue
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", rid).strip("._") or f"row_{i}"
            rel = f"images/{safe}.png"
            if rel in used_rel:
                rel = f"images/{safe}_{i}.png"
            used_rel.add(rel)
            (out_dir / rel).write_bytes(ds._read(shard, entry["png"]))
            extracted[rid] = rel
    return extracted


def write_pseudo_manifest(
    contexts: list[MoleculeContext],
    out_path: str | Path,
    *,
    image_template: str = "images/{id}.png",
    source_shards: str | None = None,
    source: str = "pseudo",
    split: str = "train",
    exclude_keys: str | Path | None = None,
    max_tokens: int | None = None,
) -> int:
    """Write ``status=ok`` rows as an ``ingest_real.py`` CSV manifest; return count written."""
    from ouroboros.decode.tokenizer import tokenize
    from ouroboros.eval.standardize import leakage_key

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    excl14: set[str] = set()
    if exclude_keys is not None:
        excl14 = {k[:14] for k in Path(exclude_keys).read_text(encoding="utf-8").split() if k}

    kept: list[MoleculeContext] = []
    for c in contexts:
        if c.status != "ok" or not c.smiles:
            continue
        if excl14:
            lk = leakage_key(standardize(c.smiles))
            if lk is None or lk[:14] in excl14:
                continue
        if max_tokens is not None:
            try:
                if len(tokenize(c.smiles)) + 1 > max_tokens:
                    continue
            except ValueError:
                continue
        kept.append(c)

    extracted = (
        _extract_shard_pngs(source_shards, {c.id for c in kept}, dst.parent)
        if source_shards and kept
        else {}
    )
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["image", "smiles", "source", "split", "id"],
            lineterminator="\n",
        )
        w.writeheader()
        for c in kept:
            if source_shards and c.id not in extracted:
                raise FileNotFoundError(f"id {c.id!r} not found in {source_shards}")
            img_path = extracted.get(c.id) or image_template.format(id=c.id, subset=c.subset)
            w.writerow(
                {
                    "image": img_path,
                    "smiles": c.smiles,
                    "source": c.subset or source,
                    "split": split,
                    "id": c.id,
                }
            )
    return len(kept)


def prompt_block(contexts: list[MoleculeContext]) -> str:
    """Short, plain text for the reasoner. Only ``ok`` rows give a structure."""
    lines = ["Molecules read from figures (OCSR). Trust only status=ok."]
    for c in contexts:
        if c.status == "ok":
            lines.append(f"- {c.id}: ok | SMILES {c.smiles} | formula {c.formula}")
        elif c.status == "review":
            lines.append(
                f"- {c.id}: review ({', '.join(c.reasons)})"
                " | ask a human (confirm with a human before use)"
            )
        else:
            lines.append(f"- {c.id}: {c.status} ({', '.join(c.reasons)}) | structure unknown")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("predictions", help="CSV from scripts/predict_real.py")
    p.add_argument("--out", help="write JSON lines here (default: stdout)")
    p.add_argument("--molfile", action="store_true", help="add a 2D molfile per molecule")
    p.add_argument("--prompt", action="store_true", help="also print the prompt block")
    p.add_argument("--manifest-out", help="write status=ok rows as an ingest_real CSV manifest")
    p.add_argument(
        "--image-template",
        default="images/{id}.png",
        help="image path template for --manifest-out (default: images/{id}.png)",
    )
    p.add_argument(
        "--source-shards",
        default=None,
        help="optional shards_dir[:split] to extract status=ok PNGs next to --manifest-out",
    )
    p.add_argument(
        "--exclude-keys",
        default=None,
        help="optional eval_keys.txt to drop connectivity overlaps in --manifest-out",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="optional decoder max_len filter for --manifest-out",
    )
    a = p.parse_args(argv)
    contexts = read_predictions(a.predictions, with_molfile=a.molfile)
    text = "".join(c.to_json() + "\n" for c in contexts)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if a.manifest_out:
        write_pseudo_manifest(
            contexts,
            a.manifest_out,
            image_template=a.image_template,
            source_shards=a.source_shards,
            exclude_keys=a.exclude_keys,
            max_tokens=a.max_tokens,
        )
    counts = {s: sum(c.status == s for c in contexts) for s in STATUSES}
    print(json.dumps({"rows": len(contexts), **counts}), file=sys.stderr)
    if a.prompt:
        print(prompt_block(contexts), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
