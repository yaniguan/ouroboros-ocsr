"""Run public external OCSR baselines (MolScribe) on the repo dev-test set & audit parity (#139).

    python scripts/run_external_baseline.py --model molscribe \
        --manifest real_data/subset100/manifest.csv \
        --shards real/subset100 \
        --out-dir benchmarks/external-molscribe

Runs the public MIT-licensed ``MolScribe`` checkpoint (``yujieq/MolScribe``,
``swin_base_char_aux_1m.pth``) on CPU over the exact 298-image ``subset100`` dev-test set,
writes ``preds.csv`` (``id,gold,pred,subset`` — IDs and SMILES only, zero images), scores it
with ``ouroboros.eval.harness`` (``--protocol both``), and verifies per-sample agreement against
MolScribe's own upstream ``SmilesEvaluator`` / ``canonicalize_smiles`` implementation.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
import types
from collections.abc import Sequence
from pathlib import Path

import torch

from ouroboros.data.loader import ShardDataset
from ouroboros.eval import harness
from ouroboros.eval.molscribe_parity import score_molscribe_pair
from ouroboros.eval.standardize import standardize
from ouroboros.provenance import file_sha256

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_REPO = "yujieq/MolScribe"
DEFAULT_HF_FILENAME = "swin_base_char_aux_1m.pth"


def _ensure_onmt_py311_shim() -> None:
    """Bypass OpenNMT-py 2.2.0's unused ``torchtext.data`` training imports on PyTorch 2.x.

    MolScribe's inference decoder uses only ``onmt.decoders.decoder.DecoderBase``,
    ``onmt.modules`` attention/FFN layers, and ``onmt.utils.misc.sequence_mask`` — none of which
    depend on ``torchtext``.
    """
    if "torchtext" not in sys.modules and importlib.util.find_spec("torchtext") is None:
        tt = types.ModuleType("torchtext")
        tt_data = types.ModuleType("torchtext.data")
        for cls_name in ("Field", "RawField", "LabelField", "Iterator", "Dataset", "Example"):
            setattr(tt_data, cls_name, type(cls_name, (), {}))
        tt_vocab = types.ModuleType("torchtext.vocab")
        tt_vocab.Vocab = type("Vocab", (), {})  # type: ignore[attr-defined]
        tt.data = tt_data  # type: ignore[attr-defined]
        tt.vocab = tt_vocab  # type: ignore[attr-defined]
        sys.modules["torchtext"] = tt
        sys.modules["torchtext.data"] = tt_data
        sys.modules["torchtext.vocab"] = tt_vocab

    if "onmt" not in sys.modules:
        spec = importlib.util.find_spec("onmt")
        if spec is not None and spec.origin is not None:
            pkg = types.ModuleType("onmt")
            pkg.__path__ = [str(Path(spec.origin).parent)]
            pkg.__package__ = "onmt"
            pkg.__spec__ = spec
            sys.modules["onmt"] = pkg


def load_molscribe_model(
    ckpt_path: Path | None = None,
    *,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_filename: str = DEFAULT_HF_FILENAME,
    cache_dir: Path = ROOT / "checkpoints" / "molscribe",
    device: str = "cpu",
    num_workers: int = 1,
) -> tuple[object, Path]:
    _ensure_onmt_py311_shim()
    from molscribe import MolScribe

    if ckpt_path is None or not ckpt_path.is_file():
        from huggingface_hub import hf_hub_download

        cache_dir.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(hf_repo, hf_filename, local_dir=str(cache_dir))
        ckpt_path = Path(downloaded)
    model = MolScribe(str(ckpt_path), device=torch.device(device), num_workers=num_workers)
    return model, ckpt_path


def collect_eval_items(manifest_path: Path | None, shards_dir: Path | None) -> list[dict]:
    """Return the exact ingested dev-test items ``[{id, gold, raw_gold, subset, image_path}]``."""
    raw_lookup: dict[tuple[str, str], dict] = {}
    if manifest_path is not None and manifest_path.is_file():
        with manifest_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                src = (row.get("source") or "").strip()
                rid = str(row.get("id") or "").strip()
                img_rel = Path(row["image"])
                img_abs = img_rel if img_rel.is_absolute() else (manifest_path.parent / img_rel)
                raw_lookup[(src, rid)] = {
                    "raw_gold": row["smiles"],
                    "image_path": img_abs,
                }

    items: list[dict] = []
    if shards_dir is not None and shards_dir.is_dir():
        with ShardDataset(shards_dir, "test", image_size=384) as ds:
            for i in range(len(ds)):
                meta = ds.meta(i)
                src = str(meta.get("source") or "")
                rid = str(meta.get("id") if meta.get("id") not in (None, "") else i)
                raw_info = raw_lookup.get((src, rid), {})
                img_path = raw_info.get("image_path")
                raw_gold = meta.get("raw_smiles", raw_info.get("raw_gold", meta["smiles"]))
                items.append(
                    {
                        "id": rid,
                        "gold": meta["smiles"],
                        "raw_gold": raw_gold,
                        "subset": src,
                        "image_path": img_path if (img_path and img_path.is_file()) else None,
                        "shard_index": i,
                    }
                )
        return items

    if manifest_path is None or not manifest_path.is_file():
        raise FileNotFoundError(
            "Pass --shards or --manifest pointing to materialized dev-test data"
        )
    with manifest_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            std = standardize(row["smiles"])
            if not std.valid or std.smiles is None:
                continue
            src = (row.get("source") or "").strip()
            rid = str(row.get("id") or "").strip()
            img_rel = Path(row["image"])
            img_abs = img_rel if img_rel.is_absolute() else (manifest_path.parent / img_rel)
            items.append(
                {
                    "id": rid,
                    "gold": std.smiles,
                    "raw_gold": row["smiles"],
                    "subset": src,
                    "image_path": img_abs,
                    "shard_index": None,
                }
            )
    return items


def audit_upstream_molscribe_parity(
    rows: Sequence[dict],
    *,
    label: str = "molscribe_subset100",
) -> dict:
    """Compare upstream ``molscribe.evaluate.canonicalize_smiles`` vs ``score_molscribe_pair``."""
    _ensure_onmt_py311_shim()
    from molscribe.evaluate import canonicalize_smiles as upstream_canon

    n = len(rows)
    exact_agree = 0
    flat_agree = 0
    valid_agree = 0
    upstream_exact_hits = 0
    parity_exact_hits = 0
    upstream_flat_hits = 0
    parity_flat_hits = 0
    discrepancies: list[dict] = []

    for r in rows:
        rid = str(r["id"])
        subset = str(r.get("subset") or "")
        gold = str(r["gold"])
        pred = str(r["pred"] or "")

        # Upstream SmilesEvaluator.evaluate() rules (molscribe/evaluate.py lines 48-75):
        #   canon_smiles (Table 2 main metric): ignore_cistrans=True, ignore_chiral=False
        #   graph (stereo-free):                ignore_cistrans=False, ignore_chiral=True
        g_cis, g_ok = upstream_canon(gold, ignore_chiral=False, ignore_cistrans=True)
        p_cis, p_ok = upstream_canon(pred, ignore_chiral=False, ignore_cistrans=True)
        g_cis_cmp = g_cis if (g_cis != "") else "<empty>"
        up_exact = bool(g_cis_cmp == p_cis)

        g_ch, _ = upstream_canon(gold, ignore_chiral=True, ignore_cistrans=False)
        p_ch, _ = upstream_canon(pred, ignore_chiral=True, ignore_cistrans=False)
        g_ch_cmp = g_ch if (g_ch != "") else "<empty>"
        up_flat = bool(g_ch_cmp == p_ch)
        up_valid = bool(p_ok)

        our = score_molscribe_pair(pred, gold)
        upstream_exact_hits += int(up_exact)
        parity_exact_hits += int(our.exact)
        upstream_flat_hits += int(up_flat)
        parity_flat_hits += int(our.exact_flat)

        ex_same = up_exact == our.exact
        fl_same = up_flat == our.exact_flat
        va_same = up_valid == our.valid
        exact_agree += int(ex_same)
        flat_agree += int(fl_same)
        valid_agree += int(va_same)

        if not (ex_same and fl_same):
            reason = _classify_discrepancy(gold, pred, g_ok=g_ok, p_ok=p_ok)
            discrepancies.append(
                {
                    "id": rid,
                    "subset": subset,
                    "upstream_exact": up_exact,
                    "ouroboros_molscribe_parity_exact": our.exact,
                    "upstream_flat": up_flat,
                    "ouroboros_molscribe_parity_flat": our.exact_flat,
                    "upstream_pred_valid": up_valid,
                    "ouroboros_molscribe_parity_valid": our.valid,
                    "reason": reason,
                }
            )

    return {
        "dataset_label": label,
        "n_samples": n,
        "upstream_canon_smiles_exact": round(upstream_exact_hits / max(n, 1), 4),
        "ouroboros_molscribe_parity_exact": round(parity_exact_hits / max(n, 1), 4),
        "upstream_graph_flat_exact": round(upstream_flat_hits / max(n, 1), 4),
        "ouroboros_molscribe_parity_flat_exact": round(parity_flat_hits / max(n, 1), 4),
        "per_sample_exact_agreement_count": exact_agree,
        "per_sample_exact_agreement_rate": round(exact_agree / max(n, 1), 4),
        "per_sample_flat_agreement_count": flat_agree,
        "per_sample_flat_agreement_rate": round(flat_agree / max(n, 1), 4),
        "per_sample_valid_agreement_count": valid_agree,
        "per_sample_valid_agreement_rate": round(valid_agree / max(n, 1), 4),
        "n_discrepancies": len(discrepancies),
        "discrepancies": discrepancies,
    }


def _classify_discrepancy(gold: str, pred: str, *, g_ok: bool, p_ok: bool) -> str:
    import re

    if not g_ok:
        return "gold_unparsable_in_upstream_without_ouroboros_rgroup_parser"
    if "." in pred or "." in gold:
        return "salt_or_counterion_stripped_by_charge_parent_in_molscribe_parity"
    if re.search(r"\[R\d+\]|\[\d+\*\]", gold) or re.search(r"\[R\d+\]|\[\d+\*\]", pred):
        return "numbered_rgroup_kept_as_isotope_dummy_in_upstream_vs_collapsed_star_in_parity"
    if re.search(r"\[(?:Ph|Me|Et|OMe|OEt|Boc|Ac|Bn|Ts|Bz|CO2Me|CO2Et)\]", gold + pred):
        return "abbreviation_token_expanded_in_parity_vs_collapsed_to_star_in_upstream_eval"
    if ("/" in gold or "\\" in gold or "/" in pred or "\\" in pred) and p_ok:
        return "ez_slash_removal_vs_ring_or_tetrahedral_reperception"
    return "charge_normalization_or_canonicalization_difference"


def _render_summary_md(
    summary: dict,
    harness_report: dict,
    parity_molscribe: dict,
    parity_frozen: dict | None,
) -> str:
    ms_by_sub = {g["subset"]: g for g in harness_report["molscribe_groups"]}
    ou_by_sub = {g["subset"]: g for g in harness_report["groups"]}
    ouro_dev = summary["ouroboros_same_298_comparison"]

    lines = [
        "# Public `MolScribe` Baseline on the Exact 298-Image `subset100` Dev-Test",
        "",
        "Direct same-image evaluation of public **MolScribe** (`thomas0809/MolScribe` v1.1.1,",
        f"MIT; Hugging Face `{summary['hf_repo']}/{summary['checkpoint_filename']}`, CPU) on the",
        "exact **298-image `subset100` dev-test set** (`ACS 100`, `UOB 100`, `USPTO 98`;",
        "`49 has_stereo`, `249 no_stereo`), scored with `eval_predictions.py --protocol both`",
        "and cross-checked sample-by-sample against MolScribe's upstream `SmilesEvaluator`.",
        "",
        "> **Training-domain note:** `swin_base_char_aux_1m.pth` was trained on **1M+ USPTO",
        "> patent molecules** (plus synthetic Indigo depictions with explicit superatom/R-group",
        "> supervision), giving MolScribe a direct **in-domain patent training advantage** on",
        "> `USPTO`, whereas Ouroboros `v0.1.0-alpha` trained on 200k synthetic ZINC/MOSES",
        "> renderings only and `finetune-v2` fine-tuned on `VERDICT-PMC` + 50k synthetic.",
        "",
        "## Same-298-Image Comparison (`subset100` dev-test)",
        "",
        (
            "| Model | Protocol | All (`n=298`) | ACS (`n=100`) | UOB (`n=100`) | "
            "USPTO (`n=98`) | `has_stereo` (`n=49`) | `no_stereo` (`n=249`) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt_ci(g: dict) -> str:
        lo, hi = g["exact_ci95"]
        return f"**{g['exact']:.1%}** (`{lo:.1%}–{hi:.1%}`)"

    lines.append(
        f"| **MolScribe (`swin_base_char_aux_1m`)** | Strict Ouroboros | "
        f"{_fmt_ci(ou_by_sub['ALL'])} | {ou_by_sub['ACS']['exact']:.1%} | "
        f"{ou_by_sub['UOB']['exact']:.1%} | {ou_by_sub['USPTO']['exact']:.1%} | "
        f"{ou_by_sub['has_stereo']['exact']:.1%} | {ou_by_sub['no_stereo']['exact']:.1%} |"
    )
    lines.append(
        f"| **MolScribe (`swin_base_char_aux_1m`)** | MolScribe parity | "
        f"{_fmt_ci(ms_by_sub['ALL'])} | {ms_by_sub['ACS']['exact']:.1%} | "
        f"{ms_by_sub['UOB']['exact']:.1%} | {ms_by_sub['USPTO']['exact']:.1%} | "
        f"{ms_by_sub['has_stereo']['exact']:.1%} | {ms_by_sub['no_stereo']['exact']:.1%} |"
    )
    for row in ouro_dev:
        hs = f"{row['has_stereo']:.1%}" if row["has_stereo"] is not None else "–"
        ns = f"{row['no_stereo']:.1%}" if row["no_stereo"] is not None else "–"
        lines.append(
            f"| {row['label']} | {row['protocol']} | "
            f"**{row['all']:.1%}** (`{row['ci'][0]:.1%}–{row['ci'][1]:.1%}`) | "
            f"{row['acs']:.1%} | {row['uob']:.1%} | {row['uspto']:.1%} | "
            f"{hs} | {ns} |"
        )

    ms_cnt = parity_molscribe["per_sample_exact_agreement_count"]
    ms_n = parity_molscribe["n_samples"]
    fl_cnt = parity_molscribe["per_sample_flat_agreement_count"]
    lines += [
        "",
        (
            "## Per-Sample Evaluator Parity "
            "(`molscribe.evaluate.SmilesEvaluator` vs `ouroboros/eval/molscribe_parity.py`)"
        ),
        "",
        f"- **On MolScribe `subset100` predictions (`n = {ms_n}`):**",
        f"  - Exact-match (`canon_smiles`, tetrahedral kept, `E/Z` stripped) per-sample agreement: "
        f"**`{parity_molscribe['per_sample_exact_agreement_rate']:.2%}`** (`{ms_cnt}/{ms_n}`; "
        f"upstream `{parity_molscribe['upstream_canon_smiles_exact']:.2%}` vs "
        f"`molscribe_parity.py` `{parity_molscribe['ouroboros_molscribe_parity_exact']:.2%}`).",
        f"  - Stereo-free graph (`exact_flat`) per-sample agreement: "
        f"**`{parity_molscribe['per_sample_flat_agreement_rate']:.2%}`** (`{fl_cnt}/{ms_n}`).",
        f"  - Discrepancies: `{parity_molscribe['n_discrepancies']}`.",
    ]
    if parity_molscribe["discrepancies"]:
        lines.append("")
        lines.append(
            "| ID | Subset | Upstream `canon_smiles` | `molscribe_parity.py` | Cause |"
        )
        lines.append("|---|---|---|---|---|")
        for d in parity_molscribe["discrepancies"]:
            lines.append(
                f"| `{d['id']}` | `{d['subset']}` | `{d['upstream_exact']}` | "
                f"`{d['ouroboros_molscribe_parity_exact']}` | `{d['reason']}` |"
            )

    if parity_frozen is not None:
        fr_cnt = parity_frozen["per_sample_exact_agreement_count"]
        fr_n = parity_frozen["n_samples"]
        lines += [
            f"- **On Ouroboros `frozen-test-v2` predictions (`n = {fr_n}`):**",
            f"  - Exact-match per-sample agreement: "
            f"**`{parity_frozen['per_sample_exact_agreement_rate']:.2%}`** (`{fr_cnt}/{fr_n}`; "
            f"upstream `{parity_frozen['upstream_canon_smiles_exact']:.2%}` vs "
            f"`molscribe_parity.py` `{parity_frozen['ouroboros_molscribe_parity_exact']:.2%}`).",
            f"  - Discrepancies: `{parity_frozen['n_discrepancies']}`.",
        ]
        if parity_frozen["discrepancies"]:
            lines.append("")
            lines.append(
                "| ID | Subset | Upstream `canon_smiles` | `molscribe_parity.py` | Cause |"
            )
            lines.append("|---|---|---|---|---|")
            for d in parity_frozen["discrepancies"]:
                lines.append(
                    f"| `{d['id']}` | `{d['subset']}` | `{d['upstream_exact']}` | "
                    f"`{d['ouroboros_molscribe_parity_exact']}` | `{d['reason']}` |"
                )

    lines += [
        "",
        (
            "### Root Cause of Rule Differences Between Upstream `molscribe/evaluate.py` "
            "and `molscribe_parity.py`"
        ),
        "",
        "1. **Numbered R-groups (`[R1]`, `[R2]`, ...):** upstream `molscribe/evaluate.py` rewrites",
        "   `[Rn]` -> `[n*]` (preserving distinct isotope numbers across R-groups) and rewrites",
        "   other non-RDKit bracket tokens (`[R]`, `[Ar]`, `[Ph]`) -> unlabelled `*`, whereas",
        "   `molscribe_parity.py` expands monovalent abbreviations (`[Ph]`, `[OMe]`, `[Boc]`, ...)",
        "   and collapses all generic R-groups (`[R]`, `[R1]`, `[1*]`) to `*`.",
        "2. **Salt stripping / charge normalization:** `molscribe_parity.py` applies RDKit",
        "   `ChargeParent` (neutral largest fragment), matching Ouroboros standardization, whereas",
        "   upstream `molscribe/evaluate.py` calls `Chem.CanonSmiles` directly without stripping",
        "   counterions.",
        "3. **Double-bond `E/Z` stripping near ring closures:** upstream `molscribe/evaluate.py`",
        "   deletes `/` and `\\` characters in string form before `Chem.CanonSmiles`, whereas",
        "   `molscribe_parity.py` clears `BondStereo` and `BondDir` on the parsed RDKit graph.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python scripts/fetch_real_subset.py --sets USPTO UOB ACS --n 100 --seed 0 \\",
        "    --revision 2fdcdc59067acb36d84ddc82c1ace24c91d5ad71 --out real_data/subset100",
        "python scripts/ingest_real.py --manifest real_data/subset100/manifest.csv \\",
        "    --out real/subset100",
        "python scripts/run_external_baseline.py --model molscribe \\",
        "    --manifest real_data/subset100/manifest.csv --shards real/subset100 \\",
        "    --out-dir benchmarks/external-molscribe",
        "```",
        "",
    ]
    return "\n".join(lines)


def _load_ouroboros_dev_comparison() -> list[dict]:
    rows = []
    ft_json = ROOT / "benchmarks" / "finetune-v2-oct30" / "AC-ensemble-beam5-ttapad-report.json"
    if ft_json.is_file():
        rep = json.loads(ft_json.read_text(encoding="utf-8"))
        by_s = {g["subset"]: g for g in rep["groups"]}
        rows.append(
            {
                "label": "Ouroboros `finetune-v2` (`AC-ensemble-beam5-ttapad`)",
                "protocol": "Strict Ouroboros",
                "all": by_s["ALL"]["exact"],
                "ci": by_s["ALL"]["exact_ci95"],
                "acs": by_s["ACS"]["exact"],
                "uob": by_s["UOB"]["exact"],
                "uspto": by_s["USPTO"]["exact"],
                "has_stereo": by_s["has_stereo"]["exact"],
                "no_stereo": by_s["no_stereo"]["exact"],
            }
        )
    v0_a = ROOT / "benchmarks" / "real-subset100-rgroups" / "A_report.json"
    if v0_a.is_file():
        rep_a = json.loads(v0_a.read_text(encoding="utf-8"))
        by_s = {g["subset"]: g for g in rep_a["groups"]}
        hs_val = (
            by_s["has_stereo"]["exact"]
            if "has_stereo" in by_s
            else by_s["ALL"].get("exact_on_stereo_subset")
        )
        ns_val = by_s["no_stereo"]["exact"] if "no_stereo" in by_s else None
        rows.append(
            {
                "label": "Ouroboros `v0.1.0-alpha` arm `A` (synthetic-only, greedy)",
                "protocol": "Strict Ouroboros",
                "all": by_s["ALL"]["exact"],
                "ci": by_s["ALL"]["exact_ci95"],
                "acs": by_s["ACS"]["exact"],
                "uob": by_s["UOB"]["exact"],
                "uspto": by_s["USPTO"]["exact"],
                "has_stereo": hs_val,
                "no_stereo": ns_val,
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=("molscribe",), default="molscribe")
    ap.add_argument("--ckpt", type=Path, default=None, help="local MolScribe .pth checkpoint")
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--hf-filename", default=DEFAULT_HF_FILENAME)
    ap.add_argument("--manifest", type=Path, default=Path("real_data/subset100/manifest.csv"))
    ap.add_argument("--shards", type=Path, default=Path("real/subset100"))
    ap.add_argument("--out-dir", type=Path, default=Path("benchmarks/external-molscribe"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument(
        "--reuse-preds",
        action="store_true",
        help="reuse existing <out-dir>/preds.csv to recompute reports and parity audit",
    )
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    items = collect_eval_items(args.manifest, args.shards)
    if not items:
        raise RuntimeError("No evaluation items found")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_csv = out_dir / "preds.csv"

    if args.reuse_preds and preds_csv.is_file():
        ckpt_path = args.ckpt or (ROOT / "checkpoints" / "molscribe" / args.hf_filename)
        with preds_csv.open(newline="", encoding="utf-8") as f:
            pred_rows = list(csv.DictReader(f))
        elapsed = 0.0
        prev_summary = out_dir / "summary.json"
        if prev_summary.is_file():
            elapsed = float(
                json.loads(prev_summary.read_text(encoding="utf-8")).get("elapsed_seconds") or 0.0
            )
    else:
        model, ckpt_path = load_molscribe_model(
            args.ckpt,
            hf_repo=args.hf_repo,
            hf_filename=args.hf_filename,
            device="cpu",
            num_workers=1,
        )

        import cv2
        import numpy as np

        rgb_images: list[np.ndarray] = []
        ds_fallback = (
            ShardDataset(args.shards, "test", image_size=384)
            if (args.shards and args.shards.is_dir())
            else None
        )
        try:
            for it in items:
                if it["image_path"] is not None and Path(it["image_path"]).is_file():
                    bgr = cv2.imread(str(it["image_path"]))
                    if bgr is None:
                        raise RuntimeError(f"cv2 failed to read image for id={it['id']}")
                    rgb_images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                elif ds_fallback is not None and it["shard_index"] is not None:
                    ink = ds_fallback[it["shard_index"]]["image"][0].numpy()
                    gray = np.clip(np.rint((1.0 - ink) * 255.0), 0, 255).astype(np.uint8)
                    rgb_images.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
                else:
                    raise FileNotFoundError(f"Missing image for id={it['id']}")
        finally:
            if ds_fallback is not None:
                ds_fallback.close()

        t0 = time.perf_counter()
        preds_raw = model.predict_images(
            rgb_images,
            return_atoms_bonds=False,
            return_confidence=False,
            batch_size=args.batch_size,
        )
        elapsed = time.perf_counter() - t0

        pred_rows = []
        with preds_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f, fieldnames=["id", "gold", "pred", "subset"], lineterminator="\n"
            )
            w.writeheader()
            for it, pr in zip(items, preds_raw, strict=True):
                row = {
                    "id": it["id"],
                    "gold": it["gold"],
                    "pred": pr.get("smiles") or "",
                    "subset": it["subset"],
                }
                pred_rows.append(row)
                w.writerow(row)

    report_json = out_dir / "report.json"
    report_md = out_dir / "report.md"
    harness.main(
        [
            str(preds_csv),
            "--protocol",
            "both",
            "--json",
            str(report_json),
            "--md",
            str(report_md),
            "--title",
            "MolScribe (swin_base_char_aux_1m) on subset100 dev-test",
            "--quiet",
        ]
    )
    harness_rep = json.loads(report_json.read_text(encoding="utf-8"))

    parity_ms = audit_upstream_molscribe_parity(pred_rows, label="molscribe_subset100")

    frozen_csv = ROOT / "benchmarks" / "frozen-test-v2" / "AC-ensemble-beam5-ttapad-preds.csv"
    parity_frozen = None
    if frozen_csv.is_file():
        with frozen_csv.open(newline="", encoding="utf-8") as f:
            frozen_rows = list(csv.DictReader(f))
        parity_frozen = audit_upstream_molscribe_parity(
            frozen_rows, label="ouroboros_frozen_test_v2"
        )

    parity_out = {
        "upstream_package": "MolScribe==1.1.1 (thomas0809/MolScribe, molscribe/evaluate.py)",
        "molscribe_subset100": parity_ms,
        "ouroboros_frozen_test_v2": parity_frozen,
    }
    (out_dir / "parity_audit.json").write_text(
        json.dumps(parity_out, indent=2) + "\n", encoding="utf-8"
    )

    summary = {
        "external_model": "MolScribe",
        "package_version": "1.1.1",
        "license": "MIT",
        "upstream_repo": "https://github.com/thomas0809/MolScribe",
        "hf_repo": args.hf_repo,
        "checkpoint_filename": ckpt_path.name,
        "checkpoint_sha256": file_sha256(ckpt_path),
        "training_domain_note": (
            "Trained on 1M+ USPTO patent chemical figures plus synthetic Indigo depictions "
            "(in-domain patent training advantage on USPTO)."
        ),
        "dataset": "Keylab/OCSR-Benchmarks subset100 dev-test (seed=0, 298 standardized items)",
        "used_raw_benchmark_pngs": all(it["image_path"] is not None for it in items),
        "n_images": len(items),
        "threads": args.threads,
        "elapsed_seconds": round(elapsed, 2),
        "ms_per_image": round(elapsed * 1000.0 / max(len(items), 1), 2),
        "strict_ouroboros_groups": harness_rep["groups"],
        "molscribe_protocol_groups": harness_rep["molscribe_groups"],
        "upstream_evaluator_parity": {
            "subset100_exact_agreement_rate": parity_ms["per_sample_exact_agreement_rate"],
            "subset100_n_discrepancies": parity_ms["n_discrepancies"],
            "frozen_test_v2_exact_agreement_rate": (
                parity_frozen["per_sample_exact_agreement_rate"] if parity_frozen else None
            ),
            "frozen_test_v2_n_discrepancies": (
                parity_frozen["n_discrepancies"] if parity_frozen else None
            ),
        },
        "ouroboros_same_298_comparison": _load_ouroboros_dev_comparison(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(
        _render_summary_md(summary, harness_rep, parity_ms, parity_frozen),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "n_images": summary["n_images"],
                "elapsed_seconds": summary["elapsed_seconds"],
                "strict_ouroboros_all_exact": next(
                    g["exact"] for g in harness_rep["groups"] if g["subset"] == "ALL"
                ),
                "molscribe_protocol_all_exact": next(
                    g["exact"] for g in harness_rep["molscribe_groups"] if g["subset"] == "ALL"
                ),
                "parity_exact_agreement_rate": parity_ms["per_sample_exact_agreement_rate"],
                "parity_n_discrepancies": parity_ms["n_discrepancies"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
