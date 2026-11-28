"""Unit tests for external MolScribe baseline wrapper and parity classifier (#139)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.run_external_baseline import (
    _classify_discrepancy,
    _ensure_onmt_py311_shim,
    collect_eval_items,
)

ROOT = Path(__file__).resolve().parents[1]


def test_onmt_shim_and_discrepancy_classifier(tmp_path):
    _ensure_onmt_py311_shim()
    assert (
        _classify_discrepancy("C.Cl", "C", g_ok=True, p_ok=True)
        == "salt_or_counterion_stripped_by_charge_parent_in_molscribe_parity"
    )
    assert (
        _classify_discrepancy("[R1]c1ccccc1", "*c1ccccc1", g_ok=True, p_ok=True)
        == "numbered_rgroup_kept_as_isotope_dummy_in_upstream_vs_collapsed_star_in_parity"
    )
    assert (
        _classify_discrepancy("c1ccc([OMe])cc1", "COc1ccccc1", g_ok=True, p_ok=True)
        == "abbreviation_token_expanded_in_parity_vs_collapsed_to_star_in_upstream_eval"
    )

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "image,smiles,source,split,id\n"
        "images/UOB/1.png,CCO,UOB,test,uob_1\n"
        "images/USPTO/bad.png,not_a_smiles(,USPTO,test,bad_1\n",
        encoding="utf-8",
    )
    items = collect_eval_items(manifest, None)
    assert len(items) == 1
    assert items[0]["id"] == "uob_1" and items[0]["gold"] == "CCO"


def test_committed_external_molscribe_receipt_if_present():
    summary_file = ROOT / "benchmarks" / "external-molscribe" / "summary.json"
    preds_file = ROOT / "benchmarks" / "external-molscribe" / "preds.csv"
    parity_file = ROOT / "benchmarks" / "external-molscribe" / "parity_audit.json"
    if not summary_file.is_file():
        pytest.skip("external-molscribe receipt not generated yet")
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert summary["external_model"] == "MolScribe"
    assert summary["n_images"] == 298
    assert preds_file.is_file()
    assert parity_file.is_file()
    ms_all = next(g for g in summary["molscribe_protocol_groups"] if g["subset"] == "ALL")
    assert ms_all["n"] == 298 and 0.50 <= ms_all["exact"] <= 1.0
    parity = json.loads(parity_file.read_text(encoding="utf-8"))
    assert parity["molscribe_subset100"]["n_samples"] == 298
    assert 0.90 <= parity["molscribe_subset100"]["per_sample_exact_agreement_rate"] <= 1.0
