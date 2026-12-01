"""Unit tests for external MolScribe baseline wrapper and parity classifier (#139)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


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
