"""Unit tests for stereo mirror-pair consistency scoring (#137) — runs in CI without weights."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.eval_mirror_pairs import (
    _rotate_grid,
    build_chiral_pair_items,
    evaluate_mirror_pairs,
)

ROOT = Path(__file__).resolve().parents[1]

CHIRAL_FIXTURE = [
    ("ala", "C[C@H](N)C(=O)O"),
    ("ibu", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"),
    ("nic", "CN1CCC[C@H]1c1cccnc1"),
    ("but", "CC[C@H](C)Br"),
]


def _tensor_key(img_2d: torch.Tensor) -> bytes:
    return (img_2d.detach().cpu().float() * 255.0).round().to(torch.uint8).numpy().tobytes()


def test_constant_label_model_has_unit_collapse_rate_and_zero_mirror_consistency():
    items = build_chiral_pair_items(CHIRAL_FIXTURE, image_size=128)
    lookup: dict[bytes, str] = {}
    for angle in (0, 90):
        norms = _rotate_grid(torch.stack([it.img_normal for it in items]), angle)
        mirrs = _rotate_grid(torch.stack([it.img_mirror for it in items]), angle)
        for it, x_n, x_m in zip(items, norms, mirrs, strict=True):
            # Always emit the normal stereoisomer regardless of whether wedges were mirrored!
            lookup[_tensor_key(x_n)] = it.gold_normal
            lookup[_tensor_key(x_m)] = it.gold_normal

    def constant_stereo_predict(batch: torch.Tensor) -> list[str]:
        return [lookup[_tensor_key(x)] for x in batch]

    res = evaluate_mirror_pairs(items, constant_stereo_predict, angles=(0, 90), n_boot=100)
    for ang in ("0", "90"):
        r = res["by_angle"][ang]
        assert r["counts"]["pairs_both_connectivity_correct"] == len(CHIRAL_FIXTURE)
        assert r["rates"]["collapse_rate"] == pytest.approx(1.0)
        assert r["rates"]["mirror_consistency"] == pytest.approx(0.0)
        assert r["rates"]["exact_rate"] == pytest.approx(0.5)
        assert r["counts"]["pairs_collapsed_same_label"] == len(CHIRAL_FIXTURE)
        assert r["counts"]["pairs_collapsed_with_stereo"] == len(CHIRAL_FIXTURE)
        assert r["counts"]["pairs_mirror_consistent"] == 0


def test_true_and_inverted_mirror_models_have_unit_mirror_consistency():
    items = build_chiral_pair_items(CHIRAL_FIXTURE, image_size=128)
    exact_lookup: dict[bytes, str] = {}
    inv_lookup: dict[bytes, str] = {}
    for angle in (0, 90):
        norms = _rotate_grid(torch.stack([it.img_normal for it in items]), angle)
        mirrs = _rotate_grid(torch.stack([it.img_mirror for it in items]), angle)
        for it, x_n, x_m in zip(items, norms, mirrs, strict=True):
            exact_lookup[_tensor_key(x_n)] = it.gold_normal
            exact_lookup[_tensor_key(x_m)] = it.gold_mirror
            inv_lookup[_tensor_key(x_n)] = it.gold_mirror
            inv_lookup[_tensor_key(x_m)] = it.gold_normal

    res_exact = evaluate_mirror_pairs(
        items, lambda b: [exact_lookup[_tensor_key(x)] for x in b], angles=(0, 90), n_boot=100
    )
    for ang in ("0", "90"):
        r = res_exact["by_angle"][ang]
        assert r["rates"]["mirror_consistency"] == pytest.approx(1.0)
        assert r["rates"]["both_exact_rate"] == pytest.approx(1.0)
        assert r["rates"]["collapse_rate"] == pytest.approx(0.0)
        assert r["rates"]["exact_rate"] == pytest.approx(1.0)
        assert r["counts"]["pairs_mirror_consistent"] == len(CHIRAL_FIXTURE)
        assert r["counts"]["pairs_both_exact"] == len(CHIRAL_FIXTURE)

    # Systematic enantiomer swap still tracks mirror direction (consistency 1.0, both_exact 0.0).
    res_inv = evaluate_mirror_pairs(
        items, lambda b: [inv_lookup[_tensor_key(x)] for x in b], angles=(0, 90), n_boot=100
    )
    for ang in ("0", "90"):
        r = res_inv["by_angle"][ang]
        assert r["rates"]["mirror_consistency"] == pytest.approx(1.0)
        assert r["rates"]["both_exact_rate"] == pytest.approx(0.0)
        assert r["rates"]["collapse_rate"] == pytest.approx(0.0)
        assert r["counts"]["pairs_inverted_enantiomers"] == len(CHIRAL_FIXTURE)

    # All 4 fixture molecules have 1 tetrahedral stereocenter (2 stereoisomers): chance is 0.5 / 0.5
    chance = res_exact["chance_baseline_all_pairs"]
    assert chance["drawing_exact_given_connectivity"] == pytest.approx(0.5)
    assert chance["mirror_consistency"] == pytest.approx(0.5)
    assert chance["collapse_rate"] == pytest.approx(0.5)
    assert chance["both_exact_rate"] == pytest.approx(0.25)


def test_committed_stereo_mirror_receipt_if_present():
    receipt = ROOT / "benchmarks" / "stereo-mirror" / "summary.json"
    if not receipt.is_file():
        pytest.skip("stereo-mirror receipt not generated yet")
    data = json.loads(receipt.read_text(encoding="utf-8"))
    assert data["n_pairs"] == 200
    assert {"A", "B", "C_pure"} <= set(data["arms"])
    for arm in ("A", "B", "C_pure"):
        for ang in ("0", "90"):
            entry = data["arms"][arm]["by_angle"][ang]
            c = entry["counts"]
            assert entry["n_drawings"] == 400
            k = c["pairs_both_connectivity_correct"]
            assert (
                c["pairs_mirror_consistent"]
                + c["pairs_collapsed_same_label"]
                + c["pairs_other_stereo_mismatch"]
                == k
            )
