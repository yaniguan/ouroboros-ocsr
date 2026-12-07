"""Fast offline tests for lab/grpo_verifier.py (batched OCSR verifier & GRPO reward hook)."""

from __future__ import annotations

import io

import torch
from PIL import Image

from lab import grpo_verifier as gv
from ouroboros.probe import _build_small_probe_model


def _sample_png(shade: int = 240) -> bytes:
    img = Image.new("L", (96, 96), shade)
    for x in range(20, 76):
        img.putpixel((x, 48), 10)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_batched_verifier_preserves_order_and_flags_bad_rows():
    model, cfg = _build_small_probe_model("baseline", size=64)
    verify = gv.make_verifier(
        model=model,
        image_size=cfg["data"]["image_size"],
        threshold=0.99,
        max_batch_size=2,
    )
    inputs = [_sample_png(240), b"not-an-image", _sample_png(230)]
    out = verify(inputs)
    assert len(out) == 3
    assert [r["id"] for r in out] == ["img_0000", "img_0001", "img_0002"]
    assert out[1]["status"] == "invalid"
    assert out[1]["flagged"] is True
    assert any("input_error" in reason for reason in out[1]["reasons"])
    # High threshold flags untrusted reads rather than dropping them
    assert out[0]["flagged"] is True
    assert out[2]["flagged"] is True


def test_reward_batch_and_benchmark_helper():
    model, cfg = _build_small_probe_model("baseline", size=64)
    verifier = gv.OCSRVerifier(
        model=model,
        image_size=cfg["data"]["image_size"],
        threshold=0.0,
        max_batch_size=2,
    )
    # Inject a deterministic clean decode by monkeypatching verifier.verify_batch
    verifier.verify_batch = lambda imgs, **kw: [  # type: ignore[method-assign]
        {
            "id": "a",
            "smiles": "CCO",
            "pred_raw": "CCO",
            "confidence": 0.99,
            "status": "ok",
            "flagged": False,
            "usable": True,
            "reasons": [],
        },
        {
            "id": "b",
            "smiles": None,
            "pred_raw": "",
            "confidence": 0.2,
            "status": "rejected",
            "flagged": True,
            "usable": False,
            "reasons": ["low_token_probability"],
        },
    ]
    rewards = verifier.reward_batch([_sample_png(), _sample_png()], ["OCC", "CCO"])
    assert rewards[0]["matched"] is True and rewards[0]["reward"] == 1.0
    assert rewards[1]["abstained"] is True and rewards[1]["reward"] == 0.0

    # Benchmark helper runs on real model
    v2 = gv.OCSRVerifier(model=model, image_size=cfg["data"]["image_size"], max_batch_size=4)
    bench = gv.benchmark_batch_sizes(v2, batch_sizes=[1, 2], repeats=1)
    assert [b["batch_size"] for b in bench] == [1, 2]
    assert all(b["img_per_s"] > 0 for b in bench)


def test_make_profile_workload_matches_ylm_profile_gpu_contract(monkeypatch, tmp_path):
    import sys

    import ouroboros.grpo_verifier as ogv

    monkeypatch.setitem(sys.modules, "escnn", None)
    monkeypatch.setenv("OUROBOROS_PROFILE_CKPT", str(tmp_path / "nonexistent.pt"))
    monkeypatch.setenv("OUROBOROS_PROFILE_BATCH_SIZE", "3")
    wl = ogv.make_profile_workload(torch=torch, device=torch.device("cpu"), dtype=torch.float32)
    assert wl["items_per_step"] == 3
    assert wl["bytes_per_step"] > 0
    wl["step"]()


def test_committed_edge_and_grpo_benchmark_receipts():
    import json
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    distill = json.loads(
        (repo / "benchmarks/edge-distill/pmc_val_distill_comparison.json").read_text("utf-8")
    )
    assert distill["n"] == 963
    assert distill["acceptance_check"]["exact_gap_passed"] is True
    assert distill["acceptance_check"]["speedup_passed"] is True

    q_int8 = json.loads(
        (repo / "benchmarks/edge-quantize/quantize_student_cpu_int8.json").read_text("utf-8")
    )
    q_fp16 = json.loads(
        (repo / "benchmarks/edge-quantize/quantize_student_gpu_fp16.json").read_text("utf-8")
    )
    assert q_int8["n"] == 963 and q_fp16["n"] == 963
    assert q_fp16["exact_drop"] == 0.0

    edge_c = json.loads(
        (repo / "benchmarks/edge-distill/edge_student_C_summary.json").read_text("utf-8")
    )
    qc_fp16 = json.loads(
        (repo / "benchmarks/edge-quantize/quantize_student_C_gpu_fp16.json").read_text("utf-8")
    )
    assert qc_fp16["n"] == 963 and qc_fp16["exact_drop"] == 0.0
    uob = edge_c["uob_rotated_8_angles"]
    assert (
        uob["edge_student_C_pure_greedy"]["mean_8_angles_exact"]
        > uob["edge_student_A_rot4_tta"]["mean_8_angles_exact"] + 0.30
    )

    shared = json.loads(
        (repo / "benchmarks/grpo-verifier/grpo_verifier_shared24gb.json").read_text("utf-8")
    )
    assert [r["batch_size"] for r in shared] == [1, 4, 8, 16, 32, 64]
    assert all(r["img_per_s"] > 0 and r["verifier_cuda_mb"] < 1024 for r in shared)


def test_gold_reward_batch_scores_against_reference_not_self_agreement():
    rows = gv.gold_reward_batch(
        [
            "C[C@H](N)C(=O)O",  # exact, stereo kept
            "C[C@@H](N)C(=O)O",  # enantiomer: connectivity only
            "CCO",  # wrong molecule
            "not a smiles",  # gate failure
        ],
        ["C[C@H](N)C(=O)O"] * 4,
    )
    assert [r["reward"] for r in rows] == [1.0, 0.5, 0.0, 0.0]
    assert rows[3]["valid"] is False
    assert all(r.get("label_source", "reference") == "reference" for r in rows)
