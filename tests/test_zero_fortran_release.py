"""Tests for zero-Fortran pure-PyTorch inference packaging and weight provenance."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

from ouroboros.demo.rotation import RotationLab
from ouroboros.weights import (
    has_escnn,
    load_manifest,
    resolve_checkpoint_path,
    resolve_weight_entry,
)
from ouroboros.weights import (
    main as weights_main,
)

ROOT = Path(__file__).resolve().parents[1]


def test_requirements_inference_is_pure_wheels_without_escnn_or_fortran():
    lines = [
        ln.strip()
        for ln in (ROOT / "requirements-inference.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    joined = "\n".join(lines).lower()
    assert "torch==" in joined
    assert "rdkit==" in joined
    for forbidden in ("escnn", "py3nj", "lie-learn", "lie_learn", "gfortran", "git+"):
        assert forbidden not in joined


def test_weights_manifest_has_pure_torch_c_and_license_provenance():
    manifest = load_manifest()
    assert manifest["license"] == "MIT"
    assert "synthetic" in manifest["training_domain"].lower()
    assert "CC-BY-NC-4.0" in manifest["real_benchmark_note"]
    c_entry = manifest["weights"]["C"]
    assert c_entry["requires_escnn"] is True
    pure = c_entry["pure_torch"]
    assert pure["filename"] == "ouroboros-C-pure.pt"
    assert pure["requires_escnn"] is False
    assert len(pure["sha256"]) == 64 and int(pure["sha256"], 16) > 0
    assert pure["bytes"] > 100_000_000
    assert pure["source_checkpoint_sha256"] == c_entry["sha256"]


def test_resolve_weight_entry_and_checkpoint_path_when_escnn_missing(tmp_path, monkeypatch):
    manifest = load_manifest()
    monkeypatch.setitem(sys.modules, "escnn", None)
    assert has_escnn() is False

    # Auto mode selects ouroboros-C-pure.pt when escnn is missing
    auto_c = resolve_weight_entry(manifest, "C", mode="auto")
    assert auto_c["filename"] == "ouroboros-C-pure.pt"
    # Explicit --escnn mode still returns raw ouroboros-C.pt for training callers
    escnn_c = resolve_weight_entry(manifest, "C", mode="escnn")
    assert escnn_c["filename"] == "ouroboros-C.pt"

    pure_file = tmp_path / "ouroboros-C-pure.pt"
    pure_file.write_bytes(b"stub")
    assert resolve_checkpoint_path(tmp_path / "ouroboros-C.pt") == pure_file


def test_weights_info_cli_prints_domain_and_license(capsys):
    weights_main(["info"])
    info = json.loads(capsys.readouterr().out)
    assert info["version"] == "0.1.0-alpha"
    assert info["license"] == "MIT"
    assert info["arms"]["C"]["pure_torch_filename"] == "ouroboros-C-pure.pt"


def test_prepare_inference_succeeds_without_escnn(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location(
        "prepare_inference", ROOT / "scripts" / "prepare_inference.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name in ("escnn", "lie_learn") else True,
    )
    assert mod.main([]) == 0
    assert "Pure-PyTorch inference dependencies ready" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="escnn"):
        mod.main(["--require-escnn"])


def test_rotation_lab_random_runs_with_exact_c4_equivariance_without_escnn(monkeypatch):
    monkeypatch.setitem(sys.modules, "escnn", None)
    lab = RotationLab.random(order=4)
    assert not any(type(m).__module__.startswith("escnn") for m in lab.model.modules())
    r90 = lab.evaluate("CCO", angle=90)
    assert r90["on_group"] is True and r90["on_grid"] is True
    assert r90["feature_error"] < 1e-5
    assert r90["logit_error"] < 1e-5
    with pytest.raises(ImportError, match="order=4"):
        RotationLab.random(order=8)


def test_exported_pure_c_checkpoint_if_present_locally(monkeypatch):
    pure_ckpt = ROOT / "checkpoints" / "ouroboros-C-pure.pt"
    if not pure_ckpt.is_file():
        pytest.skip("local ouroboros-C-pure.pt not downloaded")
    monkeypatch.setitem(sys.modules, "escnn", None)
    state = torch.load(pure_ckpt, map_location="cpu", weights_only=True)
    assert state["pure_torch"] is True
    # Requesting ouroboros-C.pt without escnn transparently loads ouroboros-C-pure.pt
    lab = RotationLab.from_checkpoint(ROOT / "checkpoints" / "ouroboros-C.pt")
    r90 = lab.evaluate("CC(=O)Oc1ccccc1C(=O)O", angle=90)
    assert r90["rotated_prediction"]["smiles"] == "CC(=O)Oc1ccccc1C(=O)O"
    assert r90["feature_error"] < 1e-5


def test_ui_engine_finds_pure_c_checkpoint_when_only_pure_is_downloaded(tmp_path, monkeypatch):
    from ouroboros.ui import backend

    monkeypatch.setattr(backend, "CKPT_DIR", tmp_path)
    (tmp_path / "ouroboros-A.pt").write_bytes(b"stub")
    pure_file = tmp_path / "ouroboros-C-pure.pt"
    pure_file.write_bytes(b"stub")
    found = backend.WorkbenchEngine(device="cpu").available_checkpoints()
    assert found == {"A": str(tmp_path / "ouroboros-A.pt"), "C": str(pure_file)}


def _build_tiny_c4_pure_checkpoint(path: Path) -> None:
    from ouroboros.decode.tokenizer import SmilesTokenizer
    from ouroboros.demo.rotation import EXAMPLES, _impose_c4_regular_kernels_, tiny_config
    from ouroboros.hf import inference_state
    from ouroboros.model import build_model

    cfg = tiny_config(order=4, pure_torch=True)
    tok = SmilesTokenizer.build(EXAMPLES.values())
    torch.manual_seed(0)
    model = build_model(cfg, tok).eval()
    _impose_c4_regular_kernels_(model.encoder.trunk, torch.Generator().manual_seed(0))
    torch.save(
        {
            "format": "ouroboros-inference-v1",
            "arm": "C",
            "pure_torch": True,
            "model": inference_state(model.state_dict()),
            "config": cfg,
            "vocab": tok.itos,
            "step": 7,
        },
        path,
    )


def test_weights_export_pure_torch_writes_pure_filename_and_receipt(tmp_path, monkeypatch):
    from ouroboros.decode.tokenizer import SmilesTokenizer
    from ouroboros.demo.rotation import EXAMPLES, _impose_c4_regular_kernels_, tiny_config
    from ouroboros.model import build_model

    monkeypatch.setitem(sys.modules, "escnn", None)
    cfg = tiny_config(order=4, pure_torch=True)
    tok = SmilesTokenizer.build(EXAMPLES.values())
    model = build_model(cfg, tok).eval()
    _impose_c4_regular_kernels_(model.encoder.trunk, torch.Generator().manual_seed(1))
    train_ckpt = tmp_path / "train.pt"
    torch.save(
        {"model": model.state_dict(), "config": cfg, "vocab": tok.itos, "step": 15},
        train_ckpt,
    )
    out_dir = tmp_path / "dist"
    weights_main(
        [
            "export",
            "--checkpoint",
            str(train_ckpt),
            "--arm",
            "C",
            "--out",
            str(out_dir),
            "--pure-torch",
        ]
    )
    pure_out = out_dir / "ouroboros-C-pure.pt"
    pure_receipt = out_dir / "C-pure-receipt.json"
    assert pure_out.is_file()
    assert pure_receipt.is_file()
    assert not (out_dir / "ouroboros-C.pt").exists()
    receipt = json.loads(pure_receipt.read_text(encoding="utf-8"))
    assert receipt["filename"] == "ouroboros-C-pure.pt"
    saved = torch.load(pure_out, map_location="cpu", weights_only=True)
    assert saved["pure_torch"] is True


def test_workbench_loads_c_pure_and_reports_equivariance_panel_metrics(tmp_path, monkeypatch):
    import math

    from ouroboros.ui import backend

    monkeypatch.setitem(sys.modules, "escnn", None)
    monkeypatch.setattr(backend, "CKPT_DIR", tmp_path)
    _build_tiny_c4_pure_checkpoint(tmp_path / "ouroboros-C-pure.pt")

    eng = backend.WorkbenchEngine(device="cpu")
    assert eng.available_checkpoints() == {"C": str(tmp_path / "ouroboros-C-pure.pt")}
    st = eng.status()
    assert st["checkpoints_found"] == ["C"]
    assert any(m["id"] == "C" for m in st["ocsr_models"])

    res = eng.run_2d_equivariance(
        {
            "mode": "checkpoint",
            "checkpoint_id": "C",
            "smiles": "CC(=O)Oc1ccccc1C(=O)O",
            "angle_deg": 90.0,
        }
    )
    assert res["has_checkpoint"] is True
    assert res["encoder_type"] == "exported_steerable"
    assert res["group_order"] == 4
    assert res["focus_feature_error"] is not None
    assert math.isfinite(res["focus_feature_error"]) and res["focus_feature_error"] < 1e-4
    assert res["feature_maps"] is not None
    assert res["symmetry_verdict"]["exact_c4_grid_equivariant"] is True
    assert res["symmetry_verdict"]["max_grid90_feature_err"] is not None
    assert res["symmetry_verdict"]["max_grid90_feature_err"] < 1e-4
    by_angle = {row["angle_deg"]: row for row in res["sweep"]}
    assert by_angle[90.0]["on_group"] is True and by_angle[90.0]["on_grid90"] is True
    assert by_angle[90.0]["feature_rel_error"] is not None
    assert math.isfinite(by_angle[90.0]["feature_rel_error"])
    assert by_angle[90.0]["feature_rel_error"] < 1e-4


def test_fp32_rot90_greedy_identity_on_exported_steerable_fixture(tmp_path, monkeypatch):
    import numpy as np
    from rdkit import Chem

    from ouroboros.data.render import RenderStyle, render

    monkeypatch.setitem(sys.modules, "escnn", None)
    ckpt = tmp_path / "ouroboros-C-pure.pt"
    _build_tiny_c4_pure_checkpoint(ckpt)
    lab = RotationLab.from_checkpoint(ckpt, device="cpu")
    model = lab.model.float().eval()

    for smi in ("CCO", "N[C@@H](C)C(=O)O", "CC(=O)Oc1ccccc1C(=O)O"):
        img = render(Chem.MolFromSmiles(smi), RenderStyle(), size=lab.size, seed=0).image
        ink = 1.0 - torch.from_numpy(np.asarray(img, dtype=np.float32)) / 255.0
        x0 = ink[None, None]
        views = torch.cat([torch.rot90(x0, k, dims=(-2, -1)) for k in range(4)], dim=0)
        with torch.no_grad():
            preds = model.generate(views, max_len=32)
        assert len(set(preds)) == 1, f"Fixture greedy predictions differed across rot90: {preds}"


def test_fp32_rot90_greedy_identity_on_released_c_pure_checkpoint(monkeypatch):
    import numpy as np
    from rdkit import Chem

    from ouroboros.data.render import RenderStyle, render

    pure_ckpt = ROOT / "checkpoints" / "ouroboros-C-pure.pt"
    if not pure_ckpt.is_file():
        pytest.skip("local ouroboros-C-pure.pt not downloaded")
    monkeypatch.setitem(sys.modules, "escnn", None)
    lab = RotationLab.from_checkpoint(pure_ckpt, device="cpu")
    model = lab.model.float().eval()

    for smi in (
        "CC(=O)Oc1ccccc1C(=O)O",
        "N[C@@H](C)C(=O)O",
        "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1",
    ):
        img = render(Chem.MolFromSmiles(smi), RenderStyle(), size=lab.size, seed=0).image
        ink = 1.0 - torch.from_numpy(np.asarray(img, dtype=np.float32)) / 255.0
        x0 = ink[None, None]
        views = torch.cat([torch.rot90(x0, k, dims=(-2, -1)) for k in range(4)], dim=0)
        with torch.no_grad():
            preds = model.generate(views)
        assert len(set(preds)) == 1, f"C-pure fp32 predictions differed across rot90: {preds}"
