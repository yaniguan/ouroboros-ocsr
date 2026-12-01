"""Regression tests for Issue #121: fp16/int8 dtypes and RotationLab pure-PyTorch exports."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.demo.rotation import EXAMPLES, tiny_config
from ouroboros.model import build_model
from scripts.export_hf_release import symmetry_group


def _tiny_ckpt(tmp_path: Path) -> Path:
    pytest.importorskip("escnn")
    cfg = tiny_config(4)
    tok = SmilesTokenizer.build(EXAMPLES.values())
    torch.manual_seed(0)
    model = build_model(cfg, tok).eval()
    ckpt = tmp_path / "tiny.pt"
    torch.save(
        {"model": model.state_dict(), "config": cfg, "vocab": tok.itos, "step": 10},
        ckpt,
    )
    return ckpt


def test_export_hf_release_canonicalized_symmetry_label() -> None:
    enc = SimpleNamespace(c=SimpleNamespace(N=8))
    label = symmetry_group({"type": "canonicalized", "N": 8}, enc)
    assert "canonicalization" in label


