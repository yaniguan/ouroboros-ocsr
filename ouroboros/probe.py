"""Small untrained OCSR networks for tests, profiling and quick rotation checks."""

from __future__ import annotations

from typing import Any

import torch

from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.demo.rotation import EXAMPLES, _impose_c4_regular_kernels_
from ouroboros.model import OCSRModel, build_model


def build_small_probe_model(arch: str, order: int = 8, size: int = 128) -> tuple[OCSRModel, dict]:
    """Build a small untrained network to test 2D rotation behavior."""
    import ouroboros.encoder.baseline  # noqa: F401

    base_cnn = {
        "widths": [16, 32, 64, 64],
        "blocks": [1, 1, 1, 1],
        "mixer_layers": 1,
        "mixer_heads": 4,
        "mixer_ff": 128,
        "dropout": 0.0,
    }
    if arch in ("steerable", "exported_steerable"):
        enc_cfg: dict[str, Any] = {
            "type": arch,
            "N": order,
            "fields": [4, 4, 8, 8],
            "blocks": [1, 1, 1, 1],
            "mixer_layers": 1,
            "mixer_heads": 4,
            "mixer_ff": 128,
            "dropout": 0.0,
        }
    elif arch in ("equiv_attention", "exported_equiv_attention"):
        enc_cfg = {
            "type": arch,
            "N": order,
            "fields": [4, 4, 8, 8],
            "blocks": [1, 1, 1, 1],
            "attn_layers": 1,
            "attn_heads": 4,
            "attn_ff": 128,
            "dropout": 0.0,
        }
    elif arch == "canonicalized":
        enc_cfg = {
            "type": "canonicalized",
            "N": order,
            "orient_fields": [4, 6, 8],
            "downsample": 2,
            "base": base_cnn,
        }
    elif arch == "baseline":
        enc_cfg = {"type": "baseline", **base_cnn}
    else:
        raise ValueError(f"Unknown encoder type: {arch!r}")

    cfg = {
        "data": {"image_size": size},
        "model": {
            "encoder": enc_cfg,
            "decoder": {
                "d_model": 64,
                "n_layers": 2,
                "n_heads": 4,
                "d_ff": 128,
                "max_len": 96,
                "dropout": 0.0,
            },
        },
    }
    tok = SmilesTokenizer.build(EXAMPLES.values())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = build_model(cfg, tok)
        if arch in ("exported_steerable", "exported_equiv_attention"):
            if order == 4:
                _impose_c4_regular_kernels_(model.encoder.trunk, torch.Generator().manual_seed(0))
            model.eval()
        else:
            model.train()
            with torch.no_grad():
                model.encoder(torch.rand(2, 1, size, size))
                model.encoder(torch.rand(2, 1, size, size))
            model.eval()
    return model, cfg


_build_small_probe_model = build_small_probe_model
