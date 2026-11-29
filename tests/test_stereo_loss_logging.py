"""Stereo head supervision: loss parts, per-step logging, held-out probe, fine-tune config."""

from __future__ import annotations

import json

import torch

from ouroboros.data import build
from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.model import build_model


def _tiny_cfg(root, vocab_path, **train):
    cfg = {
        "seed": 7,
        "data": {
            "synthetic_root": str(root / "shards"),
            "synthetic_max_samples": 32,
            "real_roots": [],
            "real_fraction": 0.0,
            "image_size": 64,
            "vocab": str(vocab_path),
            "num_workers": 0,
        },
        "model": {
            "encoder": {
                "type": "baseline",
                "widths": [8, 16, 16, 32],
                "blocks": [1, 1, 1, 1],
                "mixer_layers": 1,
                "mixer_heads": 2,
                "mixer_ff": 64,
            },
            "decoder": {"d_model": 32, "n_layers": 1, "n_heads": 2, "d_ff": 64, "max_len": 96},
            "stereo_head": {"enabled": True, "hidden": 16, "loss_weight": 0.5},
        },
        "train": {
            "device": "cpu",
            "batch_size": 8,
            "steps": 4,
            "lr": 3e-3,
            "warmup": 1,
            "amp": "none",
            "grad_clip": 1.0,
            "rotation_aug": False,
            "log_every": 2,
            "ckpt_every": 4,
        },
    }
    cfg["train"].update(train)
    return cfg


def _vocab(root, tmp_path):
    rows = build.read_manifest(root / "manifests" / "train.tsv")
    path = tmp_path / "vocab.json"
    SmilesTokenizer.build(r["smiles"] for r in rows).save(path)
    return path


def test_loss_parts_and_head_grads_need_stereo_targets(tiny_dataset, tmp_path):
    """Without stereo_targets (the old Trainer call) the head gets no gradient at all."""
    from ouroboros.data.loader import ShardDataset, collate

    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    cfg = _tiny_cfg(root, vocab_path)
    tok = SmilesTokenizer.load(vocab_path)
    torch.manual_seed(0)
    model = build_model(cfg, tok)
    ds = ShardDataset(root / "shards", "train", tokenizer=tok, image_size=64, stereo_targets=True)
    batch = collate([ds[i] for i in range(8)], pad_id=tok.pad_id)

    model.zero_grad(set_to_none=True)
    model.loss(batch["image"], batch["ids"]).backward()
    assert all(p.grad is None for p in model.stereo_head.parameters())

    model.zero_grad(set_to_none=True)
    total, token, stereo = model.loss(
        batch["image"],
        batch["ids"],
        stereo_targets=batch["stereo_targets"],
        stereo_mask=batch["stereo_valid"],
        return_parts=True,
    )
    assert float(stereo) > 0.0
    assert torch.allclose(total, token + model.stereo_loss_weight * stereo)
    total.backward()
    grads = [p.grad for p in model.stereo_head.parameters()]
    assert all(g is not None and float(g.abs().max()) > 0.0 for g in grads)

    # rows masked out by stereo_valid contribute nothing
    _, _, none_stereo = model.loss(
        batch["image"],
        batch["ids"],
        stereo_targets=batch["stereo_targets"],
        stereo_mask=torch.zeros(8, dtype=torch.bool),
        return_parts=True,
    )
    assert float(none_stereo) == 0.0


def test_trainer_logs_token_and_stereo_loss_and_probe(tiny_dataset, tmp_path, monkeypatch):
    from ouroboros.train.trainer import Trainer

    monkeypatch.setenv("OUROBOROS_NUM_WORKERS", "0")
    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    cfg = _tiny_cfg(root, vocab_path, stereo_probe_samples=16, stereo_probe_batch_size=8)
    trainer = Trainer(cfg, tmp_path / "run")
    rng_before = torch.get_rng_state()
    probe = trainer.stereo_probe_metrics()
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert probe["stereo_probe_rows"] == 16
    assert probe["stereo_probe_loss"] > 0.0
    trainer.fit()
    recs = [json.loads(x) for x in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    steps = [r for r in recs if "loss" in r and "event" not in r]
    assert [r["step"] for r in steps] == [2, 4]
    for r in steps:
        assert r["token_loss"] > 0.0
        assert r["stereo_loss"] is not None and r["stereo_loss"] > 0.0
        assert r["stereo_steps"] == 2
        assert r["stereo_probe_rows"] == 16
    assert trainer.last_loss_parts["stereo_rows"] == 8


def test_trainer_without_stereo_head_logs_token_loss_only(tiny_dataset, tmp_path, monkeypatch):
    from ouroboros.train.trainer import Trainer

    monkeypatch.setenv("OUROBOROS_NUM_WORKERS", "0")
    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    cfg = _tiny_cfg(root, vocab_path, steps=2, log_every=1)
    del cfg["model"]["stereo_head"]
    trainer = Trainer(cfg, tmp_path / "plain")
    trainer.fit()
    recs = [json.loads(x) for x in (tmp_path / "plain" / "log.jsonl").read_text().splitlines()]
    last = [r for r in recs if "loss" in r][-1]
    assert abs(last["token_loss"] - last["loss"]) < 1e-6
    assert "stereo_loss" not in last


def test_prepare_real_finetune_keeps_new_stereo_head(tiny_dataset, tmp_path, monkeypatch):
    import yaml

    from ouroboros.train.trainer import Trainer
    from scripts import prepare_real_finetune

    monkeypatch.setenv("OUROBOROS_NUM_WORKERS", "0")
    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    base = _tiny_cfg(root, vocab_path, steps=1, log_every=1, ckpt_every=1)
    del base["model"]["stereo_head"]
    Trainer(base, tmp_path / "pre").fit()
    ckpt = tmp_path / "pre" / "ckpt" / "last.pt"

    ft_cfg = {
        "base": "base.yaml",
        "data": {"synthetic_root": "x", "real_roots": [], "real_fraction": 0.5},
        "model": {"stereo_head": {"enabled": True, "hidden": 16, "loss_weight": 0.5}},
        "train": {"stereo_token_weight": 2.5},
        "validation": {"enabled": True, "root": "x", "samples": 8},
    }
    cfg_path = tmp_path / "configs" / "ft.yaml"
    cfg_path.parent.mkdir()
    (tmp_path / "configs" / "base.yaml").write_text(
        (prepare_real_finetune.Path(__file__).parents[1] / "configs" / "base.yaml").read_text()
    )
    cfg_path.write_text(yaml.safe_dump(ft_cfg))
    out = tmp_path / "ft"
    prepare_real_finetune.main(
        [
            "--ckpt", str(ckpt),
            "--config", str(cfg_path),
            "--synthetic-root", str(root / "shards"),
            "--real-root", str(root / "shards"),
            "--out-dir", str(out),
        ]
    )  # fmt: skip
    written = yaml.safe_load((out / "finetune.yaml").read_text())
    assert written["model"]["encoder"] == base["model"]["encoder"]
    assert written["model"]["stereo_head"]["enabled"] is True
    assert written["model"]["stereo_head"]["hidden"] == 16
