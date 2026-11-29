"""Stereo head feedback, mirror-pair shard rendering, hand-drawn augmentation, and AMP modes."""

from __future__ import annotations

import copy
import json

import pytest
import torch
from test_stereo_loss_logging import _tiny_cfg, _vocab

from ouroboros.data import build
from ouroboros.data.loader import ShardDataset, StereoOversampled, collate, has_stereo_label
from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.geometry.propagation import mirror_smiles
from ouroboros.model import build_model, initialize_finetune
from ouroboros.train.trainer import (
    Trainer,
    _resolve_amp,
    _validate_finetune_model_config,
    build_optimizer,
)


def _feedback_cfg(root, vocab_path, **train):
    cfg = _tiny_cfg(root, vocab_path, **train)
    cfg["model"]["stereo_head"]["feedback"] = True
    return cfg


def _batch(root, tok, n=8):
    ds = ShardDataset(root / "shards", "train", tokenizer=tok, image_size=64, stereo_targets=True)
    return collate([ds[i] for i in range(n)], pad_id=tok.pad_id)


def test_feedback_starts_as_identity_and_changes_memory_once_trained(tiny_dataset, tmp_path):
    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    tok = SmilesTokenizer.load(vocab_path)
    torch.manual_seed(0)
    model = build_model(_feedback_cfg(root, vocab_path), tok).eval()
    images = _batch(root, tok)["image"]
    with torch.no_grad():
        plain = model.encoder(images).tokens
        assert torch.equal(model.encode(images).tokens, plain)
        torch.nn.init.normal_(model.stereo_head.feedback.weight, std=0.1)
        changed = model.encode(images).tokens
    assert changed.shape == plain.shape
    assert not torch.allclose(changed, plain)


def test_smiles_loss_reaches_the_head_only_through_feedback(tiny_dataset, tmp_path):
    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    tok = SmilesTokenizer.load(vocab_path)
    batch = _batch(root, tok)

    torch.manual_seed(0)
    model = build_model(_feedback_cfg(root, vocab_path), tok)
    torch.nn.init.normal_(model.stereo_head.feedback.weight, std=0.1)
    model.zero_grad(set_to_none=True)
    model.loss(batch["image"], batch["ids"]).backward()
    head_grads = {n: p.grad for n, p in model.stereo_head.named_parameters()}
    assert all(g is not None and float(g.abs().max()) > 0.0 for g in head_grads.values())

    cfg = _feedback_cfg(root, vocab_path)
    cfg["model"]["stereo_head"]["feedback_detach"] = True
    torch.manual_seed(0)
    detached = build_model(cfg, tok)
    torch.nn.init.normal_(detached.stereo_head.feedback.weight, std=0.1)
    detached.zero_grad(set_to_none=True)
    detached.loss(batch["image"], batch["ids"]).backward()
    assert detached.stereo_head.feedback.weight.grad is not None
    assert all(p.grad is None for p in detached.stereo_head.net.parameters())

    torch.manual_seed(0)
    plain = build_model(_tiny_cfg(root, vocab_path), tok)
    plain.zero_grad(set_to_none=True)
    plain.loss(batch["image"], batch["ids"]).backward()
    assert all(p.grad is None for p in plain.stereo_head.parameters())


def test_stereo_loss_is_unchanged_by_feedback_and_decoding_uses_it(tiny_dataset, tmp_path):
    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    tok = SmilesTokenizer.load(vocab_path)
    batch = _batch(root, tok)
    torch.manual_seed(0)
    model = build_model(_feedback_cfg(root, vocab_path), tok).eval()
    kwargs = {"stereo_targets": batch["stereo_targets"], "stereo_mask": batch["stereo_valid"]}
    with torch.no_grad():
        _, _, with_fb = model.loss(batch["image"], batch["ids"], return_parts=True, **kwargs)
        direct = model.stereo_head.loss(
            model.encoder(batch["image"]).spatial[batch["stereo_valid"]],
            batch["stereo_targets"][batch["stereo_valid"]],
        )
        assert torch.allclose(with_fb, direct, atol=1e-6)

        smiles = [tok.decode(ids.tolist()[1:-1]) for ids in batch["ids"][:3]]
        before = model.score_smiles(batch["image"][:3], smiles)
        torch.nn.init.normal_(model.stereo_head.feedback.weight, std=0.5)
        after = model.score_smiles(batch["image"][:3], smiles)
        assert not torch.allclose(before, after)
        assert len(model.generate(batch["image"][:2], max_len=8)) == 2
        assert len(model.generate_nbest(batch["image"][:2], beam_size=2, max_len=8)) == 2
        assert len(model.generate_with_logprob(batch["image"][:2], max_len=8)) == 2


def test_new_feedback_head_is_added_to_a_pretrained_checkpoint(tiny_dataset, tmp_path):
    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    tok = SmilesTokenizer.load(vocab_path)
    plain_cfg = _tiny_cfg(root, vocab_path)
    del plain_cfg["model"]["stereo_head"]
    torch.manual_seed(0)
    pretrained = build_model(plain_cfg, tok)
    ckpt = {"vocab": tok.itos, "model": pretrained.state_dict(), "config": plain_cfg}
    target = build_model(_feedback_cfg(root, vocab_path), tok)
    _validate_finetune_model_config(plain_cfg["model"], _feedback_cfg(root, vocab_path)["model"])
    initialize_finetune(target, ckpt)
    assert float(target.stereo_head.feedback.weight.abs().max()) == 0.0
    images = _batch(root, tok)["image"]
    with torch.no_grad():
        pretrained.eval(), target.eval()
        enc_a = pretrained.encode(images)
        enc_b = target.encode(images)
        toks = torch.zeros(8, 3, dtype=torch.long)
        a = pretrained.decoder(toks, enc_a.tokens, enc_a.padding_mask)
        b = target.decoder(toks, enc_b.tokens, enc_b.padding_mask)
    assert torch.allclose(a, b, atol=1e-6)

    on = _feedback_cfg(root, vocab_path)["model"]
    off = copy.deepcopy(on)
    off["stereo_head"]["feedback"] = False
    with pytest.raises(ValueError, match="feedback"):
        _validate_finetune_model_config(on, off)


def test_has_stereo_label_and_oversampling(tiny_dataset, tmp_path):
    assert has_stereo_label("C[C@H](N)O") and has_stereo_label("F/C=C/F")
    assert has_stereo_label("F/C=C\\F") and not has_stereo_label("CCO")
    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    tok = SmilesTokenizer.load(vocab_path)
    base = ShardDataset(root / "shards", "train", tokenizer=tok, image_size=64)
    n_stereo = sum(has_stereo_label(base.meta(i)["smiles"]) for i in range(len(base)))
    assert 0 < n_stereo < len(base)
    over = StereoOversampled(base, 3)
    assert len(over) == len(base) + 2 * n_stereo and over.n_stereo == n_stereo
    assert all(over.index[i] == i for i in range(len(base)))
    assert all(has_stereo_label(over.meta(i)["smiles"]) for i in range(len(base), len(over)))
    assert over[len(base)]["smiles"] == over.meta(len(base))["smiles"]
    assert over.identity()["stereo_oversample"] == 3


def test_stereo_head_gets_its_own_learning_rate(tiny_dataset, tmp_path):
    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    tok = SmilesTokenizer.load(vocab_path)
    model = build_model(_feedback_cfg(root, vocab_path), tok)
    plain = build_optimizer(model, {"lr": 1e-5}, device="cpu")
    assert len(plain.param_groups) == 2 and {g["lr"] for g in plain.param_groups} == {1e-5}
    fast = build_optimizer(model, {"lr": 1e-5, "stereo_head_lr_mult": 10.0}, device="cpu")
    head_ids = {id(p) for p in model.stereo_head.parameters()}
    in_fast = {
        id(p) for g in fast.param_groups if g["lr"] == pytest.approx(1e-4) for p in g["params"]
    }
    assert in_fast == head_ids
    assert sum(len(g["params"]) for g in fast.param_groups) == len(list(model.parameters()))


def test_trainer_runs_with_feedback_oversampling_and_amp_modes(tiny_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_NUM_WORKERS", "0")
    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    cfg = _feedback_cfg(
        root,
        vocab_path,
        stereo_head_lr_mult=10.0,
        stereo_probe_samples=16,
        stereo_probe_batch_size=8,
    )
    cfg["data"]["real_roots"] = [str(root / "shards")]
    cfg["data"]["real_fraction"] = 0.5
    cfg["data"]["real_stereo_oversample"] = 2
    trainer = Trainer(cfg, tmp_path / "run")
    assert isinstance(trainer.real.datasets[0], StereoOversampled)
    trainer.fit()
    recs = [json.loads(x) for x in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    steps = [r for r in recs if "loss" in r and "event" not in r]
    assert steps and all(r["token_loss"] > 0 for r in steps)
    assert float(trainer.model.stereo_head.feedback.weight.abs().max()) > 0.0

    assert _resolve_amp({"amp": "none"}, torch.device("cpu")) == (False, torch.float32, False)
    assert _resolve_amp({"amp": "auto"}, torch.device("cpu")) == (False, torch.float32, False)
    assert _resolve_amp({"amp": "fp16"}, torch.device("cpu")) == (False, torch.float16, False)


def test_mirror_pairs_and_handdrawn_shard_rendering(tmp_path):
    rows = [
        {"idx": "0", "key14": "QNAYBMKLOCPYGJ", "smiles": "C[C@H](N)C(=O)O", "stereo": "1"},
        {"idx": "1", "key14": "LFQSCWFLJHTTHZ", "smiles": "CCO", "stereo": "0"},
    ]
    out_dir = tmp_path / "mirror_shards"
    stats = build.render_shards(
        rows,
        "train",
        out_dir,
        shard_size=10,
        size=128,
        seed=0,
        workers=1,
        mirror_pairs=True,
        handdrawn_probability=1.0,
    )
    assert stats["samples_written"] == 3
    assert stats["mirrored_written"] == 1
    with ShardDataset(out_dir, "train", image_size=128, stereo_targets=True) as ds:
        assert len(ds) == 3
        metas = [ds.meta(i) for i in range(len(ds))]
        chiral_metas = [m for m in metas if m["key14"] == "QNAYBMKLOCPYGJ"]
        assert len(chiral_metas) == 2
        assert mirror_smiles(chiral_metas[0]["smiles"]) == chiral_metas[1]["smiles"]
        assert all(m["style"]["handdrawn"] is True for m in metas)
        # Chiral (R) vs (S) channels invert between normal and mirrored entries
        s0, s1 = ds[0]["stereo_targets"], ds[1]["stereo_targets"]
        assert (float(s0[0].max()) > 0.3) != (float(s1[0].max()) > 0.3)
        assert float(s0[0].sum()) == pytest.approx(float(s1[1].sum()), abs=1e-2)
        assert float(s0[1].sum()) == pytest.approx(float(s1[0].sum()), abs=1e-2)


def test_exported_equiv_attention_emits_spatial_for_stereo_head(tiny_dataset, tmp_path):
    root, _ = tiny_dataset
    vocab_path = _vocab(root, tmp_path)
    tok = SmilesTokenizer.load(vocab_path)
    cfg = _feedback_cfg(root, vocab_path)
    cfg["model"]["encoder"] = {
        "type": "exported_equiv_attention",
        "N": 4,
        "fields": [4, 8, 8, 16],
        "blocks": [1, 1, 1, 1],
        "attn_dim": 16,
        "attn_layers": 1,
        "attn_heads": 2,
        "attn_ff": 32,
    }
    model = build_model(cfg, tok).eval()
    batch = _batch(root, tok, n=2)
    enc = model.encode(batch["image"])
    assert enc.spatial is not None and enc.spatial.shape == (2, 32, 2, 2)
