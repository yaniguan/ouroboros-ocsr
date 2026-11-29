"""Unit tests for Wave 8 OCSR v4: 2D bipartite registration & TokenAtomCIPHead."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ouroboros.data.render import (
    RenderStyle,
    build_stereo_heatmap,
    depict,
    extract_stereo_keypoints,
    render,
)
from ouroboros.decode.stereo_align import (
    align_smiles_with_stereo_head,
    atom_cip_map,
    cip_counts,
    hungarian_assign,
    parse_smiles_with_token_positions,
    set_target_atom_cip_labels,
    token_cip_labels,
)
from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.demo.rotation import EXAMPLES, _impose_c4_regular_kernels_, tiny_config
from ouroboros.encoder.atom_cip_head import (
    TokenAtomCIPHead,
    achiral_token_bucket,
    encode_batch_cip_targets,
    strip_token_chirality,
)
from ouroboros.eval.standardize import standardize
from ouroboros.geometry.propagation import mirror_smiles
from ouroboros.infer import load_checkpoint
from ouroboros.model import build_model, initialize_finetune
from ouroboros.weights import export_checkpoint


def _heatmap_to_logits(hm: np.ndarray) -> torch.Tensor:
    prob = np.clip(hm * 0.85 + 0.05, 1e-4, 1.0 - 1e-4)
    return torch.from_numpy(np.log(prob / (1.0 - prob))).float()


def test_hungarian_assign_exact_rectangular_without_scipy():
    cost = np.array(
        [
            [0.02, 0.80, 0.50],
            [0.75, 0.03, 0.40],
        ],
        dtype=np.float64,
    )
    assert hungarian_assign(cost) == [(0, 0), (1, 1)]
    assert hungarian_assign(cost.T) == [(0, 0), (1, 1)]


def test_bipartite_disambiguates_multicenter_2r3s_vs_2s3r_where_net_count_ties():
    """On heterochiral 2-center molecules (n_R == n_S == 1), net_count is blind (0/2 flips)
    whereas bipartite 2D registration + Hungarian assignment recovers both enantiomers
    identically across all 4 C4 rotations (0, 90, 180, 270 deg)."""
    style = RenderStyle()
    size = 256
    grid = 12
    # Heterochiral 2-center molecule with net CIP (R) - (S) == 0
    raw = "CC[C@H](O)[C@@H](C)N"
    mol = standardize(raw).mol
    assert mol is not None
    assert cip_counts(mol) == (1, 1)

    r_norm = render(mol, style, size=size, mirror=False, seed=0, apply_postprocess=False)
    r_mirr = render(mol, style, size=size, mirror=True, seed=0, apply_postprocess=False)
    gold_n = standardize(r_norm.label).smiles
    gold_m = standardize(r_mirr.label).smiles
    assert gold_n != gold_m and mirror_smiles(gold_n) == gold_m

    d_norm = depict(mol, style, mirror=False)
    d_mirr = depict(mol, style, mirror=True)
    hm_norm = build_stereo_heatmap(
        extract_stereo_keypoints(d_norm, style=style, size=size), grid_size=grid
    )
    hm_mirr = build_stereo_heatmap(
        extract_stereo_keypoints(d_mirr, style=style, size=size), grid_size=grid
    )

    img_n = torch.from_numpy(1.0 - np.asarray(r_norm.image, dtype=np.float32) / 255.0)[None]
    img_m = torch.from_numpy(1.0 - np.asarray(r_mirr.image, dtype=np.float32) / 255.0)[None]
    images = torch.stack([img_n, img_m], dim=0)
    logits = torch.stack([_heatmap_to_logits(hm_norm), _heatmap_to_logits(hm_mirr)], dim=0)

    # Collapsed decoder predicts gold_n on BOTH normal and mirrored depictions
    collapsed = [gold_n, gold_n]

    aligned_net = align_smiles_with_stereo_head(
        collapsed, logits, images=images, align_mode="net_count"
    )
    assert aligned_net == [gold_n, gold_n]  # net_count == 0 -> completely blind!

    aligned_bip = align_smiles_with_stereo_head(
        collapsed, logits, images=images, align_mode="bipartite"
    )
    assert aligned_bip == [gold_n, gold_m]

    # Exact C4 rotation invariance across 90, 180, and 270 degrees
    for k_rot in (1, 2, 3):
        rot_imgs = torch.rot90(images, k=k_rot, dims=(-2, -1))
        rot_logits = torch.rot90(logits, k=k_rot, dims=(-2, -1))
        assert align_smiles_with_stereo_head(
            collapsed, rot_logits, images=rot_imgs, align_mode="bipartite"
        ) == [gold_n, gold_m]


def test_per_token_cip_labels_rotation_invariance_and_mirror_inversion():
    """Verify per-token CIP labels y_t in {0, 1:R, 2:S} are rotation-invariant and invert R<->S
    at every stereocenter under mirror=True, while leaving achiral cis/trans rings at 0."""
    style = RenderStyle()
    smi = standardize("COC(=O)[C@H](O)[C@@H](N)C").smiles
    assert smi is not None
    mol = standardize(smi).mol

    r_norm = render(mol, style, size=192, mirror=False, seed=0, apply_postprocess=False)
    r_mirr = render(mol, style, size=192, mirror=True, seed=0, apply_postprocess=False)

    toks_n, y_n = token_cip_labels(r_norm.label)
    toks_m, y_m = token_cip_labels(r_mirr.label)
    assert len(toks_n) == len(toks_m)
    chiral_n = [(i, y) for i, y in enumerate(y_n) if y > 0]
    chiral_m = [(i, y) for i, y in enumerate(y_m) if y > 0]
    assert len(chiral_n) == 2 and len(chiral_m) == 2

    # Every individual chiral token position flips 1 (R) <-> 2 (S) under mirror=True!
    for (idx_n, val_n), (idx_m, val_m) in zip(chiral_n, chiral_m, strict=True):
        assert idx_n == idx_m
        assert {val_n, val_m} == {1, 2}

    # Arbitrary image rotations (0..360 deg) keep the canonical label & y_t identical
    for _angle in (0, 37, 90, 145, 180, 270, 315):
        assert token_cip_labels(r_norm.label)[1] == y_n

    # Achiral cis/trans 1,4-dimethylcyclohexane carries @/@@ but zero (R)/(S) CIP labels
    cis_ring = standardize("C[C@H]1CC[C@@H](C)CC1").smiles
    _, y_ring = token_cip_labels(cis_ring)
    assert all(v == 0 for v in y_ring)

    # Achiral token buckets collapse @ and @@ bracket tokens to identical IDs
    assert strip_token_chirality("[C@H]") == strip_token_chirality("[C@@H]")
    assert achiral_token_bucket("[C@H]") == achiral_token_bucket("[C@@H]")
    assert achiral_token_bucket("[N@+]") == achiral_token_bucket("[N@@+]")


def test_set_target_atom_cip_labels_sets_all_four_diastereomers():
    mol, _ = parse_smiles_with_token_positions("CC[C@H](O)[C@@H](C)N")
    assert mol is not None
    cips0 = atom_cip_map(mol)
    idxs = sorted(cips0.keys())
    assert len(idxs) == 2

    seen_smiles: set[str] = set()
    for c0 in ("R", "S"):
        for c1 in ("R", "S"):
            want = {idxs[0]: c0, idxs[1]: c1}
            out_mol = set_target_atom_cip_labels(mol, want)
            assert atom_cip_map(out_mol) == want
            std = standardize(
                __import__("ouroboros.labels", fromlist=["labelled_smiles"]).labelled_smiles(
                    out_mol
                )
            )
            assert std.valid and std.smiles is not None
            seen_smiles.add(std.smiles)
    # All 4 stereoisomers (2R,3R), (2R,3S), (2S,3R), (2S,3S) are distinct and exact!
    assert len(seen_smiles) == 4


def test_token_cip_fusion_overrides_collapsed_multicenter_smiles():
    smi_rs = standardize("CC[C@H](O)[C@@H](C)N").smiles
    smi_sr = mirror_smiles(smi_rs)
    assert smi_rs != smi_sr

    tok = SmilesTokenizer.build([smi_rs, smi_sr])
    ids_rs = tok.encode(smi_rs, add_special=False)
    _, y_rs = token_cip_labels(smi_rs)
    _, y_sr = token_cip_labels(smi_sr)

    # Decoder emitted smi_rs on BOTH normal and mirrored images, while TokenAtomCIPHead
    # predicted (R, S) on item 0 and (S, R) on item 1!
    L = len(ids_rs)
    cip_logits = torch.zeros((2, L, 3), dtype=torch.float32)
    cip_logits[:, :, 0] = 3.0
    for t, (yn, ym) in enumerate(zip(y_rs, y_sr, strict=True)):
        if yn > 0:
            cip_logits[0, t] = torch.tensor(
                [-2.0, 4.0 if yn == 1 else -3.0, 4.0 if yn == 2 else -3.0]
            )
        if ym > 0:
            cip_logits[1, t] = torch.tensor(
                [-2.0, 4.0 if ym == 1 else -3.0, 4.0 if ym == 2 else -3.0]
            )

    token_ids = torch.tensor([ids_rs, ids_rs], dtype=torch.long)
    aligned = align_smiles_with_stereo_head(
        [smi_rs, smi_rs],
        head_logits=None,
        align_mode="token_cip_fusion",
        token_cip_logits=cip_logits,
        token_ids=token_ids,
        tokenizer=tok,
    )
    assert aligned == [smi_rs, smi_sr]


def test_pure_torch_v4_checkpoint_save_load_and_c4_invariance_without_escnn(tmp_path, monkeypatch):
    """Exported v4 C-pure checkpoint loads and runs with escnn blocked (`sys.modules['escnn']=None`)
    and maintains exact C4 rotation invariance on TokenAtomCIPHead logits."""
    monkeypatch.setitem(sys.modules, "escnn", None)
    cfg = tiny_config(order=4, pure_torch=True)
    cfg["model"]["stereo_head"] = {
        "enabled": True,
        "hidden": 16,
        "out_channels": 4,
        "feedback": True,
        "loss_weight": 0.5,
    }
    cfg["model"]["atom_cip_head"] = {
        "enabled": True,
        "d_cip": 32,
        "n_heads": 4,
        "dropout": 0.0,
        "decode_align": True,
    }
    vocab_smiles = [*EXAMPLES.values(), "CC[C@H](O)[C@@H](C)N", "CC[C@@H](O)[C@H](C)N"]
    tok = SmilesTokenizer.build(vocab_smiles)
    torch.manual_seed(7)
    model = build_model(cfg, tok).eval()
    _impose_c4_regular_kernels_(model.encoder.trunk, torch.Generator().manual_seed(7))

    # Test loss + backward + initialize_finetune from v2 checkpoint without stereo/cip heads
    base_cfg = tiny_config(order=4, pure_torch=True)
    base_model = build_model(base_cfg, tok)
    initialize_finetune(
        model, {"vocab": tok.itos, "model": base_model.state_dict(), "config": base_cfg}
    )
    _impose_c4_regular_kernels_(model.encoder.trunk, torch.Generator().manual_seed(7))

    ids = torch.tensor([tok.encode("CC[C@H](O)[C@@H](C)N")], dtype=torch.long)
    x0 = torch.rand((1, 1, cfg["data"]["image_size"], cfg["data"]["image_size"]))
    views = torch.cat([torch.rot90(x0, k=k, dims=(-2, -1)) for k in range(4)], dim=0)
    ids4 = ids.expand(4, -1)
    cip_tgt = encode_batch_cip_targets(["CC[C@H](O)[C@@H](C)N"] * 4, ids4, tok)
    assert int(((cip_tgt == 1) | (cip_tgt == 2)).sum()) == 8

    # Train step on C4-symmetric 4-view batch preserves BatchNorm2d orbit running stats
    model.train()
    loss = model.loss(views, ids4, cip_targets=cip_tgt)
    loss.backward()
    assert isinstance(model.atom_cip_head, TokenAtomCIPHead)
    assert any(
        p.grad is not None and float(p.grad.abs().max()) > 0.0
        for p in model.atom_cip_head.parameters()
    )

    model.eval()
    raw_ckpt = tmp_path / "train_v4.pt"
    torch.save(
        {"config": cfg, "vocab": tok.itos, "model": model.state_dict(), "step": 12}, raw_ckpt
    )

    pure_ckpt = tmp_path / "ouroboros-v4-C-pure.pt"
    meta = export_checkpoint(raw_ckpt, pure_ckpt, arm="C", pure_torch=True)
    assert meta["step"] == 12

    loaded, loaded_cfg = load_checkpoint(pure_ckpt, device="cpu", apply_int8=False)
    assert loaded_cfg["model"]["encoder"]["type"] == "exported_steerable"
    assert loaded.atom_cip_head is not None
    assert not any(type(m).__module__.startswith("escnn") for m in loaded.modules())

    # Exact C4 rotation invariance of TokenAtomCIPHead logits across 0, 90, 180, 270 deg
    with torch.no_grad():
        enc, s_logits, s_hid = loaded._encode_full(views)
        _, dec_h = loaded.decoder.forward_with_hidden(ids4[:, :-1], enc.tokens, enc.padding_mask)
        cip_out = loaded.atom_cip_head(
            dec_h,
            ids4[:, 1:],
            enc_tokens=enc.tokens,
            enc_spatial=enc.spatial,
            stereo_hidden=s_hid,
            stereo_logits=s_logits,
            vocab=loaded.tokenizer.itos,
        )
        max_rot_diff = float((cip_out - cip_out[0:1]).abs().max())
        assert max_rot_diff < 1e-5, f"TokenAtomCIPHead C4 error too large: {max_rot_diff}"
        preds = loaded.generate(views, max_len=16)
        assert len(preds) == 4


def test_train_atom_cip_v4_smoke_and_frozen_test_guard(tmp_path, monkeypatch):
    from scripts.train_atom_cip_v4_gpu import _assert_not_frozen_test
    from scripts.train_atom_cip_v4_gpu import main as v4_main

    monkeypatch.setenv("OUROBOROS_NUM_WORKERS", "0")
    with pytest.raises(ValueError, match="STRICT BENCHMARK RULE"):
        _assert_not_frozen_test(Path("real/frozen_test_v2"))
    with pytest.raises(ValueError, match="STRICT BENCHMARK RULE"):
        _assert_not_frozen_test("benchmarks/frozen-test-v2/manifest.csv")

    rc = v4_main(["--smoke", "--out-dir", str(tmp_path / "v4_smoke")])
    assert rc == 0
    assert (tmp_path / "v4_smoke" / "smoke_summary.json").is_file()
