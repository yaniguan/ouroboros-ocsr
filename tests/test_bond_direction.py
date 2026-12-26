"""Wedge/hash bond classes, RDKit chirality from bond directions, and the bond head (#157)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from rdkit import Chem

from ouroboros.data.render import RenderStyle, depict, label_of
from ouroboros.decode.bond_direction import (
    BOND_DIR_CLASSES,
    CLASS_INDEX,
    align_smiles_with_bond_dirs,
    apply_bond_labels,
    bond_direction_targets,
    drawn_bond_labels,
    is_reflection,
    smiles_bond_pairs,
)
from ouroboros.decode.tokenizer import SmilesTokenizer, tokenize
from ouroboros.encoder.bond_dir_head import (
    BondDirectionHead,
    collate_pair_targets,
    generate_with_bond_dirs,
)
from ouroboros.eval.standardize import standardize
from ouroboros.labels import labelled_smiles
from ouroboros.model import build_model

ROOT = Path(__file__).resolve().parents[1]
CHIRAL = ["C[C@H](N)C(=O)O", "C[C@@H](O)c1ccccc1", "C[C@H]1CC[C@@H](O)C1",
          "C[C@@H]1CCCN1C(=O)[C@H](C)N", "F[C@@H](Cl)Br"]


def _std(s: str) -> str:
    return standardize(s).smiles


@pytest.mark.parametrize("smiles", CHIRAL)
@pytest.mark.parametrize("mirror", [False, True])
def test_drawn_wedges_and_coordinates_recover_label(smiles, mirror):
    drawn = depict(Chem.MolFromSmiles(smiles), RenderStyle(), mirror=mirror)
    heavy = Chem.RemoveHs(drawn)
    labels = drawn_bond_labels(drawn)
    assert labels and set(labels.values()) <= set(BOND_DIR_CLASSES)
    xy = heavy.GetConformer().GetPositions()[:, :2]
    out = apply_bond_labels(heavy, xy, labels, keep_existing=False)
    assert _std(labelled_smiles(out)) == _std(label_of(drawn))
    # reflecting the coordinates while keeping the wedges gives the enantiomer
    flipped = apply_bond_labels(heavy, xy * np.array([-1.0, 1.0]), labels)
    assert _std(labelled_smiles(flipped)) != _std(label_of(drawn))


def test_wedge_classes_and_wavy():
    mol = Chem.MolFromSmiles("CC(N)O")
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [1.5, 0.87], [1.5, -0.87]])
    r = apply_bond_labels(mol, xy, {(0, 1): "wedge_end"})  # narrow end on atom 1
    s = apply_bond_labels(mol, xy, {(0, 1): "hash_end"})
    assert "@" in Chem.MolToSmiles(r) and "@" in Chem.MolToSmiles(s)
    assert _std(Chem.MolToSmiles(r)) != _std(Chem.MolToSmiles(s))
    h_wedge = apply_bond_labels(mol, xy, {(1, 1): "wedge_begin"})  # wedge to the hydrogen
    h_hash = apply_bond_labels(mol, xy, {(1, 1): "hash_begin"})
    assert "@" in Chem.MolToSmiles(h_wedge)
    assert _std(Chem.MolToSmiles(h_wedge)) != _std(Chem.MolToSmiles(h_hash))
    plain = apply_bond_labels(mol, xy, {(0, 1): "plain"})
    assert "@" not in Chem.MolToSmiles(plain)
    wavy = apply_bond_labels(Chem.MolFromSmiles("C[C@H](N)O"), xy, {(1, 1): "wavy"},
                             keep_existing=True)
    assert "@" not in Chem.MolToSmiles(wavy)
    with pytest.raises(ValueError):
        apply_bond_labels(mol, xy[:2], {})
    with pytest.raises(ValueError):
        apply_bond_labels(mol, xy, {(0, 1): "bogus"})


def test_keep_existing_only_overrides_wedged_atoms():
    mol = Chem.MolFromSmiles("C[C@H](N)[C@@H](C)O")
    xy = np.array([[0, 0], [1, 0], [1.5, 0.87], [1.5, -0.87], [2.5, -0.87], [1.0, -1.7]],
                  dtype=float)
    kept = apply_bond_labels(mol, xy, {}, keep_existing=True)
    assert _std(Chem.MolToSmiles(kept)) == _std("C[C@H](N)[C@@H](C)O")
    cleared = apply_bond_labels(mol, xy, {}, keep_existing=False)
    assert "@" not in Chem.MolToSmiles(cleared)


def test_smiles_bond_pairs_and_targets():
    mol, pairs = smiles_bond_pairs("C[C@H](N)O")
    toks = tokenize("C[C@H](N)O")
    assert mol is not None
    heavy = [p for p in pairs if p[0] != p[1]]
    assert len(heavy) == mol.GetNumBonds() and all(p[2] < p[3] for p in heavy)
    assert any(p[0] == p[1] and toks[p[2]] == "[C@H]" for p in pairs)
    assert smiles_bond_pairs("C1CC") == (None, [])
    drawn = depict(Chem.MolFromSmiles("C[C@@H](O)c1ccccc1"), RenderStyle())
    label = label_of(drawn)
    targets = bond_direction_targets(drawn, label)
    assert targets is not None
    assert sum(c != CLASS_INDEX["plain"] for _, _, c in targets) == len(drawn_bond_labels(drawn))
    # the targets alone (no drawing) plus the drawing's positions rebuild the label
    lmol, lpairs = smiles_bond_pairs(label)
    match = Chem.RemoveHs(drawn).GetSubstructMatch(lmol, useChirality=True)
    xy = Chem.RemoveHs(drawn).GetConformer().GetPositions()[list(match), :2]
    pair_classes = [(p[0], p[1], t[2]) for p, t in zip(lpairs, targets, strict=True)]
    assert _std(align_smiles_with_bond_dirs(label, pair_classes, xy, keep_existing=False)) \
        == _std(label)


def test_align_falls_back_on_failure():
    assert align_smiles_with_bond_dirs("C1CC", [(0, 1, 1)], np.zeros((3, 2))) == "C1CC"
    assert align_smiles_with_bond_dirs("CCO", [(0, 1, 0)], np.zeros((3, 2))) == "CCO"
    assert align_smiles_with_bond_dirs("CCO", [(0, 1, 1)], None) == "CCO"


def test_is_reflection():
    a = np.array([[0, 0], [1, 0], [0, 2], [3, 1]], dtype=float)
    rot = a @ np.array([[0, -1], [1, 0]])
    assert not is_reflection(a, rot * 2 + 5)
    assert is_reflection(a, a * np.array([-1, 1]))


def test_bond_head_shapes_loss_and_decode_mode():
    head = BondDirectionHead(d_model=8, hidden=16)
    hidden = torch.randn(2, 5, 8)
    pairs, targets = collate_pair_targets([[(0, 1, 1), (2, 2, 0)], [(1, 3, 3)]])
    assert pairs.shape == (2, 2, 2) and targets[1, 1] == -100
    logits = head(hidden, pairs)
    assert logits.shape == (2, 2, len(BOND_DIR_CLASSES))
    assert torch.equal(logits[1, 1], torch.zeros(len(BOND_DIR_CLASSES)))
    loss = head.loss(logits, targets)
    loss.backward()
    assert torch.isfinite(loss)

    smiles = ["CCO", "C[C@H](N)O"]
    cfg = {"data": {"image_size": 32}, "model": {
        "encoder": {"type": "baseline", "widths": [4, 8, 8, 16], "blocks": [1, 1, 1, 1],
                    "mixer_layers": 1, "mixer_heads": 2, "mixer_ff": 32},
        "decoder": {"d_model": 16, "n_layers": 1, "n_heads": 2, "d_ff": 32, "max_len": 12}}}
    torch.manual_seed(0)
    model = build_model(cfg, SmilesTokenizer.build(smiles)).eval()
    out = generate_with_bond_dirs(model, BondDirectionHead(16).eval(), torch.rand(2, 1, 32, 32))
    assert len(out) == 2 and all(isinstance(s, str) for s in out)


def test_oracle_script_runs_on_two_molecules(tmp_path):
    spec = importlib.util.spec_from_file_location("oracle", ROOT / "scripts/oracle_bond_dirs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "o.json"
    assert mod.main(["--n", "2", "--out", str(out)]) == 0
    import json

    rep = json.loads(out.read_text())
    assert rep["all"]["n_drawings"] == 4
    assert rep["all"]["drawn"]["center_recovery"] == 1.0


def test_reflection_hypotheses_geometry():
    from ouroboros.decode.bond_direction import reflection_hypotheses

    pts = np.array([[0.2, 0.3], [0.5, 0.35], [0.7, 0.6], [0.3, 0.75]], dtype=np.float64)
    hyps = reflection_hypotheses(pts)
    assert len(hyps) == 2
    d0 = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    for h in hyps:
        assert is_reflection(pts, h)
        assert np.allclose(h.mean(axis=0), pts.mean(axis=0), atol=1e-12)
        d1 = np.linalg.norm(h[:, None] - h[None], axis=-1)
        assert np.allclose(d0, d1, atol=1e-9)
    assert reflection_hypotheses(pts[:2]) == []


def test_render_registered_places_atoms_accurately():
    from ouroboros.data.render import RenderStyle, render
    from ouroboros.decode.bond_direction import render_registered

    style = RenderStyle()
    mol = Chem.MolFromSmiles("C[C@H](N)C(=O)O")
    r = render(mol, style, size=256, seed=0, apply_postprocess=False)
    heavy = Chem.RemoveHs(Chem.MolFromMolBlock(r.molblock))
    # Build normalized uv from known 2D conformer centred in the canvas
    xy = heavy.GetConformer().GetPositions()[:, :2]
    xy0 = xy - xy.mean(axis=0)
    scale = 0.25 / max(float(np.abs(xy0).max()), 1e-6)
    uv = np.stack([0.5 + xy0[:, 0] * scale, 0.5 - xy0[:, 1] * scale], axis=1)
    ink = render_registered(heavy, uv, (256, 256), style=style)
    assert ink.shape == (256, 256)
    assert ink.dtype == np.float32
    assert float(ink.max()) > 0.5
    ys, xs = np.nonzero(ink > 0.2)
    ink_center = np.array([xs.mean() / 256.0, ys.mean() / 256.0])
    assert float(np.linalg.norm(ink_center - uv.mean(axis=0))) < 0.08


@pytest.mark.parametrize("mirror", [False, True])
def test_resolve_registration_reflection_catches_reflected_and_keeps_correct(mirror):
    from ouroboros.data.render import RenderStyle, depict, extract_stereo_keypoints, render
    from ouroboros.decode.bond_direction import (
        reflection_hypotheses,
        resolve_registration_reflection,
    )
    from ouroboros.decode.stereo_align import atom_cip_map

    style = RenderStyle()
    smiles = "CC[C@H](N)C(=O)OCC1=CC=C(Cl)C=C1"
    mol = Chem.MolFromSmiles(smiles)
    drawn = depict(mol, style, mirror=mirror)
    r = render(mol, style, size=256, mirror=mirror, seed=0, apply_postprocess=False)
    heavy = Chem.RemoveHs(drawn)
    gold_cip = atom_cip_map(heavy)
    labels = drawn_bond_labels(drawn)
    ink = 1.0 - np.asarray(r.image, dtype=np.float32) / 255.0
    drawn_xy = heavy.GetConformer().GetPositions()[:, :2]

    # Exact canvas uv of every heavy atom via RDKit's own drawer coordinates
    kps = extract_stereo_keypoints(drawn, style, size=256)
    assert kps is not None
    # Reconstruct exact uv for all heavy atoms by rendering with SetScale via _draw_at
    # or using registered_coordinates on the clean image
    from ouroboros.decode.stereo_align import register_mol_2d_to_image

    uv_good = register_mol_2d_to_image(heavy, list(range(heavy.GetNumAtoms())), image=ink)
    assert uv_good is not None
    good_xy = np.stack([uv_good[:, 0], -uv_good[:, 1]], axis=1)
    assert not is_reflection(drawn_xy, good_xy)

    # 1. Correct uv (plus small +-2 px jitter) must NOT flip
    rng = np.random.default_rng(0)
    uv_jitter = uv_good + rng.uniform(-2.0 / 256.0, 2.0 / 256.0, size=uv_good.shape)
    out_good, flipped_good = resolve_registration_reflection(heavy, ink, uv_jitter, style=style)
    assert not flipped_good
    assert not is_reflection(drawn_xy, np.stack([out_good[:, 0], -out_good[:, 1]], axis=1))

    # 2. Synthetically reflected uv MUST be caught and flipped back with 100% CIP recovery
    uv_bad = reflection_hypotheses(uv_good)[0]
    assert is_reflection(drawn_xy, np.stack([uv_bad[:, 0], -uv_bad[:, 1]], axis=1))
    out_fixed, flipped_bad = resolve_registration_reflection(heavy, ink, uv_bad, style=style)
    assert flipped_bad
    fixed_xy = np.stack([out_fixed[:, 0], -out_fixed[:, 1]], axis=1)
    assert not is_reflection(drawn_xy, fixed_xy)
    rebuilt = apply_bond_labels(heavy, fixed_xy, labels, keep_existing=False, ez_from_coords=True)
    assert atom_cip_map(rebuilt) == gold_cip


def test_resolve_registration_reflection_degenerate_inputs():
    from ouroboros.decode.bond_direction import resolve_registration_reflection

    mol2 = Chem.MolFromSmiles("CO")
    blank = np.zeros((64, 64), dtype=np.float32)
    uv2 = np.array([[0.3, 0.5], [0.7, 0.5]], dtype=np.float64)
    out_none, fl_none = resolve_registration_reflection(mol2, blank, None)
    assert out_none is None and fl_none is False
    out2, fl2 = resolve_registration_reflection(mol2, blank, uv2)
    assert fl2 is False and np.allclose(out2, uv2)

    mol4 = Chem.MolFromSmiles("CC(N)O")
    uv4 = np.array([[0.3, 0.5], [0.5, 0.5], [0.5, 0.3], [0.7, 0.5]], dtype=np.float64)
    out_blank, fl_blank = resolve_registration_reflection(mol4, blank, uv4)
    assert fl_blank is False and np.allclose(out_blank, uv4)


def test_oracle_script_reports_registered_rc_and_diagnosis(tmp_path):
    import json

    spec = importlib.util.spec_from_file_location("oracle", ROOT / "scripts/oracle_bond_dirs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "o_rc.json"
    assert mod.main(["--n", "3", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    s = rep["all"]
    assert "registered_rc" in s
    assert "registered_rc_reflection_rate" in s
    assert "rc_fixed" in s and "rc_broke" in s and "rc_flip_rate" in s
    assert "nonreflected_failure_diagnosis" in s
    assert s["registered_rc"]["center_recovery"] >= s["registered"]["center_recovery"]
