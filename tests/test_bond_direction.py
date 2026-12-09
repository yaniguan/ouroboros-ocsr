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
