"""Regression tests for Issue #120: extxyz backslashes, UI dataset export, and conformer guards."""

from __future__ import annotations

from ouroboros.geometry.conformers import embed, embed_smiles, lowest_energy_conformer


def test_conformers_reject_dummy_and_multifragment_and_embed_smiles() -> None:
    assert embed("*c1ccccc1") == (None, "pseudo_atoms")
    assert embed("CCO.O") == (None, "multi_fragment")
    res = lowest_energy_conformer("*c1ccccc1", n_conf=1)
    assert res.status == "pseudo_atoms"

    emb = embed_smiles("C[C@H](O)C(=O)O", num_confs=2, seed=0)
    assert emb is not None
    assert emb.stereo_ok is True
    assert emb.positions.shape[1] == 3
    assert len(emb.atomic_numbers) == emb.positions.shape[0]
    assert len(emb.all_positions) == 2
    assert embed_smiles("*C") is None


