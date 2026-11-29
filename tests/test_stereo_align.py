"""Tests for SpatialStereoHead CIP (R)/(S) enantiomer alignment."""

from __future__ import annotations

import torch

from ouroboros.decode.stereo_align import align_smiles_with_stereo_head, cip_counts
from ouroboros.eval.standardize import standardize
from ouroboros.geometry.propagation import mirror_smiles


def test_cip_counts_invert_under_mirror_smiles():
    s_ala = standardize("C[C@H](N)C(=O)O")
    r_ala = standardize(mirror_smiles(s_ala.smiles))
    assert cip_counts(s_ala.mol) == (0, 1)
    assert cip_counts(r_ala.mol) == (1, 0)


def test_align_flips_memorized_enantiomer_when_head_sees_opposite_cip():
    s_ala = standardize("C[C@H](N)C(=O)O").smiles
    r_ala = mirror_smiles(s_ala)
    # Batch of 2 drawings (normal=(S), mirror=(R)) where decoder collapsed to s_ala on both
    collapsed = [s_ala, s_ala]
    logits = torch.full((2, 4, 12, 12), -3.0)
    logits[0, 1, 5, 6] = 2.0  # image 0: strong chiral_S peak -> matches s_ala
    logits[1, 0, 5, 5] = 2.0  # image 1: strong chiral_R peak -> flips s_ala -> r_ala

    aligned = align_smiles_with_stereo_head(collapsed, logits)
    assert aligned == [s_ala, r_ala]

    # Exact C4 invariance: rotating logits by 90 degrees produces identical aligned SMILES
    rot_logits = torch.rot90(logits, k=1, dims=(-2, -1))
    assert align_smiles_with_stereo_head(collapsed, rot_logits) == [s_ala, r_ala]


def test_align_leaves_achiral_meso_and_low_confidence_predictions_untouched():
    s_ala = standardize("C[C@H](N)C(=O)O").smiles
    ez_alkene = "F/C=C/F"
    meso_tartaric = "O=C(O)[C@H](O)[C@@H](O)C(=O)O"
    logits = torch.full((3, 4, 8, 8), -3.0)
    # Weak sub-threshold activation on item 0; strong R on achiral E/Z and meso items 1 & 2
    logits[0, 0, 2, 2] = -1.5
    logits[1, 0, 2, 2] = 3.0
    logits[2, 0, 2, 2] = 3.0
    preds = [s_ala, ez_alkene, meso_tartaric]
    assert align_smiles_with_stereo_head(preds, logits) == preds
