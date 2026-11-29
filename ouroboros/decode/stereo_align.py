"""Align decoded SMILES enantiomer handedness with SpatialStereoHead 2D (R)/(S) heatmaps.

Why this exists:
  Autoregressive SMILES decoders map 2D image tokens to ``@`` / ``@@`` tokens whose meaning
  depends on the SMILES graph-traversal order (a global permutation parity). When fine-tuned
  from a single-isomer prior, the decoder can memorize ``constitution -> @/@@`` while the
  C4-equivariant ``SpatialStereoHead`` accurately localizes CIP ``(R)`` (channel 0) vs ``(S)``
  (channel 1) centers on the 2D drawing.

  For any predicted chiral molecule with non-zero net CIP handedness (``n_R != n_S``, covering
  all 1-center, 3-center, and homochiral 2-center molecules), global enantiomer inversion
  ``mirror_smiles(smi)`` negates ``n_R - n_S`` while keeping connectivity and E/Z double-bond
  stereochemistry unchanged. Comparing ``n_R - n_S`` against the head's C4-invariant ``(R) - (S)``
  activation reconciles the emitted stereoisomer with the drawn 2D wedges.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler

from ouroboros.eval.standardize import standardize
from ouroboros.geometry.propagation import mirror_smiles


def cip_counts(mol: Chem.Mol) -> tuple[int, int]:
    """Return ``(n_R, n_S)`` CIP tetrahedral counts for ``mol``."""
    m = Chem.Mol(mol)
    rdCIPLabeler.AssignCIPLabels(m)
    n_r = 0
    n_s = 0
    for atom in m.GetAtoms():
        if atom.HasProp("_CIPCode"):
            code = atom.GetProp("_CIPCode").upper()
            if code == "R":
                n_r += 1
            elif code == "S":
                n_s += 1
    return n_r, n_s


def align_smiles_with_stereo_head(
    smiles_list: Sequence[str],
    head_logits: torch.Tensor | None,
    *,
    min_peak: float = 0.25,
    bg_floor: float = 0.12,
    min_margin: float = 0.05,
) -> list[str]:
    """Flip ``smi -> mirror_smiles(smi)`` when ``head_logits`` strongly contradicts net CIP sign."""
    out = list(smiles_list)
    if head_logits is None or len(out) == 0:
        return out
    probs = torch.sigmoid(head_logits.detach().float()).cpu()
    if probs.ndim != 4 or probs.shape[0] != len(out) or probs.shape[1] < 2:
        raise ValueError(
            f"Expected head_logits [B={len(out)}, >=2, H, W], got {tuple(probs.shape)}"
        )

    for i, smi in enumerate(out):
        if not smi or "@" not in smi:
            continue
        r_map = probs[i, 0]
        s_map = probs[i, 1]
        r_peak = float(r_map.max())
        s_peak = float(s_map.max())
        if max(r_peak, s_peak) < min_peak:
            continue
        r_mass = float((r_map - bg_floor).clamp_min(0.0).sum())
        s_mass = float((s_map - bg_floor).clamp_min(0.0).sum())
        vis_delta = (r_peak - s_peak) + 0.5 * (r_mass - s_mass)
        if abs(vis_delta) < min_margin:
            continue

        std = standardize(smi)
        if not std.valid or std.mol is None or std.smiles is None:
            continue
        n_r, n_s = cip_counts(std.mol)
        net_cip = n_r - n_s
        if net_cip == 0:
            continue
        if vis_delta * net_cip < 0.0:
            flipped = mirror_smiles(std.smiles)
            if flipped:
                out[i] = flipped
    return out


__all__ = ["align_smiles_with_stereo_head", "cip_counts"]
