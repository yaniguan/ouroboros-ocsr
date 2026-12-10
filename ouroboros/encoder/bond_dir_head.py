"""Per-bond wedge/hash classifier on decoder hidden states (#157).

``BondDirectionHead`` scores every candidate bond of a decoded SMILES (pairs of atom-token
positions from ``ouroboros.decode.bond_direction.smiles_bond_pairs``) into
``BOND_DIR_CLASSES``. The pair feature is ``[h_u, h_v, h_u * h_v, |h_u - h_v|]`` of the decoder
states at the two atom tokens; a self pair ``(u, u)`` stands for the bond from ``u`` to its
hydrogen. Targets come from ``bond_direction_targets`` on synthetic renderings.

``generate_with_bond_dirs`` is the decode-time ``bond_dir`` mode: greedy decode with hidden
states, classify bonds, register the decoded graph onto the image for 2D atom positions, and
let RDKit assign chirality from the predicted wedges (``align_smiles_with_bond_dirs``).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from ouroboros.decode.bond_direction import (
    BOND_DIR_CLASSES,
    align_smiles_with_bond_dirs,
    registered_coordinates,
    smiles_bond_pairs,
)


class BondDirectionHead(nn.Module):
    def __init__(self, d_model: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.n_classes = len(BOND_DIR_CLASSES)
        self.mlp = nn.Sequential(
            nn.Linear(4 * d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.n_classes),
        )

    def forward(self, hidden: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        """``hidden [B, T, D]``, ``pairs [B, P, 2]`` token positions (-1 = padding)
        -> logits ``[B, P, C]`` (padding rows are zeros)."""
        valid = (pairs >= 0).all(-1)
        idx = pairs.clamp_min(0)
        b = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
        hu = hidden[b, idx[..., 0]]
        hv = hidden[b, idx[..., 1]]
        feats = torch.cat([hu, hv, hu * hv, (hu - hv).abs()], dim=-1)
        return self.mlp(feats) * valid[..., None].to(hidden.dtype)

    @staticmethod
    def loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Cross-entropy over pairs; ``targets [B, P]`` with -100 for padding."""
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1), ignore_index=-100
        )


def collate_pair_targets(
    rows: Sequence[Sequence[tuple[int, int, int]]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[(tok_u, tok_v, cls), ...]`` per sample -> ``pairs [B, P, 2]``, ``targets [B, P]``.

    Token positions index the decoder states directly: state ``t`` of
    ``forward_with_hidden(ids[:, :-1])`` (or of greedy ``return_hidden``) emits token ``t``."""
    width = max((len(r) for r in rows), default=0) or 1
    pairs = torch.full((len(rows), width, 2), -1, dtype=torch.long)
    targets = torch.full((len(rows), width), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        for j, (tu, tv, c) in enumerate(r):
            pairs[i, j, 0], pairs[i, j, 1], targets[i, j] = tu, tv, c
    return pairs, targets


@torch.no_grad()
def generate_with_bond_dirs(
    model, head: BondDirectionHead, images: torch.Tensor, *, keep_existing: bool = True
) -> list[str]:
    """Greedy decode, then the ``bond_dir`` stereo mode for every image."""
    enc = model.encode(images)
    tok = model.tokenizer
    ids, hidden = model.decoder.greedy(
        enc.tokens, tok.bos_id, tok.eos_id, padding_mask=enc.padding_mask, return_hidden=True
    )
    out = []
    for i, row in enumerate(ids.tolist()):
        smiles = tok.decode(row)
        mol, pairs = smiles_bond_pairs(smiles)
        if mol is None or not pairs:
            out.append(smiles)
            continue
        pt = torch.tensor([[p[2], p[3]] for p in pairs], dtype=torch.long)[None]
        pt = pt.clamp_max(hidden.shape[1] - 1).to(hidden.device)
        cls = head(hidden[i : i + 1], pt).argmax(-1)[0].tolist()
        coords = registered_coordinates(mol, images[i, 0])
        pair_classes = [(p[0], p[1], c) for p, c in zip(pairs, cls, strict=True)]
        out.append(align_smiles_with_bond_dirs(smiles, pair_classes, coords,
                                               keep_existing=keep_existing))
    return out


__all__ = ["BondDirectionHead", "collate_pair_targets", "generate_with_bond_dirs"]
