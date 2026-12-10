"""Data plumbing for GRPO post-training (#156): split guards, val halves, synthetic anchors.

* ``val_half(id)`` splits validation ids into two fixed halves by SHA-256, so the checkpoint is
  chosen on ``select`` and reported on ``report`` without any manual bookkeeping.
* ``check_training_source`` refuses evaluation splits as GRPO training data (validation shards,
  test shards and anything under a ``frozen-test`` path).
* ``SyntheticAnchor`` renders labelled synthetic images on the fly for the supervised
  cross-entropy anchor (and for CPU smoke runs when no real training shards are available).
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from rdkit import Chem

from ouroboros.data.render import RenderStyle, render, sample_style

EVAL_SPLITS = frozenset({"val", "valid", "validation", "test"})


def val_half(item_id: str) -> str:
    """``"select"`` or ``"report"``: a stable 50/50 split of validation ids."""
    return "select" if hashlib.sha256(item_id.encode()).digest()[0] % 2 == 0 else "report"


def check_training_source(shards: str | Path, split: str) -> None:
    """Raise if ``(shards, split)`` points at an evaluation split."""
    if split.lower() in EVAL_SPLITS:
        raise ValueError(f"refusing to train on evaluation split {split!r}")
    if "frozen-test" in str(shards).lower() or "frozen_test" in str(shards).lower():
        raise ValueError(f"refusing to train on a frozen test path: {shards}")


def ink_tensor(img: Image.Image, image_size: int) -> torch.Tensor:
    """PIL grayscale -> ``[1, S, S]`` ink in ``[0, 1]`` (same convention as ``ShardDataset``)."""
    img = img.convert("L")
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return 1.0 - torch.from_numpy(np.asarray(img, dtype=np.float32))[None] / 255.0


class SyntheticAnchor:
    """Render ``(image, label SMILES)`` pairs from a SMILES pool with random drawing styles."""

    def __init__(
        self,
        smiles: Sequence[str],
        image_size: int,
        *,
        seed: int = 0,
        random_style: bool = True,
    ):
        self.pool = [s for s in smiles if Chem.MolFromSmiles(s) is not None]
        if not self.pool:
            raise ValueError("no parsable SMILES in the anchor pool")
        self.image_size = int(image_size)
        self.rng = random.Random(seed)
        self.random_style = random_style

    def sample(self, n: int) -> tuple[torch.Tensor, list[str]]:
        imgs, labels = [], []
        for _ in range(n):
            mol = Chem.MolFromSmiles(self.rng.choice(self.pool))
            style = sample_style(self.rng) if self.random_style else RenderStyle()
            r = render(mol, style, size=self.image_size, seed=self.rng.randrange(1 << 30))
            imgs.append(ink_tensor(r.image, self.image_size))
            labels.append(r.label)
        return torch.stack(imgs), labels


def encode_batch(tokenizer, smiles: Sequence[str], max_len: int | None = None) -> torch.Tensor:
    """Right-padded ``[B, T]`` token ids with BOS/EOS (truncated to ``max_len`` if given)."""
    rows = [tokenizer.encode(s) for s in smiles]
    if max_len is not None:
        rows = [r[:max_len] for r in rows]
    width = max(len(r) for r in rows)
    out = torch.full((len(rows), width), tokenizer.pad_id, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r, dtype=torch.long)
    return out


__all__ = [
    "EVAL_SPLITS",
    "SyntheticAnchor",
    "check_training_source",
    "encode_batch",
    "ink_tensor",
    "val_half",
]
