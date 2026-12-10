"""Chemistry rewards and pass@k for sampled SMILES groups (GRPO post-training, #156).

The reward for one sampled prediction against its gold SMILES is a weighted sum of terms that
all use the scoring rules of ``ouroboros.eval.metrics`` (both sides standardized first):

  flat       stereo-free canonical SMILES match (constitution correct)
  stereo_f1  F1 of defined stereo elements (tetrahedral + E/Z), *gated on* ``flat``; when
             neither side defines any stereo element the term is 1.0 (nothing to get wrong)
  exact      strict canonical SMILES match with full stereo
  inchikey   standard InChIKey match (stereo layers kept)
  valid      RDKit validity (a small shaping term)

``RewardWeights.week2()`` is the first-experiment reward of the issue (flat + gated stereo F1 +
small validity); ``RewardWeights.full()`` adds the exact / InChIKey terms of the fuller design.
Every component is in ``[0, 1]``, so the reward lies in ``[0, sum(weights)]``.

``pass_at_k`` is the unbiased estimator of Chen et al. (2021): with ``n`` samples of which ``c``
are correct, ``1 - C(n - c, k) / C(n, k)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from ouroboros.eval.metrics import _stereo_elements, stereo_element_counts
from ouroboros.eval.standardize import Std, flat_smiles, standard_inchikey, standardize


@dataclass(frozen=True)
class RewardWeights:
    flat: float = 1.0
    stereo_f1: float = 1.0
    exact: float = 0.0
    inchikey: float = 0.0
    valid: float = 0.1

    @classmethod
    def week2(cls) -> RewardWeights:
        return cls(flat=1.0, stereo_f1=1.0, exact=0.0, inchikey=0.0, valid=0.1)

    @classmethod
    def full(cls) -> RewardWeights:
        return cls(flat=0.5, stereo_f1=0.5, exact=1.0, inchikey=0.5, valid=0.1)

    @property
    def max_reward(self) -> float:
        return self.flat + self.stereo_f1 + self.exact + self.inchikey + self.valid


@dataclass(frozen=True)
class RewardParts:
    valid: bool
    flat: bool
    exact: bool
    inchikey: bool
    stereo_precision: float
    stereo_recall: float
    stereo_f1: float  # already gated on ``flat``
    n_gold_stereo: int
    n_pred_stereo: int

    def total(self, w: RewardWeights) -> float:
        return (
            w.flat * self.flat
            + w.stereo_f1 * self.stereo_f1
            + w.exact * self.exact
            + w.inchikey * self.inchikey
            + w.valid * self.valid
        )


_INVALID = RewardParts(False, False, False, False, 0.0, 0.0, 0.0, 0, 0)


def _n_defined(std: Std) -> int:
    atoms, bonds = _stereo_elements(std.mol)
    return len(atoms) + len(bonds)


def reward_parts(pred: str | None, gold: str | Std) -> RewardParts:
    """Score one prediction; ``gold`` may be pre-standardized to avoid repeated work."""
    g = gold if isinstance(gold, Std) else standardize(gold)
    if not g.valid:
        raise ValueError(f"gold does not standardize ({g.reason})")
    p = standardize(pred)
    if not p.valid:
        return _INVALID
    flat = flat_smiles(p) == flat_smiles(g)
    exact = p.smiles == g.smiles
    gk = standard_inchikey(g)
    ik = bool(gk) and standard_inchikey(p) == gk
    n_gold, correct = stereo_element_counts(g, p)
    n_pred = _n_defined(p) if flat else 0
    if not flat:
        prec = rec = f1 = 0.0
    elif n_gold == 0 and n_pred == 0:
        prec = rec = f1 = 1.0
    else:
        prec = correct / n_pred if n_pred else 0.0
        rec = correct / n_gold if n_gold else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return RewardParts(True, flat, exact, ik, prec, rec, f1, n_gold, n_pred)


def group_rewards(
    preds: Sequence[str | None], gold: str, weights: RewardWeights | None = None
) -> tuple[list[float], list[RewardParts]]:
    """Rewards for a sampled group that shares one gold SMILES."""
    w = weights or RewardWeights.week2()
    g = standardize(gold)
    cache: dict[str | None, RewardParts] = {}
    parts = []
    for p in preds:
        if p not in cache:
            cache[p] = reward_parts(p, g)
        parts.append(cache[p])
    return [rp.total(w) for rp in parts], parts


def make_reward_fn(
    weights: RewardWeights | None = None,
) -> Callable[[Sequence[str | None], str], list[float]]:
    """``reward_fn(preds, gold) -> rewards`` closure for ``ouroboros.train.grpo``."""
    w = weights or RewardWeights.week2()

    def reward_fn(preds: Sequence[str | None], gold: str) -> list[float]:
        return group_rewards(preds, gold, w)[0]

    return reward_fn


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for ``c`` correct out of ``n`` samples (requires ``k <= n``)."""
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def summarize_groups(
    groups: Sequence[Sequence[str | None]],
    golds: Sequence[str],
    ks: Sequence[int] = (1, 8, 16),
    weights: RewardWeights | None = None,
) -> dict:
    """pass@k for strict exact, stereo-free exact and stereo-F1 == 1, plus reward statistics.

    ``groups[i]`` holds every sample for ``golds[i]``; ``k`` larger than a group is skipped.
    ``best_of_n_reward`` is the mean over images of the highest reward in the group (the score
    of an oracle reranker that picks with the gold-aware reward).
    """
    if len(groups) != len(golds):
        raise ValueError(f"{len(groups)} groups for {len(golds)} golds")
    w = weights or RewardWeights.week2()
    per: dict[str, list[list[bool]]] = {"exact": [], "flat": [], "stereo_f1_1": []}
    rewards: list[list[float]] = []
    zero_var = 0
    for preds, gold in zip(groups, golds, strict=True):
        r, parts = group_rewards(preds, gold, w)
        rewards.append(r)
        zero_var += int(len(set(r)) <= 1)
        per["exact"].append([p.exact for p in parts])
        per["flat"].append([p.flat for p in parts])
        per["stereo_f1_1"].append([p.flat and p.stereo_f1 >= 1.0 - 1e-9 for p in parts])
    sizes = {len(g) for g in groups}
    out: dict = {
        "n_images": len(groups),
        "samples_per_image": sorted(sizes),
        "reward_weights": asdict(w),
        "mean_reward": float(np.mean([np.mean(r) for r in rewards])) if rewards else float("nan"),
        "best_of_n_reward": float(np.mean([max(r) for r in rewards])) if rewards else float("nan"),
        "zero_variance_group_rate": zero_var / len(groups) if groups else float("nan"),
    }
    for name, rows in per.items():
        for k in ks:
            vals = [pass_at_k(len(row), sum(row), k) for row in rows if len(row) >= k]
            if vals:
                out[f"{name}_pass@{k}"] = float(np.mean(vals))
    return out


__all__ = [
    "RewardParts",
    "RewardWeights",
    "group_rewards",
    "make_reward_fn",
    "pass_at_k",
    "reward_parts",
    "summarize_groups",
]
