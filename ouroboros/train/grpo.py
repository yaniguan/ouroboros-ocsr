"""Group Relative Policy Optimization (GRPO) for the OCSR decoder (#156).

One ``grpo_step``:

1. encode a batch of images and sample a group of ``group_size`` SMILES per image with the
   KV-cached sampler (``ouroboros.decode.sampling``), no gradients;
2. score each sample against the gold SMILES with ``reward_fn(preds, gold) -> rewards``
   (``ouroboros.train.grpo_reward.make_reward_fn``);
3. normalize rewards within each group to advantages ``(r - mean) / (std + eps)``;
4. recompute token log probabilities of the samples under the policy (teacher forcing, with
   gradients) and under the frozen reference checkpoint, and minimize

       -mean_t[min(rho_t A, clip(rho_t, 1 - eps, 1 + eps) A)] + beta * KL_t(policy || ref)

   where ``rho_t`` is the ratio to the sampling policy and ``KL_t`` the non-negative ``k3``
   estimator ``exp(ref - pol) - (ref - pol) - 1``; token terms are averaged per sequence;
5. optionally add ``anchor_weight`` times the supervised token cross-entropy on an anchor batch
   (synthetic images and labels) so the model keeps its supervised behaviour.

The encoder is frozen by default (``train_encoder=False``): its memory is computed once without
gradients and only the decoder is updated. Groups whose rewards are all equal carry no signal
and are reported as ``zero_variance_groups``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ouroboros.decode.sampling import sample_ids


@dataclass
class GRPOConfig:
    group_size: int = 8
    temperature: float = 0.5
    top_k: int | None = None
    top_p: float | None = None
    max_len: int | None = None
    clip_eps: float = 0.2
    kl_coef: float = 0.04
    adv_eps: float = 1e-4
    advantage_mode: str = "group_std_floor"
    adv_std_floor: float = 0.5
    anchor_weight: float = 0.1
    label_smoothing: float = 0.0
    train_encoder: bool = False
    max_grad_norm: float = 1.0


def group_advantages(
    rewards: torch.Tensor,
    eps: float = 1e-4,
    *,
    mode: str = "group_std",
    std_floor: float = 0.5,
) -> torch.Tensor:
    """[B, G] rewards -> group-normalized advantages (zero for constant groups).

    Modes:
    - group_std: (r - mean) / (std + eps)
    - group_mean: r - mean (Dr. GRPO, no std division)
    - group_std_floor: (r - mean) / clamp(std, min=std_floor) so tiny validity-only
      spreads are not amplified into unit-magnitude policy updates.
    """
    if rewards.ndim != 2:
        raise ValueError("rewards must have shape [B, G]")
    mean = rewards.mean(dim=1, keepdim=True)
    centered = rewards - mean
    if mode == "group_mean":
        return centered
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    if mode == "group_std_floor":
        return centered / torch.clamp(std, min=float(std_floor))
    if mode == "group_std":
        return centered / (std + eps)
    raise ValueError(f"unknown advantage_mode: {mode!r}")


def completion_mask(ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """1 for every sampled token up to and including the first EOS, else 0."""
    is_eos = (ids == eos_id).to(torch.long)
    before = torch.cumsum(is_eos, dim=1) - is_eos  # number of EOS strictly before t
    return (before == 0).to(torch.float32)


def token_logprobs(
    decoder,
    memory: torch.Tensor,
    ids: torch.Tensor,
    bos_id: int,
    padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Teacher-forced log p(ids[:, t] | BOS, ids[:, :t], memory) -> ``[N, T]``."""
    bos = torch.full((ids.shape[0], 1), bos_id, dtype=ids.dtype, device=ids.device)
    inp = torch.cat([bos, ids[:, :-1]], dim=1)
    logits = decoder(inp, memory, padding_mask)
    return F.log_softmax(logits.float(), dim=-1).gather(-1, ids[..., None]).squeeze(-1)


def grpo_loss(
    policy_lp: torch.Tensor,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped surrogate + k3 KL; all token tensors ``[N, T]``, ``advantages`` ``[N]``."""
    adv = advantages[:, None]
    ratio = torch.exp(policy_lp - old_lp)
    surr = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
    log_r = ref_lp - policy_lp
    kl = torch.exp(log_r) - log_r - 1.0
    per_tok = -(surr - kl_coef * kl)
    lengths = mask.sum(dim=1).clamp_min(1.0)
    loss = ((per_tok * mask).sum(dim=1) / lengths).mean()
    with torch.no_grad():
        mean_kl = ((kl * mask).sum(dim=1) / lengths).mean()
        clipped = (((ratio - 1).abs() > clip_eps).float() * mask).sum() / mask.sum().clamp_min(1)
    return loss, {"kl": float(mean_kl), "clip_frac": float(clipped)}


def frozen_reference(model: torch.nn.Module) -> torch.nn.Module:
    """Deep copy of ``model`` in eval mode with gradients disabled (the KL anchor)."""
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def grpo_step(
    policy,
    reference,
    images: torch.Tensor,
    golds: Sequence[str],
    reward_fn: Callable[[Sequence[str], str], list[float]],
    optimizer: torch.optim.Optimizer,
    cfg: GRPOConfig | None = None,
    *,
    anchor: tuple[torch.Tensor, torch.Tensor] | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """One sample -> score -> update step; returns scalar statistics."""
    cfg = cfg or GRPOConfig()
    if len(golds) != images.shape[0]:
        raise ValueError(f"{images.shape[0]} images for {len(golds)} golds")
    tok = policy.tokenizer
    g = cfg.group_size
    policy.eval()  # no dropout while sampling or scoring: the ratio stays exactly 1 on-policy
    with torch.no_grad():
        enc = policy.encode(images)
        ids, old_sum, _ = sample_ids(
            policy.decoder,
            enc.tokens,
            tok.bos_id,
            tok.eos_id,
            num_samples=g,
            temperature=cfg.temperature,
            top_k=cfg.top_k,
            top_p=cfg.top_p,
            max_len=cfg.max_len,
            padding_mask=enc.padding_mask,
            generator=generator,
        )
    preds = [tok.decode(row) for row in ids.tolist()]
    rewards = torch.tensor(
        [reward_fn(preds[i * g : (i + 1) * g], gold) for i, gold in enumerate(golds)],
        dtype=torch.float32,
        device=ids.device,
    )
    adv = group_advantages(
        rewards,
        cfg.adv_eps,
        mode=cfg.advantage_mode,
        std_floor=cfg.adv_std_floor,
    ).reshape(-1)
    mask = completion_mask(ids, tok.eos_id)

    def _memory(model, train: bool):
        with torch.set_grad_enabled(train):
            e = model.encode(images)
        mem = e.tokens.repeat_interleave(g, dim=0)
        pm = None if e.padding_mask is None else e.padding_mask.repeat_interleave(g, dim=0)
        return mem, pm

    with torch.no_grad():
        ref_mem, ref_pm = _memory(reference, False)
        ref_lp = token_logprobs(reference.decoder, ref_mem, ids, tok.bos_id, ref_pm)
    mem, pm = _memory(policy, cfg.train_encoder)
    pol_lp = token_logprobs(policy.decoder, mem, ids, tok.bos_id, pm)
    old_lp = pol_lp.detach()  # one update per sampling round: the sampler is the policy
    loss, stats = grpo_loss(
        pol_lp, old_lp, ref_lp, adv, mask, clip_eps=cfg.clip_eps, kl_coef=cfg.kl_coef
    )
    anchor_loss = torch.zeros(())
    if anchor is not None and cfg.anchor_weight > 0:
        a_img, a_ids = anchor
        anchor_loss = policy.loss(a_img, a_ids, label_smoothing=cfg.label_smoothing)
        loss = loss + cfg.anchor_weight * anchor_loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    params = [p for p in policy.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
    optimizer.step()
    zero_var = float((rewards.std(dim=1, unbiased=False) == 0).float().sum())
    return {
        "loss": float(loss.detach()),
        "anchor_loss": float(anchor_loss.detach()),
        "reward_mean": float(rewards.mean()),
        "reward_max_mean": float(rewards.max(dim=1).values.mean()),
        "zero_variance_groups": zero_var,
        "sample_logprob_mean": float(old_sum.mean()),
        "grad_norm": float(grad_norm),
        **stats,
    }


def decoder_parameters(model, train_encoder: bool = False) -> list[torch.nn.Parameter]:
    """Parameters GRPO updates: the decoder, plus the encoder only if ``train_encoder``."""
    for p in model.encoder.parameters():
        p.requires_grad_(train_encoder)
    params = list(model.decoder.parameters())
    if train_encoder:
        params += list(model.encoder.parameters())
    return params


__all__ = [
    "GRPOConfig",
    "completion_mask",
    "decoder_parameters",
    "frozen_reference",
    "group_advantages",
    "grpo_loss",
    "grpo_step",
    "token_logprobs",
]
