"""Temperature sampling on the KV-cached SMILES decoder (groups for pass@k and GRPO, #156).

    from ouroboros.decode.sampling import sample_smiles
    groups = sample_smiles(model, images, num_samples=8, temperature=1.0, seed=0)
    # groups[i] = 8 SampledSequence(smiles, ids, sum_logprob, n_tokens) for image i

Every image is decoded ``num_samples`` times in one batch: the encoder runs once, its memory is
repeated per sample, and the decoder reuses ``DecoderKVCache`` exactly like greedy decoding.
``temperature=0`` falls back to argmax, so ``sample_smiles(..., temperature=0)`` reproduces
``model.generate`` without stereo alignment. ``sum_logprob`` is the log probability of the
sampled tokens under the *untempered* model distribution (EOS included), which is what a
policy-gradient ratio or a KL penalty needs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SampledSequence:
    smiles: str
    ids: tuple[int, ...]  # sampled tokens without BOS, EOS included when produced
    sum_logprob: float
    n_tokens: int


def _filter_logits(logits: torch.Tensor, top_k: int | None, top_p: float | None) -> torch.Tensor:
    if top_k is not None and 0 < top_k < logits.shape[-1]:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        cum = sorted_logits.softmax(-1).cumsum(-1)
        drop = cum - sorted_logits.softmax(-1) > top_p  # keep the token that crosses top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return logits


@torch.no_grad()
def sample_ids(
    decoder,
    memory: torch.Tensor,
    bos_id: int,
    eos_id: int,
    *,
    num_samples: int = 1,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    max_len: int | None = None,
    padding_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample ``num_samples`` sequences per memory row with the KV cache.

    Returns ``(ids [B * num_samples, L], sum_logprob [B * num_samples], n_tokens [...])``.
    Rows are grouped per image: rows ``i * num_samples ... (i + 1) * num_samples - 1`` belong to
    ``memory[i]``. Finished rows are padded with ``eos_id``.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be >= 1")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if max_len is not None and max_len < 2:
        raise ValueError(f"max_len must be >= 2, got {max_len}")
    if num_samples > 1:
        memory = memory.repeat_interleave(num_samples, dim=0)
        if padding_mask is not None:
            padding_mask = padding_mask.repeat_interleave(num_samples, dim=0)
    n = memory.shape[0]
    dev = memory.device
    max_len = min(decoder.c.max_len if max_len is None else max_len, decoder.c.max_len)
    max_steps = max(max_len - 1, 1)
    cache = decoder.init_kv_cache(memory, max_steps=max_steps, padding_mask=padding_mask)
    cur = torch.full((n, 1), bos_id, dtype=torch.long, device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    sum_lp = torch.zeros(n, dtype=torch.float32, device=dev)
    n_tok = torch.zeros(n, dtype=torch.long, device=dev)
    out: list[torch.Tensor] = []
    for t in range(max_steps):
        logits, _ = decoder.step_with_cache(cur, t, cache, record_hidden=False)
        logits = logits.float()
        logp = F.log_softmax(logits, dim=-1)
        if temperature == 0:
            nxt = logits.argmax(-1)
        else:
            probs = _filter_logits(logits / temperature, top_k, top_p).softmax(-1)
            nxt = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
        active = ~done
        step_lp = logp.gather(-1, nxt[:, None]).squeeze(-1)
        sum_lp = sum_lp + torch.where(active, step_lp, torch.zeros_like(step_lp))
        n_tok = n_tok + active.to(torch.long)
        out.append(nxt)
        done |= nxt == eos_id
        if bool(done.all()):
            break
        cur = nxt[:, None]
    return torch.stack(out, dim=1), sum_lp, n_tok


def _trim(row: list[int], eos_id: int) -> tuple[int, ...]:
    return tuple(row[: row.index(eos_id) + 1]) if eos_id in row else tuple(row)


@torch.no_grad()
def sample_smiles(
    model,
    images: torch.Tensor,
    *,
    num_samples: int = 8,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    max_len: int | None = None,
    seed: int | None = None,
) -> list[list[SampledSequence]]:
    """Encode ``images`` once and return ``num_samples`` sampled SMILES per image."""
    enc = model.encode(images)
    gen = None
    if seed is not None:
        gen = torch.Generator(device=enc.tokens.device)
        gen.manual_seed(int(seed))
    tok = model.tokenizer
    ids, sum_lp, n_tok = sample_ids(
        model.decoder,
        enc.tokens,
        tok.bos_id,
        tok.eos_id,
        num_samples=num_samples,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_len=max_len,
        padding_mask=enc.padding_mask,
        generator=gen,
    )
    rows = ids.tolist()
    flat = [
        SampledSequence(
            smiles=tok.decode(row),
            ids=_trim(row, tok.eos_id),
            sum_logprob=float(lp),
            n_tokens=int(nt),
        )
        for row, lp, nt in zip(rows, sum_lp.tolist(), n_tok.tolist(), strict=True)
    ]
    return [flat[i : i + num_samples] for i in range(0, len(flat), num_samples)]


__all__ = ["SampledSequence", "sample_ids", "sample_smiles"]
