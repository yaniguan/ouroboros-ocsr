"""Shared autoregressive SMILES decoder (identical for every experimental arm — constraint 4).

Pre-LN Transformer decoder: causal self-attention over SMILES tokens (learned 1D positions of
the *sequence*, unrelated to image geometry) and cross-attention to the encoder's memory tokens.
Cross-attention adds NO positional information to the memory: it treats the memory as a set, so
the decoder's output is invariant to any permutation of the memory tokens. Hence, if an encoder
emits a rotation-invariant token *set*, the whole model is rotation invariant; if it emits
position-dependent tokens (baseline), it is not.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class DecoderConfig:
    vocab_size: int
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_len: int = 128


class _Attention(nn.Module):
    def __init__(self, d: int, h: int, dropout: float):
        super().__init__()
        self.h = h
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.dropout = dropout

    def project_kv(self, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, M, D = mem.shape
        k, v = self.kv(mem).view(B, M, 2, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, x, mem, mask=None, causal=False, cache=None, cross_kv=None):
        B, T, D = x.shape
        q = self.q(x).view(B, T, self.h, D // self.h).transpose(1, 2)
        if cross_kv is not None:
            k, v = cross_kv
        else:
            k, v = self.project_kv(mem)
        if cache is not None:  # incremental self-attention: append new keys/values
            if "max_len" in cache:
                pos = cache.get("pos", 0)
                if "k" not in cache:
                    max_steps = cache["max_len"]
                    cache["k"] = torch.empty(
                        (B, self.h, max_steps, k.shape[-1]), dtype=k.dtype, device=k.device
                    )
                    cache["v"] = torch.empty(
                        (B, self.h, max_steps, v.shape[-1]), dtype=v.dtype, device=v.device
                    )
                end = pos + k.shape[2]
                cache["k"][:, :, pos:end] = k
                cache["v"][:, :, pos:end] = v
                cache["pos"] = end
                k = cache["k"][:, :, :end]
                v = cache["v"][:, :, :end]
            else:
                if "k" in cache:
                    k = torch.cat([cache["k"], k], dim=2)
                    v = torch.cat([cache["v"], v], dim=2)
                cache["k"], cache["v"] = k, v
            causal = False  # the single new query may attend to all cached positions
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=causal,
        )
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class DecoderLayer(nn.Module):
    def __init__(self, c: DecoderConfig):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = (nn.LayerNorm(c.d_model) for _ in range(3))
        self.self_attn = _Attention(c.d_model, c.n_heads, c.dropout)
        self.cross_attn = _Attention(c.d_model, c.n_heads, c.dropout)
        self.ff = nn.Sequential(
            nn.Linear(c.d_model, c.d_ff),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.d_ff, c.d_model),
        )
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, mem, mem_mask=None, cache=None, cross_kv=None):
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, causal=True, cache=cache))
        h = self.ln2(x)
        x = x + self.drop(self.cross_attn(h, mem, mask=mem_mask, cross_kv=cross_kv))
        return x + self.drop(self.ff(self.ln3(x)))


class SmilesDecoder(nn.Module):
    def __init__(self, c: DecoderConfig):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab_size, c.d_model)
        self.pos = nn.Embedding(c.max_len, c.d_model)  # 1D sequence positions only
        self.layers = nn.ModuleList(DecoderLayer(c) for _ in range(c.n_layers))
        self.ln = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.drop = nn.Dropout(c.dropout)
        nn.init.normal_(self.tok.weight, std=0.02)  # tied with the output head: keep logits O(1)
        nn.init.normal_(self.pos.weight, std=0.02)

    def extend_max_len(self, new_max_len: int) -> None:
        """Grow learned 1D sequence positions to ``new_max_len`` while preserving ``0..old-1``."""
        if new_max_len < self.c.max_len:
            raise ValueError(f"new_max_len={new_max_len} < current max_len={self.c.max_len}")
        if new_max_len == self.c.max_len:
            return
        old_w = self.pos.weight.data
        old_len, d_model = old_w.shape
        new_emb = nn.Embedding(new_max_len, d_model, device=old_w.device, dtype=old_w.dtype)
        with torch.no_grad():
            nn.init.normal_(new_emb.weight, std=0.02)
            new_emb.weight[:old_len].copy_(old_w)
        self.pos = new_emb
        self.c.max_len = new_max_len

    @staticmethod
    def _mem_mask(padding_mask: torch.Tensor | None, dtype) -> torch.Tensor | None:
        """[B, M] bool (True = pad) -> additive mask broadcastable to [B, H, T, M]."""
        if padding_mask is None:
            return None
        m = torch.zeros(padding_mask.shape, dtype=dtype, device=padding_mask.device)
        return m.masked_fill(padding_mask, float("-inf"))[:, None, None, :]

    def forward_with_hidden(
        self, ids: torch.Tensor, memory: torch.Tensor, padding_mask=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher forcing returning ``(vocab_logits [B, T, V], pre_head_hidden [B, T, D])``."""
        T = ids.shape[1]
        if T > self.c.max_len:
            raise ValueError(f"sequence length {T} > max_len {self.c.max_len}")
        pos = torch.arange(T, device=ids.device)
        x = self.drop(self.tok(ids) + self.pos(pos)[None])
        mask = self._mem_mask(padding_mask, x.dtype)
        for layer in self.layers:
            x = layer(x, memory, mask)
        h = self.ln(x)
        return self.head(h), h

    def forward(self, ids: torch.Tensor, memory: torch.Tensor, padding_mask=None) -> torch.Tensor:
        """Teacher forcing: ids [B, T] -> logits [B, T, V]."""
        return self.forward_with_hidden(ids, memory, padding_mask)[0]

    def _precompute_cross_kv(
        self, memory: torch.Tensor, repeat: int = 1
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Project static encoder memory K/V once per layer before autoregressive decoding."""
        out = []
        for layer in self.layers:
            k, v = layer.cross_attn.project_kv(memory)
            if repeat > 1:
                k = k.repeat_interleave(repeat, dim=0)
                v = v.repeat_interleave(repeat, dim=0)
            out.append((k, v))
        return out

    @torch.no_grad()
    def greedy(
        self,
        memory: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int | None = None,
        padding_mask=None,
        *,
        return_logprob: bool = False,
        return_hidden: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """Greedy decoding with static self-attention KV buffers and cached cross-attention K/V.
        Returns ids [B, L] (no BOS), plus optional ``(sum_logprob, n_tokens)`` and ``hidden``."""
        B = memory.shape[0]
        if max_len is not None and max_len < 2:
            raise ValueError(f"max_len must be >= 2, got {max_len}")
        max_len = min(self.c.max_len if max_len is None else max_len, self.c.max_len)
        max_steps = max(max_len - 1, 1)
        caches = [{"max_len": max_steps} for _ in self.layers]
        cross_kvs = self._precompute_cross_kv(memory)
        mask = self._mem_mask(padding_mask, memory.dtype)
        cur = torch.full((B, 1), bos_id, dtype=torch.long, device=memory.device)
        out = []
        h_steps = []
        done = torch.zeros(B, dtype=torch.bool, device=memory.device)
        sum_lp = torch.zeros(B, dtype=torch.float32, device=memory.device)
        n_tok = torch.zeros(B, dtype=torch.long, device=memory.device)
        for t in range(max_len - 1):
            x = self.tok(cur) + self.pos.weight[t][None, None]
            for layer, cache, cross_kv in zip(self.layers, caches, cross_kvs, strict=True):
                x = layer(x, memory, mask, cache=cache, cross_kv=cross_kv)
            h_last = self.ln(x)[:, -1]
            if return_hidden:
                h_steps.append(h_last)
            logits = self.head(h_last)
            if return_logprob:
                logp = F.log_softmax(logits.float(), dim=-1)
                step_lp, nxt = logp.max(dim=-1)
                active = ~done
                sum_lp = sum_lp + torch.where(active, step_lp, torch.zeros_like(step_lp))
                n_tok = n_tok + active.to(torch.long)
            else:
                nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            out.append(nxt)
            done |= nxt == eos_id
            if bool(done.all()):
                break
            cur = nxt[:, None]
        ids = torch.stack(out, dim=1)
        if return_logprob and return_hidden:
            return ids, sum_lp, n_tok, torch.stack(h_steps, dim=1)
        if return_logprob:
            return ids, sum_lp, n_tok
        if return_hidden:
            return ids, torch.stack(h_steps, dim=1)
        return ids

    @torch.no_grad()
    def beam(
        self,
        memory: torch.Tensor,
        bos_id: int,
        eos_id: int,
        beam_size: int = 5,
        max_len: int | None = None,
        padding_mask=None,
        length_penalty: float = 1.0,
    ) -> list[list[tuple[list[int], float]]]:
        """Beam search with the same KV cache as ``greedy``.

        Returns, per batch element, up to ``beam_size`` hypotheses ``(token_ids, sum_logprob)``
        (ids without BOS/EOS), best first by ``sum_logprob / len ** length_penalty`` where
        ``len`` counts the EOS. An element stops once ``beam_size`` hypotheses have finished
        (an EOS counts only if it ranks within the top ``beam_size`` candidates of its step);
        at ``max_len`` the still-alive beams are returned unfinished (``len`` = their length).
        ``beam_size=1`` reproduces ``greedy`` token for token.
        """
        B, K = memory.shape[0], beam_size
        if K < 1:
            raise ValueError(f"beam_size must be >= 1, got {K}")
        if max_len is not None and max_len < 2:
            raise ValueError(f"max_len must be >= 2, got {max_len}")
        max_len = min(self.c.max_len if max_len is None else max_len, self.c.max_len)
        max_steps = max(max_len - 1, 1)
        dev = memory.device
        cross_kvs = self._precompute_cross_kv(memory, repeat=K)
        if padding_mask is not None:
            padding_mask = padding_mask.repeat_interleave(K, dim=0)
        mask = self._mem_mask(padding_mask, memory.dtype)
        caches = [{"max_len": max_steps} for _ in self.layers]
        cur = torch.full((B * K, 1), bos_id, dtype=torch.long, device=dev)
        # only beam 0 is live at the start, so the first step expands a single BOS per element
        scores = torch.full((B, K), float("-inf"), device=dev)
        scores[:, 0] = 0.0
        hyps: list[list[int]] = [[] for _ in range(B * K)]
        finished: list[list[tuple[list[int], float]]] = [[] for _ in range(B)]
        done = [False] * B

        def norm(h: tuple[list[int], float], n_eos: int) -> float:
            return h[1] / max(len(h[0]) + n_eos, 1) ** length_penalty

        for t in range(max_len - 1):
            x = self.tok(cur) + self.pos.weight[t][None, None]
            for layer, cache, cross_kv in zip(self.layers, caches, cross_kvs, strict=True):
                x = layer(x, None, mask, cache=cache, cross_kv=cross_kv)
            logp = F.log_softmax(self.head(self.ln(x))[:, -1].float(), dim=-1)
            V = logp.shape[-1]
            cand = (scores.reshape(B * K, 1) + logp).reshape(B, K * V)
            # each beam yields at most one EOS, so 2K candidates always leave K to continue
            top_s, top_i = cand.topk(min(2 * K, K * V), dim=-1)
            top_s, top_i = top_s.tolist(), top_i.tolist()
            src = list(range(B * K))  # rows of done elements just keep their own state
            nxt = [eos_id] * (B * K)
            new_scores = torch.full((B, K), float("-inf"))
            new_hyps = list(hyps)
            for b in range(B):
                if done[b]:
                    continue
                n_alive = 0
                for rank, (s, i) in enumerate(zip(top_s[b], top_i[b], strict=True)):
                    k, tok = divmod(i, V)
                    row = b * K + k
                    if tok == eos_id:
                        if rank < K and s != float("-inf"):
                            finished[b].append((hyps[row], s))
                        continue
                    if n_alive < K:
                        dst = b * K + n_alive
                        src[dst], nxt[dst] = row, tok
                        new_hyps[dst] = hyps[row] + [tok]
                        new_scores[b, n_alive] = s
                        n_alive += 1
                if len(finished[b]) >= K:
                    done[b] = True
            if all(done):
                break
            hyps = new_hyps
            scores = new_scores.to(dev)
            idx = torch.tensor(src, dtype=torch.long, device=dev)
            for cache in caches:  # reorder active prefix to follow its surviving beam
                pos = cache.get("pos", 0)
                if pos > 0:
                    cache["k"][:, :, :pos] = cache["k"][:, :, :pos].index_select(0, idx)
                    cache["v"][:, :, :pos] = cache["v"][:, :, :pos].index_select(0, idx)
            cur = torch.tensor(nxt, dtype=torch.long, device=dev)[:, None]
        results = []
        for b in range(B):
            ranked = [(h, norm(h, 1)) for h in finished[b]]
            if not done[b]:  # max_len reached: keep the unfinished beams as well
                ranked += [
                    ((hyps[b * K + k], s), norm((hyps[b * K + k], s), 0))
                    for k, s in enumerate(scores[b].tolist())
                    if s != float("-inf")
                ]
            ranked.sort(key=lambda r: r[1], reverse=True)
            results.append([h for h, _ in ranked[:K]])
        return results

    @torch.no_grad()
    def score(
        self,
        ids: torch.Tensor,
        memory: torch.Tensor,
        padding_mask=None,
        pad_id: int | None = None,
    ) -> torch.Tensor:
        """Teacher-forced sum log probability of ``ids`` [B, T] (BOS first, EOS included).

        Target positions equal to ``pad_id`` are ignored, so right-padded batches work. -> [B]
        """
        logp = F.log_softmax(self(ids[:, :-1], memory, padding_mask).float(), dim=-1)
        tgt = ids[:, 1:]
        tok = logp.gather(-1, tgt[..., None]).squeeze(-1)
        if pad_id is not None:
            tok = tok.masked_fill(tgt == pad_id, 0.0)
        return tok.sum(-1)
