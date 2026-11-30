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


class DecoderKVCache:
    """Incremental causal self-attention + static per-image cross-attention KV cache.

    * ``cross_kv`` holds ``(K_cross, V_cross)`` of shape ``[B, n_heads, M, head_dim]`` projected
      **once per image** prior to token step ``0``. During ``beam_size = K`` decoding, ``B * K``
      active beam queries share the ``B`` static cross-attention KV tensors via grouped reshape
      without ``repeat_interleave`` copies.
    * ``self_k`` / ``self_v`` hold preallocated static self-attention prefix buffers
      ``[N_active, n_heads, max_steps, head_dim]`` updated incrementally one token step at a time.
    * ``hidden_steps`` optionally tracks post-LayerNorm decoder hidden states ``[N_active,
      max_steps, d_model]`` along surviving beams so downstream heads (``TokenAtomCIPHead``) can
      read step-wise features directly without re-running teacher-forced ``forward_with_hidden``.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        max_steps: int,
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]],
        mem_mask: torch.Tensor | None = None,
        track_hidden: bool = False,
    ) -> None:
        self.batch_size = int(batch_size)
        self.max_steps = max(int(max_steps), 1)
        self.n_layers = len(cross_kv)
        self.cross_kv = cross_kv
        self.mem_mask = mem_mask
        self.track_hidden = bool(track_hidden)
        self.self_k: list[torch.Tensor | None] = [None] * self.n_layers
        self.self_v: list[torch.Tensor | None] = [None] * self.n_layers
        self._layer_pos: list[int] = [0] * self.n_layers
        self.hidden_steps: torch.Tensor | None = None
        self._hidden_pos: int = 0

    @property
    def seq_len(self) -> int:
        return self._layer_pos[0] if self._layer_pos else 0

    def append_self_kv(
        self, layer_idx: int, k_step: torch.Tensor, v_step: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append ``k_step, v_step`` ``[N, H, S, Dh]`` at ``layer_idx`` and return full prefix."""
        pos = self._layer_pos[layer_idx]
        step_len = k_step.shape[2]
        end = pos + step_len
        buf_k = self.self_k[layer_idx]
        buf_v = self.self_v[layer_idx]
        if buf_k is None or buf_v is None:
            alloc_steps = max(self.max_steps, end)
            buf_k = torch.empty(
                (k_step.shape[0], k_step.shape[1], alloc_steps, k_step.shape[3]),
                dtype=k_step.dtype,
                device=k_step.device,
            )
            buf_v = torch.empty(
                (v_step.shape[0], v_step.shape[1], alloc_steps, v_step.shape[3]),
                dtype=v_step.dtype,
                device=v_step.device,
            )
            self.self_k[layer_idx] = buf_k
            self.self_v[layer_idx] = buf_v
        elif end > buf_k.shape[2]:
            new_cap = max(end, buf_k.shape[2] * 2)
            grown_k = torch.empty(
                (buf_k.shape[0], buf_k.shape[1], new_cap, buf_k.shape[3]),
                dtype=buf_k.dtype,
                device=buf_k.device,
            )
            grown_v = torch.empty(
                (buf_v.shape[0], buf_v.shape[1], new_cap, buf_v.shape[3]),
                dtype=buf_v.dtype,
                device=buf_v.device,
            )
            grown_k[:, :, :pos].copy_(buf_k[:, :, :pos])
            grown_v[:, :, :pos].copy_(buf_v[:, :, :pos])
            buf_k, buf_v = grown_k, grown_v
            self.self_k[layer_idx] = buf_k
            self.self_v[layer_idx] = buf_v

        buf_k[:, :, pos:end] = k_step
        buf_v[:, :, pos:end] = v_step
        self._layer_pos[layer_idx] = end
        return buf_k[:, :, :end], buf_v[:, :, :end]

    def append_hidden(self, h_step: torch.Tensor) -> None:
        """Record post-LN step hidden state ``h_step`` (``[N, D]`` or ``[N, S, D]``)."""
        if not self.track_hidden:
            return
        if h_step.ndim == 2:
            h_step = h_step[:, None, :]
        pos = self._hidden_pos
        end = pos + h_step.shape[1]
        if self.hidden_steps is None:
            alloc_steps = max(self.max_steps, end)
            self.hidden_steps = torch.empty(
                (h_step.shape[0], alloc_steps, h_step.shape[2]),
                dtype=h_step.dtype,
                device=h_step.device,
            )
        elif end > self.hidden_steps.shape[1]:
            new_cap = max(end, self.hidden_steps.shape[1] * 2)
            grown = torch.empty(
                (self.hidden_steps.shape[0], new_cap, self.hidden_steps.shape[2]),
                dtype=self.hidden_steps.dtype,
                device=self.hidden_steps.device,
            )
            grown[:, :pos].copy_(self.hidden_steps[:, :pos])
            self.hidden_steps = grown
        self.hidden_steps[:, pos:end] = h_step
        self._hidden_pos = end

    def reorder_beams(self, beam_indices: torch.Tensor) -> None:
        """Reorder (or expand from step 0) cached self-attention KV and tracked hidden states."""
        n_new = int(beam_indices.shape[0])
        for layer_idx in range(self.n_layers):
            pos = self._layer_pos[layer_idx]
            buf_k = self.self_k[layer_idx]
            buf_v = self.self_v[layer_idx]
            if pos <= 0 or buf_k is None or buf_v is None:
                continue
            if buf_k.shape[0] == n_new:
                buf_k[:, :, :pos] = buf_k[:, :, :pos].index_select(0, beam_indices)
                buf_v[:, :, :pos] = buf_v[:, :, :pos].index_select(0, beam_indices)
            else:
                new_k = torch.empty(
                    (n_new, buf_k.shape[1], buf_k.shape[2], buf_k.shape[3]),
                    dtype=buf_k.dtype,
                    device=buf_k.device,
                )
                new_v = torch.empty(
                    (n_new, buf_v.shape[1], buf_v.shape[2], buf_v.shape[3]),
                    dtype=buf_v.dtype,
                    device=buf_v.device,
                )
                new_k[:, :, :pos] = buf_k[:, :, :pos].index_select(0, beam_indices)
                new_v[:, :, :pos] = buf_v[:, :, :pos].index_select(0, beam_indices)
                self.self_k[layer_idx] = new_k
                self.self_v[layer_idx] = new_v

        if self.track_hidden and self.hidden_steps is not None and self._hidden_pos > 0:
            h_pos = self._hidden_pos
            h_buf = self.hidden_steps
            if h_buf.shape[0] == n_new:
                h_buf[:, :h_pos] = h_buf[:, :h_pos].index_select(0, beam_indices)
            else:
                new_h = torch.empty(
                    (n_new, h_buf.shape[1], h_buf.shape[2]),
                    dtype=h_buf.dtype,
                    device=h_buf.device,
                )
                new_h[:, :h_pos] = h_buf[:, :h_pos].index_select(0, beam_indices)
                self.hidden_steps = new_h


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

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor | None,
        mask: torch.Tensor | None = None,
        causal: bool = False,
        cache: DecoderKVCache | dict | None = None,
        cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        B, T, D = x.shape
        dh = D // self.h
        drop_p = self.dropout if self.training else 0.0

        if cross_kv is not None:
            k, v = cross_kv
            b_mem = k.shape[0]
            if B != b_mem:
                # Grouped beam cross-attention: B = b_mem * K beams share b_mem static image K/V
                k_grp = B // b_mem
                q_grp = self.q(x).view(b_mem, k_grp * T, self.h, dh).transpose(1, 2)
                mask_grp = mask if (mask is None or mask.shape[0] == b_mem) else mask[::k_grp]
                y_grp = F.scaled_dot_product_attention(
                    q_grp,
                    k,
                    v,
                    attn_mask=mask_grp,
                    dropout_p=drop_p,
                    is_causal=False,
                )
                return self.o(y_grp.transpose(1, 2).reshape(B, T, D))
        else:
            assert mem is not None
            k, v = self.project_kv(mem)

        q = self.q(x).view(B, T, self.h, dh).transpose(1, 2)
        if cache is not None:  # incremental self-attention: append new keys/values
            if isinstance(cache, DecoderKVCache):
                k, v = cache.append_self_kv(layer_idx, k, v)
            elif "max_len" in cache:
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
            causal = False  # single-step incremental query attends to all cached prefix positions

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=drop_p,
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

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor | None,
        mem_mask: torch.Tensor | None = None,
        cache: DecoderKVCache | dict | None = None,
        cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        if isinstance(cache, DecoderKVCache):
            if cross_kv is None:
                cross_kv = cache.cross_kv[layer_idx]
            if mem_mask is None:
                mem_mask = cache.mem_mask
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, causal=True, cache=cache, layer_idx=layer_idx))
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

    def init_kv_cache(
        self,
        memory: torch.Tensor,
        *,
        max_steps: int | None = None,
        padding_mask: torch.Tensor | None = None,
        track_hidden: bool = False,
    ) -> DecoderKVCache:
        """Create a ``DecoderKVCache`` with static ``(K_cross, V_cross)`` projected once/image."""
        steps = max((self.c.max_len - 1) if max_steps is None else int(max_steps), 1)
        cross_kv = self._precompute_cross_kv(memory, repeat=1)
        mask_dtype = cross_kv[0][0].dtype if cross_kv else memory.dtype
        mem_mask = self._mem_mask(padding_mask, mask_dtype)
        return DecoderKVCache(
            batch_size=memory.shape[0],
            max_steps=steps,
            cross_kv=cross_kv,
            mem_mask=mem_mask,
            track_hidden=track_hidden,
        )

    def step_with_cache(
        self,
        cur: torch.Tensor,
        step_idx: int,
        kv_cache: DecoderKVCache,
        *,
        record_hidden: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one incremental decode step ``step_idx`` -> ``(logits [N, V], h_last [N, D])``."""
        x = self.tok(cur) + self.pos.weight[step_idx][None, None]
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x, None, cache=kv_cache, layer_idx=layer_idx)
        h_last = self.ln(x)[:, -1]
        if record_hidden and kv_cache.track_hidden:
            kv_cache.append_hidden(h_last)
        return self.head(h_last), h_last

    @torch.no_grad()
    def greedy(
        self,
        memory: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int | None = None,
        padding_mask=None,
        *,
        use_kv_cache: bool = True,
        return_logprob: bool = False,
        return_hidden: bool = False,
        return_step_logits: bool = False,
    ):
        """Greedy decoding with ``DecoderKVCache`` (or full-prefix recomputation if disabled).

        Returns ``ids [B, L]`` (no BOS), plus optional ``(sum_logprob, n_tokens)``, ``hidden``,
        and ``step_logits`` when requested.
        """
        B = memory.shape[0]
        if max_len is not None and max_len < 2:
            raise ValueError(f"max_len must be >= 2, got {max_len}")
        max_len = min(self.c.max_len if max_len is None else max_len, self.c.max_len)
        max_steps = max(max_len - 1, 1)
        dev = memory.device

        kv_cache = (
            self.init_kv_cache(memory, max_steps=max_steps, padding_mask=padding_mask)
            if use_kv_cache
            else None
        )
        cur = torch.full((B, 1), bos_id, dtype=torch.long, device=dev)
        prefix = cur if not use_kv_cache else None
        out: list[torch.Tensor] = []
        h_steps: list[torch.Tensor] = []
        logit_steps: list[torch.Tensor] = []
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        sum_lp = torch.zeros(B, dtype=torch.float32, device=dev)
        n_tok = torch.zeros(B, dtype=torch.long, device=dev)

        for t in range(max_steps):
            if kv_cache is not None:
                logits, h_last = self.step_with_cache(cur, t, kv_cache, record_hidden=False)
            else:
                assert prefix is not None
                logits_all, h_all = self.forward_with_hidden(prefix, memory, padding_mask)
                logits = logits_all[:, -1]
                h_last = h_all[:, -1]

            if return_hidden:
                h_steps.append(h_last)
            if return_step_logits:
                logit_steps.append(logits)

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
            if prefix is not None:
                prefix = torch.cat([prefix, cur], dim=1)

        ids = torch.stack(out, dim=1)
        extras: list[torch.Tensor] = []
        if return_logprob:
            extras.extend([sum_lp, n_tok])
        if return_hidden:
            extras.append(torch.stack(h_steps, dim=1))
        if return_step_logits:
            extras.append(torch.stack(logit_steps, dim=1))
        if not extras:
            return ids
        return (ids, *extras)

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
        *,
        use_kv_cache: bool = True,
        return_hidden: bool = False,
    ) -> (
        list[list[tuple[list[int], float]]]
        | tuple[list[list[tuple[list[int], float]]], list[list[torch.Tensor]]]
    ):
        """Beam search with ``DecoderKVCache`` (or full-prefix recomputation when disabled).

        Returns, per batch element, up to ``beam_size`` hypotheses ``(token_ids, sum_logprob)``
        (ids without BOS/EOS), best first by ``sum_logprob / len ** length_penalty`` where
        ``len`` counts the EOS. An element stops once ``beam_size`` hypotheses have finished
        (an EOS counts only if it ranks within the top ``beam_size`` candidates of its step);
        at ``max_len`` the still-alive beams are returned unfinished (``len`` = their length).
        ``beam_size=1`` reproduces ``greedy`` token for token.

        When ``return_hidden=True``, also returns aligned per-hypothesis ``[L_hyp, d_model]``
        decoder hidden states (matching teacher-forced ``[BOS, *token_ids]`` step-for-step).
        """
        B, K = memory.shape[0], beam_size
        if K < 1:
            raise ValueError(f"beam_size must be >= 1, got {K}")
        if max_len is not None and max_len < 2:
            raise ValueError(f"max_len must be >= 2, got {max_len}")
        max_len = min(self.c.max_len if max_len is None else max_len, self.c.max_len)
        max_steps = max(max_len - 1, 1)
        dev = memory.device

        kv_cache = (
            self.init_kv_cache(
                memory,
                max_steps=max_steps,
                padding_mask=padding_mask,
                track_hidden=return_hidden,
            )
            if use_kv_cache
            else None
        )
        mem_rep = memory.repeat_interleave(K, dim=0) if not use_kv_cache else None
        pad_rep = (
            padding_mask.repeat_interleave(K, dim=0)
            if (not use_kv_cache and padding_mask is not None)
            else None
        )

        # Step 0 runs once per image [B, 1] instead of redundant [B * K, 1]
        cur = torch.full((B, 1), bos_id, dtype=torch.long, device=dev)
        prefix = cur if not use_kv_cache else None
        scores = torch.full((B, K), float("-inf"), device=dev)
        scores[:, 0] = 0.0

        tok_buf = torch.empty((B * K, max_steps), dtype=torch.long, device=dev)
        finished: list[list[tuple[list[int], float, torch.Tensor | None]]] = [
            [] for _ in range(B)
        ]
        done = [False] * B
        any_done = False
        b_offsets = torch.arange(B, dtype=torch.long, device=dev)[:, None] * K

        def norm(ids_len: int, lp_sum: float, n_eos: int) -> float:
            return lp_sum / max(ids_len + n_eos, 1) ** length_penalty

        last_step = -1
        for t in range(max_steps):
            last_step = t
            if kv_cache is not None:
                # Defer recording h_last until after EOS check so finished beams capture h_t
                logits_t, h_last = self.step_with_cache(cur, t, kv_cache, record_hidden=False)
            else:
                assert prefix is not None
                if t == 0:
                    logits_all, h_all = self.forward_with_hidden(prefix, memory, padding_mask)
                else:
                    assert mem_rep is not None
                    logits_all, h_all = self.forward_with_hidden(prefix, mem_rep, pad_rep)
                logits_t = logits_all[:, -1]
                h_last = h_all[:, -1]

            logp = F.log_softmax(logits_t.float(), dim=-1)
            V = logp.shape[-1]

            if t == 0:
                # Expand directly from [B, V] without B*K duplicate BOS compute
                k_top = min(2 * K, V)
                top_s, top_i = logp.topk(k_top, dim=-1)
                fast_ok = K <= V and not bool(
                    ((top_i[:, :K] == eos_id) | torch.isneginf(top_s[:, :K])).any()
                )
                if fast_ok:
                    scores = top_s[:, :K]
                    idx = torch.arange(B, dtype=torch.long, device=dev).repeat_interleave(K)
                    nxt_t = top_i[:, :K].reshape(B * K)
                    tok_buf[:, 0] = nxt_t
                    if kv_cache is not None:
                        if return_hidden:
                            kv_cache.append_hidden(h_last)
                        kv_cache.reorder_beams(idx)
                    else:
                        assert prefix is not None
                        prefix = torch.cat([prefix.index_select(0, idx), nxt_t[:, None]], dim=1)
                    cur = nxt_t[:, None]
                    continue

                # Slow path when EOS appears in top-K on step 0 or V < K
                top_s_l, top_i_l = top_s.cpu().tolist(), top_i.cpu().tolist()
                src = [b // K for b in range(B * K)]
                nxt = [eos_id] * (B * K)
                new_scores = torch.full((B, K), float("-inf"))
                for b in range(B):
                    n_alive = 0
                    for rank, (s, tok) in enumerate(zip(top_s_l[b], top_i_l[b], strict=True)):
                        if tok == eos_id:
                            if rank < K and s != float("-inf"):
                                h_fin = h_last[b : b + 1].clone() if return_hidden else None
                                finished[b].append(([], s, h_fin))
                            continue
                        if n_alive < K:
                            dst = b * K + n_alive
                            src[dst], nxt[dst] = b, tok
                            new_scores[b, n_alive] = s
                            n_alive += 1
                    if len(finished[b]) >= K:
                        done[b] = True
                        any_done = True
                if all(done):
                    break
                scores = new_scores.to(dev)
                idx = torch.tensor(src, dtype=torch.long, device=dev)
                nxt_t = torch.tensor(nxt, dtype=torch.long, device=dev)
                tok_buf[:, 0] = nxt_t
                if kv_cache is not None:
                    if return_hidden:
                        kv_cache.append_hidden(h_last)
                    kv_cache.reorder_beams(idx)
                else:
                    assert prefix is not None
                    prefix = torch.cat([prefix.index_select(0, idx), nxt_t[:, None]], dim=1)
                cur = nxt_t[:, None]
                continue

            # Step t >= 1: cur has shape [B * K, 1]
            cand = (scores.reshape(B * K, 1) + logp).reshape(B, K * V)
            k_top = min(2 * K, K * V)
            top_s, top_i = cand.topk(k_top, dim=-1)
            top_tok_k = top_i[:, :K] % V
            fast_ok = (not any_done) and not bool(
                ((top_tok_k == eos_id) | torch.isneginf(top_s[:, :K])).any()
            )
            if fast_ok:
                scores = top_s[:, :K]
                idx = (b_offsets + (top_i[:, :K] // V)).reshape(B * K)
                nxt_t = top_tok_k.reshape(B * K)
                tok_buf[:, :t] = tok_buf[:, :t].index_select(0, idx)
                tok_buf[:, t] = nxt_t
                if kv_cache is not None:
                    if return_hidden:
                        kv_cache.append_hidden(h_last)
                    kv_cache.reorder_beams(idx)
                else:
                    assert prefix is not None
                    prefix = torch.cat([prefix.index_select(0, idx), nxt_t[:, None]], dim=1)
                cur = nxt_t[:, None]
                continue

            # Slow path: at least one top-K candidate hit EOS or at least one batch item is done
            top_s_l, top_i_l = top_s.cpu().tolist(), top_i.cpu().tolist()
            tok_prefix_cpu = tok_buf[:, :t].cpu().tolist()
            src = list(range(B * K))
            nxt = [eos_id] * (B * K)
            new_scores = torch.full((B, K), float("-inf"))
            for b in range(B):
                if done[b]:
                    continue
                n_alive = 0
                for rank, (s, i) in enumerate(zip(top_s_l[b], top_i_l[b], strict=True)):
                    k, tok = divmod(i, V)
                    row = b * K + k
                    if tok == eos_id:
                        if rank < K and s != float("-inf"):
                            h_fin = None
                            if return_hidden:
                                if kv_cache is not None and kv_cache.hidden_steps is not None:
                                    h_fin = torch.cat(
                                        [
                                            kv_cache.hidden_steps[row, :t],
                                            h_last[row : row + 1],
                                        ],
                                        dim=0,
                                    )
                                else:
                                    h_fin = h_all[row, : t + 1].clone()
                            finished[b].append((tok_prefix_cpu[row], s, h_fin))
                        continue
                    if n_alive < K:
                        dst = b * K + n_alive
                        src[dst], nxt[dst] = row, tok
                        new_scores[b, n_alive] = s
                        n_alive += 1
                if len(finished[b]) >= K:
                    done[b] = True
                    any_done = True
            if all(done):
                break
            scores = new_scores.to(dev)
            idx = torch.tensor(src, dtype=torch.long, device=dev)
            nxt_t = torch.tensor(nxt, dtype=torch.long, device=dev)
            tok_buf[:, :t] = tok_buf[:, :t].index_select(0, idx)
            tok_buf[:, t] = nxt_t
            if kv_cache is not None:
                if return_hidden:
                    kv_cache.append_hidden(h_last)
                kv_cache.reorder_beams(idx)
            else:
                assert prefix is not None
                prefix = torch.cat([prefix.index_select(0, idx), nxt_t[:, None]], dim=1)
            cur = nxt_t[:, None]

        # Handle unfinished beams if max_len was reached before K EOS hypotheses finished
        need_unfin = not all(done) and last_step >= 0
        unfin_toks_cpu: list[list[int]] = []
        unfin_h_extra: torch.Tensor | None = None
        unfin_h_uncached: torch.Tensor | None = None
        n_emitted = last_step + 1
        if need_unfin:
            unfin_toks_cpu = tok_buf[:, :n_emitted].cpu().tolist()
            if return_hidden:
                if kv_cache is not None:
                    if n_emitted < self.c.max_len:
                        _, unfin_h_extra = self.step_with_cache(
                            cur, n_emitted, kv_cache, record_hidden=False
                        )
                else:
                    assert prefix is not None and mem_rep is not None
                    lim = min(prefix.shape[1], self.c.max_len)
                    _, unfin_h_uncached = self.forward_with_hidden(
                        prefix[:, :lim], mem_rep, pad_rep
                    )

        results: list[list[tuple[list[int], float]]] = []
        hidden_results: list[list[torch.Tensor]] = []
        for b in range(B):
            ranked: list[tuple[tuple[list[int], float], float, torch.Tensor | None]] = [
                ((ids_h, lp_h), norm(len(ids_h), lp_h, 1), h_ten)
                for ids_h, lp_h, h_ten in finished[b]
            ]
            if not done[b] and last_step >= 0:
                for k, s in enumerate(scores[b].tolist()):
                    if s == float("-inf"):
                        continue
                    row = b * K + k
                    ids_u = unfin_toks_cpu[row]
                    h_u = None
                    if return_hidden:
                        if kv_cache is not None and kv_cache.hidden_steps is not None:
                            base_h = kv_cache.hidden_steps[row, :n_emitted]
                            if unfin_h_extra is not None:
                                h_u = torch.cat([base_h, unfin_h_extra[row : row + 1]], dim=0)
                            else:
                                h_u = base_h.clone()
                        elif unfin_h_uncached is not None:
                            h_u = unfin_h_uncached[row].clone()
                    ranked.append(((ids_u, s), norm(len(ids_u), s, 0), h_u))
            ranked.sort(key=lambda r: r[1], reverse=True)
            top_ranked = ranked[:K]
            results.append([h for h, _, _ in top_ranked])
            if return_hidden:
                hidden_results.append(
                    [
                        h_ten
                        if h_ten is not None
                        else torch.empty((0, self.c.d_model), device=dev)
                        for _, _, h_ten in top_ranked
                    ]
                )
        if return_hidden:
            return results, hidden_results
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
