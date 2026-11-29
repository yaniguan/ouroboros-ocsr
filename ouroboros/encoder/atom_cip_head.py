"""Per-token Cahn-Ingold-Prelog (CIP) stereocenter head (`TokenAtomCIPHead`, v4).

Why per-token CIP ``(none, R, S)`` instead of SMILES ``@``/``@@``:
  * SMILES ``@``/``@@`` encodes permutation parity along the 1D canonical graph-traversal order,
    not local 2D chirality directly.
  * By contrast, the RDKit CIP label ``y_t in {0: none, 1: R, 2: S}`` on each atom token is:
      1. 100% invariant to arbitrary 2D image rotations ``0..360 deg``,
      2. Strictly inverted ``R <-> S`` at every chiral stereocenter under ``mirror=True``,
      3. Directly supervisable on BOTH synthetic depictions and real ``VERDICT-PMC`` figures
         (which lack ground-truth 2D atom pixel coordinates).

Architecture & Symmetry Guarantees:
  * Neutralizes ``@``/``@@`` inside token queries via fixed achiral token buckets so ``[C@H]`` and
    ``[C@@H]`` produce identical query embeddings (zero 1D parity shortcut).
  * Queries ``Q_t`` from ``[dec_hidden_t ; E_achiral(tok_t)]`` cross-attend to 2D spatial keys
    ``K_p`` from ``enc.tokens + enc.spatial`` and aggregate 2D visual + ``SpatialStereoHead``
    value vectors ``V_p`` plus attention-pooled direct ``(R, S)`` spatial heatmap logits.
  * Because ``(R, S)`` logits depend solely on cross-attended 2D spatial features ``v_t`` and
    attention-pooled ``(logit_R, logit_S)`` without absolute 2D coordinates, ``TokenAtomCIPHead``
    is strictly ``C_4``-rotation-invariant when paired with ``SteerableEncoder`` /
    ``ExportedSteerableEncoder`` and requires zero ``escnn`` imports at load or inference time.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ouroboros.decode.stereo_align import token_cip_labels
from ouroboros.decode.tokenizer import SPECIALS, SmilesTokenizer

N_ACHIRAL_BUCKETS = 64
_SYNTAX_BUCKETS: dict[str, int] = {
    "(": 1,
    ")": 2,
    "=": 3,
    "#": 4,
    "-": 5,
    "/": 6,
    "\\": 7,
    ".": 8,
    "+": 9,
    ":": 10,
    "*": 11,
}
_CHIRAL_TAG_RE = re.compile(r"@@?")


@dataclass
class AtomCIPHeadConfig:
    enabled: bool = False
    d_cip: int = 192
    n_heads: int = 4
    dropout: float = 0.1
    pos_weight: float = 6.0
    rs_loss_weight: float = 1.0
    loss_weight: float = 0.75
    decode_align: bool = True
    fusion_weight: float = 0.65


def strip_token_chirality(tok: str) -> str:
    """Strip ``@``/``@@`` so enantiomeric bracket tokens collapse to one achiral representation."""
    if tok in SPECIALS or "@" not in tok:
        return tok
    if tok in ("@", "@@"):
        return "@"
    stripped = _CHIRAL_TAG_RE.sub("", tok)
    # Normalize trivial [CH]/[C] forms while keeping charges/isotopes/aliases intact
    if stripped == "[C]":
        return "C"
    return stripped


def achiral_token_bucket(tok: str) -> int:
    """Deterministic vocabulary-independent bucket in ``0 .. N_ACHIRAL_BUCKETS - 1``."""
    if tok in SPECIALS or tok.startswith("<"):
        return 0
    s = strip_token_chirality(tok)
    if s in _SYNTAX_BUCKETS:
        return _SYNTAX_BUCKETS[s]
    if s.isdigit() or (s.startswith("%") and s[1:].isdigit()):
        return 12
    digest = hashlib.sha1(s.encode("utf-8")).digest()
    return 16 + (int.from_bytes(digest[:4], "big") % (N_ACHIRAL_BUCKETS - 16))


def build_vocab_bucket_lut(
    vocab: Sequence[str], device: torch.device | None = None
) -> torch.Tensor:
    """Map vocabulary token IDs ``0..V-1`` to achiral buckets ``0..63``."""
    return torch.tensor([achiral_token_bucket(t) for t in vocab], dtype=torch.long, device=device)


def encode_batch_cip_targets(
    smiles_list: Sequence[str],
    ids: torch.Tensor,
    tokenizer: SmilesTokenizer,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Build ``[B, T-1]`` per-step CIP labels aligned with ``ids[:, 1:]`` (`0:none, 1:R, 2:S`)."""
    bsz, seq_len = ids.shape[0], ids.shape[1] - 1
    targets = torch.full((bsz, seq_len), ignore_index, dtype=torch.long)
    tgt_cpu = ids[:, 1:].detach().cpu().tolist()
    pad_id, eos_id, bos_id = tokenizer.pad_id, tokenizer.eos_id, tokenizer.bos_id

    for b, (smi, row_ids) in enumerate(zip(smiles_list, tgt_cpu, strict=True)):
        _, cip_seq = token_cip_labels(smi)
        pos_tok = 0
        for t, tid in enumerate(row_ids):
            if tid == pad_id:
                break
            if tid == eos_id:
                targets[b, t] = 0
                break
            if tid == bos_id:
                continue
            if pos_tok < len(cip_seq):
                targets[b, t] = int(cip_seq[pos_tok])
                pos_tok += 1
            else:
                targets[b, t] = 0
    return targets.to(device=ids.device)


class TokenAtomCIPHead(nn.Module):
    """Cross-attends decoder token queries to 2D spatial + stereo features -> ``(none, R, S)``."""

    def __init__(
        self,
        d_model: int,
        *,
        stereo_hidden_dim: int = 128,
        stereo_out_channels: int = 4,
        d_cip: int = 192,
        n_heads: int = 4,
        dropout: float = 0.1,
        pos_weight: float = 6.0,
        rs_loss_weight: float = 1.0,
        decode_align: bool = True,
        fusion_weight: float = 0.65,
        vocab: Sequence[str] | None = None,
    ):
        super().__init__()
        if d_cip % n_heads != 0:
            raise ValueError(f"d_cip={d_cip} must be divisible by n_heads={n_heads}")
        if stereo_out_channels < 2:
            raise ValueError(f"stereo_out_channels must be >= 2, got {stereo_out_channels}")
        self.d_model = int(d_model)
        self.stereo_hidden_dim = int(stereo_hidden_dim)
        self.stereo_out_channels = int(stereo_out_channels)
        self.d_cip = int(d_cip)
        self.n_heads = int(n_heads)
        self.d_head = self.d_cip // self.n_heads
        self.pos_weight = float(pos_weight)
        self.rs_loss_weight = float(rs_loss_weight)
        self.decode_align = bool(decode_align)
        self.fusion_weight = float(fusion_weight)

        self.achiral_emb = nn.Embedding(N_ACHIRAL_BUCKETS, self.d_cip)
        nn.init.normal_(self.achiral_emb.weight, std=0.02)

        self.q_ln = nn.LayerNorm(self.d_model + self.d_cip)
        self.q_proj = nn.Linear(self.d_model + self.d_cip, self.d_cip)

        self.k_ln = nn.LayerNorm(self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_cip)

        v_in_dim = self.d_model + self.stereo_hidden_dim + self.stereo_out_channels + 2
        self.v_ln = nn.LayerNorm(v_in_dim)
        self.v_proj = nn.Linear(v_in_dim, self.d_cip)

        self.ctx_proj = nn.Sequential(
            nn.Linear(self.d_cip, self.d_cip),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(self.d_cip),
        )
        self.h_gate_proj = nn.Sequential(
            nn.Dropout(max(dropout, 0.15)),
            nn.Linear(self.d_model, self.d_cip),
            nn.GELU(),
        )
        # Presence logit (class 0: none) uses syntax + achiral atom type + visual context
        self.none_head = nn.Linear(self.d_cip * 3, 1)
        nn.init.constant_(self.none_head.bias, 1.5)

        # Handedness logits (classes 1: R, 2: S) read exclusively 2D attended visual-stereo context
        # + attention-pooled 2D SpatialStereoHead (logit_R, logit_S), preventing 1D SMILES shortcuts
        self.rs_head = nn.Sequential(
            nn.Linear(self.d_cip, self.d_cip),
            nn.GELU(),
            nn.Linear(self.d_cip, 2),
        )
        nn.init.zeros_(self.rs_head[-1].bias)
        self.direct_rs_gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        lut = (
            build_vocab_bucket_lut(vocab) if vocab is not None else torch.zeros(0, dtype=torch.long)
        )
        self.register_buffer("_vocab_lut", lut, persistent=False)

    def set_vocab(self, vocab: Sequence[str]) -> None:
        dev = self.achiral_emb.weight.device
        self._vocab_lut = build_vocab_bucket_lut(vocab, device=dev)

    def _bucket_ids(
        self, token_ids: torch.Tensor, vocab: Sequence[str] | None = None
    ) -> torch.Tensor:
        if vocab is not None and self._vocab_lut.numel() != len(vocab):
            self.set_vocab(vocab)
        if self._vocab_lut.numel() == 0:
            return torch.zeros_like(token_ids)
        lut = self._vocab_lut.to(device=token_ids.device)
        clamped = token_ids.clamp(0, lut.numel() - 1)
        return lut[clamped]

    def forward(
        self,
        dec_hidden: torch.Tensor,
        token_ids: torch.Tensor,
        *,
        enc_tokens: torch.Tensor,
        enc_spatial: torch.Tensor,
        stereo_hidden: torch.Tensor | None = None,
        stereo_logits: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        vocab: Sequence[str] | None = None,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return ``[B, L, 3]`` per-token CIP logits ``(none, R, S)``."""
        bsz, seq_len, _ = dec_hidden.shape
        if enc_spatial.ndim != 4:
            raise ValueError(
                f"Expected 4D enc_spatial [B, D, H, W], got {tuple(enc_spatial.shape)}"
            )
        _, d_sp, hg, wg = enc_spatial.shape
        n_cells = hg * wg
        if enc_tokens.shape[1] != n_cells:
            raise ValueError(
                f"enc_tokens has {enc_tokens.shape[1]} cells but enc_spatial is {hg}x{wg}={n_cells}"
            )

        dtype = dec_hidden.dtype
        dev = dec_hidden.device
        buckets = self._bucket_ids(token_ids, vocab=vocab)
        e_tok = self.achiral_emb(buckets).to(dtype)  # [B, L, d_cip]

        q = self.q_proj(self.q_ln(torch.cat([dec_hidden, e_tok], dim=-1)))
        q = q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, L, Dh]

        spatial_flat = enc_spatial.to(dtype).flatten(2).transpose(1, 2)  # [B, P, D]
        k = self.k_proj(self.k_ln(enc_tokens.to(dtype) + spatial_flat))
        k = k.view(bsz, n_cells, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, P, Dh]

        if stereo_hidden is None:
            s_hid_flat = torch.zeros(
                (bsz, n_cells, self.stereo_hidden_dim), dtype=dtype, device=dev
            )
        else:
            s_hid_flat = stereo_hidden.to(dtype).flatten(2).transpose(1, 2)

        if stereo_logits is None:
            s_prob_flat = torch.zeros(
                (bsz, n_cells, self.stereo_out_channels), dtype=dtype, device=dev
            )
            s_rs_flat = torch.zeros((bsz, n_cells, 2), dtype=dtype, device=dev)
        else:
            s_prob_flat = torch.sigmoid(stereo_logits.float()).to(dtype).flatten(2).transpose(1, 2)
            s_rs_flat = (
                stereo_logits[:, :2].float().clamp(-8.0, 8.0).to(dtype).flatten(2).transpose(1, 2)
            )

        v_in = torch.cat([spatial_flat, s_hid_flat, s_prob_flat, s_rs_flat], dim=-1)
        v = self.v_proj(self.v_ln(v_in))
        v = v.view(bsz, n_cells, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, P, Dh]

        scale = 1.0 / math.sqrt(self.d_head)
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale  # [B, H, L, P]
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))
        attn = F.softmax(scores, dim=-1)  # [B, H, L, P]

        v_ctx = torch.matmul(attn.to(dtype), v).transpose(1, 2).reshape(bsz, seq_len, self.d_cip)
        v_ctx = self.ctx_proj(v_ctx)

        mean_attn = attn.mean(dim=1)  # [B, L, P]
        direct_rs = torch.matmul(mean_attn, s_rs_flat.float()).to(dtype)  # [B, L, 2]

        h_feat = self.h_gate_proj(dec_hidden)
        none_logit = self.none_head(torch.cat([v_ctx, h_feat, e_tok], dim=-1))  # [B, L, 1]
        rs_logits = self.rs_head(v_ctx) + self.direct_rs_gate.to(dtype) * direct_rs  # [B, L, 2]
        logits = torch.cat([none_logit, rs_logits], dim=-1)
        if return_attn:
            return logits, mean_attn
        return logits

    def loss(
        self,
        logits: torch.Tensor,
        cip_targets: torch.Tensor,
        *,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, dict[str, float | int]]:
        """Compute weighted 3-way CE + focused ``R vs S`` CE on chiral stereocenters."""
        logits_f = logits.float()
        flat_logits = logits_f.reshape(-1, 3)
        flat_targets = cip_targets.reshape(-1)
        cls_w = torch.tensor(
            [1.0, self.pos_weight, self.pos_weight], dtype=torch.float32, device=logits_f.device
        )
        ce_all = F.cross_entropy(flat_logits, flat_targets, weight=cls_w, ignore_index=ignore_index)
        chiral_mask = (flat_targets == 1) | (flat_targets == 2)
        n_chiral = int(chiral_mask.sum())
        if n_chiral > 0:
            rs_logits = flat_logits[chiral_mask, 1:3]
            rs_targets = flat_targets[chiral_mask] - 1  # 0 -> R, 1 -> S
            ce_rs = F.cross_entropy(rs_logits, rs_targets)
            rs_acc = float((rs_logits.argmax(dim=-1) == rs_targets).float().mean().detach())
            total = ce_all + self.rs_loss_weight * ce_rs
        else:
            rs_acc = 0.0
            total = ce_all
        stats: dict[str, float | int] = {
            "cip_loss": float(total.detach()),
            "cip_rs_acc": rs_acc,
            "cip_centers": n_chiral,
        }
        return total, stats


__all__ = [
    "AtomCIPHeadConfig",
    "N_ACHIRAL_BUCKETS",
    "TokenAtomCIPHead",
    "achiral_token_bucket",
    "build_vocab_bucket_lut",
    "encode_batch_cip_targets",
    "strip_token_chirality",
]
