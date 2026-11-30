"""Encoder + shared decoder, built from a config dict.

Only ``cfg["encoder"]`` differs between arms; ``cfg["decoder"]`` must be identical (enforced by
the sweep generator, and the decoder class has no arm-specific options).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ouroboros.decode.decoder import DecoderConfig, SmilesDecoder
from ouroboros.decode.tokenizer import SmilesTokenizer
from ouroboros.encoder.base import EncoderOutput, ImageEncoder

ENCODERS = {}


def register_encoder(name: str):
    def deco(fn):
        ENCODERS[name] = fn
        return fn

    return deco


@register_encoder("baseline")
def _baseline(enc_cfg: dict, d_model: int, image_size: int) -> ImageEncoder:
    from ouroboros.encoder.baseline import BaselineConfig, BaselineEncoder

    kw = {k: v for k, v in enc_cfg.items() if k != "type"}
    return BaselineEncoder(BaselineConfig(d_model=d_model, image_size=image_size, **kw))


_ENCODER_MODULES = {
    "exported_steerable": "ouroboros.encoder.pure_torch",
    "exported_equiv_attention": "ouroboros.encoder.pure_torch",
    "steerable": "ouroboros.encoder.steerable",
    "equiv_attention": "ouroboros.encoder.equiv_attention",
    "canonicalized": "ouroboros.encoder.canonicalize",
}
_ESCNN_ENCODERS = frozenset({"steerable", "equiv_attention", "canonicalized"})


def build_encoder(enc_cfg: dict, d_model: int, image_size: int) -> ImageEncoder:
    import importlib
    import sys

    name = enc_cfg["type"]
    if name in _ESCNN_ENCODERS and "escnn" in sys.modules and sys.modules["escnn"] is None:
        raise ImportError(
            f"encoder {name!r} requires escnn; load an exported pure-PyTorch checkpoint "
            "or install escnn"
        )
    if name not in ENCODERS and name in _ENCODER_MODULES:
        try:
            importlib.import_module(_ENCODER_MODULES[name])
        except ModuleNotFoundError as exc:
            if name in _ESCNN_ENCODERS and (exc.name or "").startswith("escnn"):
                raise ImportError(
                    f"encoder {name!r} requires escnn; load an exported pure-PyTorch checkpoint "
                    "or install escnn"
                ) from exc
            raise
    if name not in ENCODERS:
        known = sorted(ENCODERS | _ENCODER_MODULES.keys())
        raise KeyError(f"unknown encoder type {name!r}; known: {known}")
    return ENCODERS[name](enc_cfg, d_model, image_size)


class OCSRModel(nn.Module):
    _STEREO_TOKENS = frozenset({"@", "@@", "/", "\\"})

    def __init__(
        self,
        encoder: ImageEncoder,
        decoder: SmilesDecoder,
        tokenizer: SmilesTokenizer,
        stereo_head: nn.Module | None = None,
        stereo_loss_weight: float = 0.5,
        atom_cip_head: nn.Module | None = None,
        atom_cip_loss_weight: float = 0.75,
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.stereo_head = stereo_head
        self.stereo_loss_weight = float(stereo_loss_weight)
        self.atom_cip_head = atom_cip_head
        self.atom_cip_loss_weight = float(atom_cip_loss_weight)
        self.last_cip_stats: dict[str, float | int] = {
            "cip_loss": 0.0,
            "cip_rs_acc": 0.0,
            "cip_centers": 0,
        }

    def _encode_full(
        self, images: torch.Tensor
    ) -> tuple[EncoderOutput, torch.Tensor | None, torch.Tensor | None]:
        """Return ``(encoder_output, stereo_logits, stereo_hidden)``."""
        enc = self.encoder(images)
        head = self.stereo_head
        need_stereo = head is not None and (
            getattr(head, "feedback", None) is not None or self.atom_cip_head is not None
        )
        if not need_stereo:
            return enc, None, None
        if enc.spatial is None:
            raise ValueError("stereo_head / atom_cip_head requires EncoderOutput.spatial")
        logits, stereo_hidden, memory = head.forward_features(enc.spatial)
        if memory is not None:
            if memory.shape[1] != enc.tokens.shape[1]:
                raise ValueError(
                    f"stereo feedback has {memory.shape[1]} cells but encoder emits "
                    f"{enc.tokens.shape[1]} tokens"
                )
            tokens = enc.tokens + memory.to(enc.tokens.dtype)
            enc = EncoderOutput(tokens=tokens, padding_mask=enc.padding_mask, spatial=enc.spatial)
        return enc, logits, stereo_hidden

    def _encode(self, images: torch.Tensor) -> tuple[EncoderOutput, torch.Tensor | None]:
        """Return decoder-facing encoder output plus optional stereo heatmap logits."""
        enc, logits, _ = self._encode_full(images)
        return enc, logits

    def encode(self, images: torch.Tensor) -> EncoderOutput:
        """Decoder memory for ``images`` (includes stereo feedback when enabled)."""
        return self._encode(images)[0]

    def _vocab_token_weights(
        self, stereo_token_weight: float, device: torch.device
    ) -> torch.Tensor:
        w = torch.ones(len(self.tokenizer), dtype=torch.float32, device=device)
        for idx, tok in enumerate(self.tokenizer.itos):
            if self.is_stereo_token(tok):
                w[idx] = float(stereo_token_weight)
        return w

    @classmethod
    def is_stereo_token(cls, tok: str) -> bool:
        """True for bond direction tokens and for any token with a chirality tag.

        The tokenizer keeps bracket atoms whole, so chirality shows up as ``[C@@H]``,
        ``[C@H]``, ``[N@+]`` and so on, not as a bare ``@``."""
        return tok in cls._STEREO_TOKENS or (not tok.startswith("<") and "@" in tok)

    def loss(
        self,
        images: torch.Tensor,
        ids: torch.Tensor,
        label_smoothing: float = 0.0,
        *,
        stereo_targets: torch.Tensor | None = None,
        stereo_mask: torch.Tensor | None = None,
        stereo_loss_weight: float | None = None,
        stereo_token_weight: float = 1.0,
        cip_targets: torch.Tensor | None = None,
        cip_loss_weight: float | None = None,
        return_parts: bool = False,
    ):
        """Token cross-entropy plus optional spatial stereo heatmap and TokenAtomCIPHead losses.

        With ``return_parts=True`` the result is ``(total, token_loss, stereo_loss)``, where
        ``stereo_loss`` is the unweighted stereo head loss; per-step ``TokenAtomCIPHead`` metrics
        are recorded on ``self.last_cip_stats``."""
        enc, head_logits, stereo_hidden = self._encode_full(images)
        if self.atom_cip_head is not None:
            logits, dec_hidden = self.decoder.forward_with_hidden(
                ids[:, :-1], enc.tokens, enc.padding_mask
            )
        else:
            logits = self.decoder(ids[:, :-1], enc.tokens, enc.padding_mask)
            dec_hidden = None
        weight = (
            self._vocab_token_weights(stereo_token_weight, logits.device)
            if stereo_token_weight != 1.0
            else None
        )
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            ids[:, 1:].reshape(-1),
            weight=weight,
            ignore_index=self.tokenizer.pad_id,
            label_smoothing=label_smoothing,
        )
        token_loss = ce
        stereo_loss = ce.new_zeros(())
        if self.stereo_head is not None and stereo_targets is not None:
            if enc.spatial is None:
                raise ValueError("stereo_head requires an encoder emitting EncoderOutput.spatial")
            spatial_sup = enc.spatial if head_logits is None else head_logits
            target_sup = stereo_targets
            if stereo_mask is not None:
                mask = stereo_mask.to(device=spatial_sup.device, dtype=torch.bool)
                spatial_sup = spatial_sup[mask]
                target_sup = target_sup[mask]
            if target_sup.shape[0] > 0:
                aux_w = (
                    self.stereo_loss_weight
                    if stereo_loss_weight is None
                    else float(stereo_loss_weight)
                )
                stereo_loss = (
                    self.stereo_head.loss(spatial_sup, target_sup)
                    if head_logits is None
                    else self.stereo_head.loss_from_logits(spatial_sup, target_sup)
                )
                ce = ce + aux_w * stereo_loss

        if self.atom_cip_head is not None and dec_hidden is not None:
            if enc.spatial is None:
                raise ValueError("atom_cip_head requires an encoder emitting EncoderOutput.spatial")
            if cip_targets is None:
                from ouroboros.encoder.atom_cip_head import encode_batch_cip_targets

                smiles_batch = [self.tokenizer.decode(row.tolist()) for row in ids[:, 1:]]
                cip_targets = encode_batch_cip_targets(smiles_batch, ids, self.tokenizer)
            else:
                cip_targets = cip_targets.to(device=ids.device, dtype=torch.long)
                want_len = ids.shape[1] - 1
                if cip_targets.shape[1] > want_len:
                    cip_targets = cip_targets[:, :want_len]
                elif cip_targets.shape[1] < want_len:
                    pad_tail = torch.full(
                        (cip_targets.shape[0], want_len - cip_targets.shape[1]),
                        -100,
                        dtype=torch.long,
                        device=ids.device,
                    )
                    cip_targets = torch.cat([cip_targets, pad_tail], dim=1)
            cip_logits = self.atom_cip_head(
                dec_hidden,
                ids[:, 1:],
                enc_tokens=enc.tokens,
                enc_spatial=enc.spatial,
                stereo_hidden=stereo_hidden,
                stereo_logits=head_logits,
                padding_mask=enc.padding_mask,
                vocab=self.tokenizer.itos,
            )
            cip_loss, cip_stats = self.atom_cip_head.loss(cip_logits, cip_targets)
            self.last_cip_stats = cip_stats
            cip_w = (
                self.atom_cip_loss_weight if cip_loss_weight is None else float(cip_loss_weight)
            )
            ce = ce + cip_w * cip_loss
        else:
            self.last_cip_stats = {"cip_loss": 0.0, "cip_rs_acc": 0.0, "cip_centers": 0}

        if return_parts:
            return ce, token_loss, stereo_loss
        return ce

    def _resolve_align_mode(
        self, align_stereo: bool, align_mode: str | None
    ) -> str | None:
        if align_mode == "none":
            return None
        if align_mode is not None:
            return align_mode
        if align_stereo:
            return "token_cip_fusion" if self.atom_cip_head is not None else "net_count"
        if self.atom_cip_head is not None and getattr(self.atom_cip_head, "decode_align", False):
            return "token_cip_fusion"
        return None

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        max_len: int | None = None,
        *,
        align_stereo: bool = False,
        align_mode: str | None = None,
        use_kv_cache: bool = True,
        vectorized_stereo: bool = True,
    ) -> list[str]:
        eff_mode = self._resolve_align_mode(align_stereo, align_mode)
        enc, head_logits, stereo_hidden = self._encode_full(images)
        if (
            eff_mode is not None
            and head_logits is None
            and self.stereo_head is not None
            and enc.spatial is not None
        ):
            head_logits, stereo_hidden, _ = self.stereo_head.forward_features(enc.spatial)

        use_tok_cip = eff_mode == "token_cip_fusion" and self.atom_cip_head is not None
        if use_tok_cip:
            out, dec_hidden = self.decoder.greedy(
                enc.tokens,
                self.tokenizer.bos_id,
                self.tokenizer.eos_id,
                max_len=max_len,
                padding_mask=enc.padding_mask,
                use_kv_cache=use_kv_cache,
                return_hidden=True,
            )
        else:
            out = self.decoder.greedy(
                enc.tokens,
                self.tokenizer.bos_id,
                self.tokenizer.eos_id,
                max_len=max_len,
                padding_mask=enc.padding_mask,
                use_kv_cache=use_kv_cache,
            )
            dec_hidden = None

        decoded = [self.tokenizer.decode(row.tolist()) for row in out]
        if eff_mode is not None:
            from ouroboros.decode.stereo_align import align_smiles_with_stereo_head

            if use_tok_cip and dec_hidden is not None and enc.spatial is not None:
                if use_kv_cache:
                    cip_kv = self.atom_cip_head.precompute_kv(
                        enc.tokens,
                        enc.spatial,
                        stereo_hidden=stereo_hidden,
                        stereo_logits=head_logits,
                        padding_mask=enc.padding_mask,
                        dtype=dec_hidden.dtype,
                    )
                    tok_cip_logits = self.atom_cip_head(
                        dec_hidden,
                        out,
                        cip_kv=cip_kv,
                        vocab=self.tokenizer.itos,
                    )
                else:
                    tok_cip_logits = self.atom_cip_head(
                        dec_hidden,
                        out,
                        enc_tokens=enc.tokens,
                        enc_spatial=enc.spatial,
                        stereo_hidden=stereo_hidden,
                        stereo_logits=head_logits,
                        padding_mask=enc.padding_mask,
                        vocab=self.tokenizer.itos,
                    )
                decoded = align_smiles_with_stereo_head(
                    decoded,
                    head_logits,
                    images=images,
                    align_mode="token_cip_fusion",
                    token_cip_logits=tok_cip_logits,
                    token_ids=out,
                    tokenizer=self.tokenizer,
                    token_fusion_weight=float(getattr(self.atom_cip_head, "fusion_weight", 0.65)),
                    vectorized=vectorized_stereo,
                )
            elif head_logits is not None:
                fallback_mode = "bipartite" if eff_mode == "token_cip_fusion" else eff_mode
                decoded = align_smiles_with_stereo_head(
                    decoded,
                    head_logits,
                    images=images,
                    align_mode=fallback_mode,
                    vectorized=vectorized_stereo,
                )
        return decoded

    @torch.no_grad()
    def generate_with_logprob(
        self,
        images: torch.Tensor,
        max_len: int | None = None,
        length_penalty: float = 1.0,
        *,
        use_kv_cache: bool = True,
    ) -> list[tuple[str, float, float]]:
        """Greedy decode returning ``(smiles, sum_logprob, norm_logprob)`` per image."""
        enc = self.encode(images)
        ids, sum_lp, n_tok = self.decoder.greedy(
            enc.tokens,
            self.tokenizer.bos_id,
            self.tokenizer.eos_id,
            max_len=max_len,
            padding_mask=enc.padding_mask,
            use_kv_cache=use_kv_cache,
            return_logprob=True,
        )
        out: list[tuple[str, float, float]] = []
        for row, lp, length in zip(ids.tolist(), sum_lp.tolist(), n_tok.tolist(), strict=True):
            norm_lp = float(lp) / (max(int(length), 1) ** length_penalty)
            out.append((self.tokenizer.decode(row), float(lp), norm_lp))
        return out

    @torch.no_grad()
    def generate_nbest(
        self,
        images: torch.Tensor,
        beam_size: int = 5,
        max_len: int | None = None,
        *,
        align_stereo: bool = False,
        align_mode: str | None = None,
        use_kv_cache: bool = True,
        vectorized_stereo: bool = True,
    ) -> list[list[tuple[str, float]]]:
        """Beam search: per image, up to ``beam_size`` ``(smiles, sum_logprob)``, best first
        (by length-normalized log probability)."""
        eff_mode = self._resolve_align_mode(align_stereo, align_mode)
        enc, head_logits, stereo_hidden = self._encode_full(images)
        if (
            eff_mode is not None
            and head_logits is None
            and self.stereo_head is not None
            and enc.spatial is not None
        ):
            head_logits, stereo_hidden, _ = self.stereo_head.forward_features(enc.spatial)

        use_tok_cip = (
            eff_mode == "token_cip_fusion"
            and self.atom_cip_head is not None
            and enc.spatial is not None
        )
        if use_tok_cip and use_kv_cache:
            beams, beam_hiddens = self.decoder.beam(
                enc.tokens,
                self.tokenizer.bos_id,
                self.tokenizer.eos_id,
                beam_size=beam_size,
                max_len=max_len,
                padding_mask=enc.padding_mask,
                use_kv_cache=True,
                return_hidden=True,
            )
            cip_kv_all = self.atom_cip_head.precompute_kv(
                enc.tokens,
                enc.spatial,
                stereo_hidden=stereo_hidden,
                stereo_logits=head_logits,
                padding_mask=enc.padding_mask,
            )
        else:
            beams = self.decoder.beam(
                enc.tokens,
                self.tokenizer.bos_id,
                self.tokenizer.eos_id,
                beam_size=beam_size,
                max_len=max_len,
                padding_mask=enc.padding_mask,
                use_kv_cache=use_kv_cache,
            )
            beam_hiddens = None
            cip_kv_all = None

        decoded_beams = [[(self.tokenizer.decode(ids), lp) for ids, lp in hyps] for hyps in beams]
        if eff_mode is None:
            return decoded_beams

        from ouroboros.decode.stereo_align import align_smiles_with_stereo_head

        aligned_all: list[list[tuple[str, float]]] = []
        for b_idx, (hyps_raw, hyps_dec) in enumerate(zip(beams, decoded_beams, strict=True)):
            chiral_pos = [
                j for j, (smi, _) in enumerate(hyps_dec) if "@" in smi and len(hyps_raw[j][0]) > 0
            ]
            if not chiral_pos:
                aligned_all.append(hyps_dec)
                continue
            sub_smis = [hyps_dec[j][0] for j in chiral_pos]
            sub_imgs = images[b_idx : b_idx + 1].expand(len(chiral_pos), *images.shape[1:])
            sub_head = (
                head_logits[b_idx : b_idx + 1].expand(len(chiral_pos), *head_logits.shape[1:])
                if head_logits is not None
                else None
            )
            if use_tok_cip:
                pad_id = self.tokenizer.pad_id
                bos_id = self.tokenizer.bos_id
                eos_id = self.tokenizer.eos_id
                seqs = [[bos_id, *hyps_raw[j][0], eos_id] for j in chiral_pos]
                t_max = max(len(s) for s in seqs)
                batch_ids = torch.tensor(
                    [s + [pad_id] * (t_max - len(s)) for s in seqs],
                    dtype=torch.long,
                    device=images.device,
                )
                if use_kv_cache and beam_hiddens is not None and cip_kv_all is not None:
                    h_len = t_max - 1
                    d_mod = self.decoder.c.d_model
                    h_dtype = beam_hiddens[b_idx][chiral_pos[0]].dtype
                    sub_h = torch.zeros(
                        (len(chiral_pos), h_len, d_mod), dtype=h_dtype, device=images.device
                    )
                    for pos_in_sub, j in enumerate(chiral_pos):
                        h_j = beam_hiddens[b_idx][j]
                        take = min(h_j.shape[0], h_len)
                        sub_h[pos_in_sub, :take] = h_j[:take]
                    tok_cip = self.atom_cip_head(
                        sub_h,
                        batch_ids[:, 1:],
                        cip_kv=cip_kv_all.slice_image(b_idx),
                        vocab=self.tokenizer.itos,
                    )
                else:
                    sub_mem = enc.tokens[b_idx : b_idx + 1].expand(
                        len(chiral_pos), *enc.tokens.shape[1:]
                    )
                    sub_mask = (
                        enc.padding_mask[b_idx : b_idx + 1].expand(
                            len(chiral_pos), *enc.padding_mask.shape[1:]
                        )
                        if enc.padding_mask is not None
                        else None
                    )
                    _, sub_h = self.decoder.forward_with_hidden(
                        batch_ids[:, :-1], sub_mem, sub_mask
                    )
                    sub_sp = enc.spatial[b_idx : b_idx + 1].expand(
                        len(chiral_pos), *enc.spatial.shape[1:]
                    )
                    sub_sh = (
                        stereo_hidden[b_idx : b_idx + 1].expand(
                            len(chiral_pos), *stereo_hidden.shape[1:]
                        )
                        if stereo_hidden is not None
                        else None
                    )
                    tok_cip = self.atom_cip_head(
                        sub_h,
                        batch_ids[:, 1:],
                        enc_tokens=sub_mem,
                        enc_spatial=sub_sp,
                        stereo_hidden=sub_sh,
                        stereo_logits=sub_head,
                        padding_mask=sub_mask,
                        vocab=self.tokenizer.itos,
                    )
                aligned_sub = align_smiles_with_stereo_head(
                    sub_smis,
                    sub_head,
                    images=sub_imgs,
                    align_mode="token_cip_fusion",
                    token_cip_logits=tok_cip,
                    token_ids=batch_ids[:, 1:],
                    tokenizer=self.tokenizer,
                    token_fusion_weight=float(getattr(self.atom_cip_head, "fusion_weight", 0.65)),
                    vectorized=vectorized_stereo,
                )
            elif sub_head is not None:
                fallback_mode = "bipartite" if eff_mode == "token_cip_fusion" else eff_mode
                aligned_sub = align_smiles_with_stereo_head(
                    sub_smis,
                    sub_head,
                    images=sub_imgs,
                    align_mode=fallback_mode,
                    vectorized=vectorized_stereo,
                )
            else:
                aligned_sub = sub_smis

            updated = list(hyps_dec)
            for pos_in_sub, j in enumerate(chiral_pos):
                updated[j] = (aligned_sub[pos_in_sub], hyps_dec[j][1])
            # Deduplicate hypotheses that converged to the identical SMILES (keep first/best rank)
            deduped: list[tuple[str, float]] = []
            seen_s: set[str] = set()
            for smi_cand, lp_cand in updated:
                if smi_cand not in seen_s:
                    seen_s.add(smi_cand)
                    deduped.append((smi_cand, lp_cand))
            aligned_all.append(deduped)
        return aligned_all

    def _score_ids(self, smiles: str) -> list[int] | None:
        """Token ids (BOS ... EOS) of a SMILES the decoder could emit, else None."""
        try:
            ids = self.tokenizer.encode(smiles)
        except ValueError:
            return None
        if self.tokenizer.unk_id in ids or len(ids) > self.decoder.c.max_len:
            return None
        return ids

    @torch.no_grad()
    def score_smiles(
        self,
        images: torch.Tensor,
        smiles_list: list[str],
        image_index: list[int] | None = None,
    ) -> torch.Tensor:
        """Teacher-forced sum log probability (EOS included) of each SMILES given its image.

        ``smiles_list[i]`` is paired with ``images[i]``, or with ``images[image_index[i]]`` if
        given (encodes each image once when scoring several candidates per image). SMILES that
        cannot be tokenized, contain out-of-vocabulary tokens or exceed ``max_len`` get -inf.
        """
        if image_index is None:
            image_index = list(range(len(smiles_list)))
        if len(image_index) != len(smiles_list):
            raise ValueError("image_index and smiles_list differ in length")
        out = torch.full((len(smiles_list),), float("-inf"))
        ids = [self._score_ids(s) for s in smiles_list]
        keep = [i for i, x in enumerate(ids) if x is not None]
        if not keep:
            return out
        dev = images.device
        enc = self.encode(images)
        sel = torch.tensor([image_index[i] for i in keep], dtype=torch.long, device=dev)
        memory = enc.tokens.index_select(0, sel)
        pad_mask = None if enc.padding_mask is None else enc.padding_mask.index_select(0, sel)
        T = max(len(ids[i]) for i in keep)
        pad = self.tokenizer.pad_id
        batch = torch.tensor(
            [ids[i] + [pad] * (T - len(ids[i])) for i in keep], dtype=torch.long, device=dev
        )
        lp = self.decoder.score(batch, memory, pad_mask, pad_id=pad)
        out[torch.tensor(keep)] = lp.float().cpu()
        return out


def build_model(cfg: dict, tokenizer: SmilesTokenizer) -> OCSRModel:
    m = cfg["model"]
    dec = DecoderConfig(vocab_size=len(tokenizer), **m.get("decoder", {}))
    encoder = build_encoder(m["encoder"], dec.d_model, cfg["data"]["image_size"])
    stereo_cfg = m.get("stereo_head") or {}
    stereo_head = None
    loss_w = 0.5
    stereo_hidden_dim = int(stereo_cfg.get("hidden", 128))
    stereo_out_ch = int(stereo_cfg.get("out_channels", 4))
    if stereo_cfg.get("enabled", False):
        from ouroboros.encoder.stereo_head import SpatialStereoHead

        stereo_head = SpatialStereoHead(
            d_model=dec.d_model,
            hidden=stereo_hidden_dim,
            out_channels=stereo_out_ch,
            pos_weight=float(stereo_cfg.get("pos_weight", 8.0)),
            feedback_dim=dec.d_model if stereo_cfg.get("feedback", False) else None,
            feedback_detach=bool(stereo_cfg.get("feedback_detach", False)),
        )
        loss_w = float(stereo_cfg.get("loss_weight", 0.5))

    cip_cfg = m.get("atom_cip_head") or {}
    atom_cip_head = None
    cip_loss_w = 0.75
    if cip_cfg.get("enabled", False):
        from ouroboros.encoder.atom_cip_head import TokenAtomCIPHead

        atom_cip_head = TokenAtomCIPHead(
            d_model=dec.d_model,
            stereo_hidden_dim=stereo_hidden_dim,
            stereo_out_channels=stereo_out_ch,
            d_cip=int(cip_cfg.get("d_cip", 192)),
            n_heads=int(cip_cfg.get("n_heads", 4)),
            dropout=float(cip_cfg.get("dropout", 0.1)),
            pos_weight=float(cip_cfg.get("pos_weight", 6.0)),
            rs_loss_weight=float(cip_cfg.get("rs_loss_weight", 1.0)),
            decode_align=bool(cip_cfg.get("decode_align", True)),
            fusion_weight=float(cip_cfg.get("fusion_weight", 0.65)),
            vocab=tokenizer.itos,
        )
        cip_loss_w = float(cip_cfg.get("loss_weight", 0.75))

    model = OCSRModel(
        encoder, SmilesDecoder(dec), tokenizer, stereo_head, loss_w, atom_cip_head, cip_loss_w
    )
    if m["encoder"]["type"] in _ESCNN_ENCODERS:
        # escnn caches SingleBlockBasisExpansion globally per process; ensure shared
        # sampled_basis buffers match the newly constructed CPU parameters.
        model.cpu()
    return model


# escnn caches expanded filters as buffers only in eval mode (and a freshly built R2Conv holds a
# zero placeholder). They are derived from the weights, so they are never part of the saved state.
_ESCNN_CACHE_SUFFIXES = (".filter", ".expanded_bias")


def load_model_state(model: nn.Module, state: dict) -> None:
    """Load a checkpoint saved in either train or eval mode (escnn-safe, otherwise strict)."""
    was_training = model.training
    model.train()  # drops escnn's cached filters so that the key sets agree
    state = {k: v for k, v in state.items() if not k.endswith(_ESCNN_CACHE_SUFFIXES)}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith(_ESCNN_CACHE_SUFFIXES)]
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")
    if not was_training:
        model.eval()


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def initialize_finetune(model: OCSRModel, checkpoint: dict) -> None:
    """Load pretrained weights into an expanded vocabulary and/or longer decoder ``max_len``.

    Optimizer/scheduler/step are intentionally fresh; exact resume remains the
    Trainer's separate last.pt path. Tied token/output rows and 1D decoder
    sequence positions may grow while preserving the pretrained prefix; a newly
    enabled ``stereo_head`` keeps its fresh initialization if absent from ``checkpoint``.
    """
    old_vocab = checkpoint["vocab"]
    if model.tokenizer.itos[: len(old_vocab)] != old_vocab:
        raise ValueError("Fine-tuning vocabulary must preserve the checkpoint vocabulary prefix")
    state = dict(checkpoint["model"])
    current = model.state_dict()
    for key in ("decoder.tok.weight", "decoder.head.weight"):
        old, new = state[key], current[key]
        if old.shape[1:] != new.shape[1:] or old.shape[0] != len(old_vocab):
            raise ValueError(f"Incompatible pretrained token matrix: {key}")
        expanded = new.clone()
        expanded[: len(old_vocab)].copy_(old)
        state[key] = expanded
    if "decoder.pos.weight" in state:
        old_pos, new_pos = state["decoder.pos.weight"], current["decoder.pos.weight"]
        if old_pos.shape[1:] != new_pos.shape[1:] or old_pos.shape[0] > new_pos.shape[0]:
            raise ValueError(
                f"Incompatible decoder.pos.weight shape {tuple(old_pos.shape)} -> "
                f"{tuple(new_pos.shape)}"
            )
        if old_pos.shape[0] < new_pos.shape[0]:
            expanded_pos = new_pos.clone()
            expanded_pos[: old_pos.shape[0]].copy_(old_pos)
            state["decoder.pos.weight"] = expanded_pos
    if model.stereo_head is not None:
        for k, v in current.items():
            if k.startswith("stereo_head.") and k not in state:
                state[k] = v
    if model.atom_cip_head is not None:
        for k, v in current.items():
            if k.startswith("atom_cip_head.") and k not in state:
                state[k] = v
        model.atom_cip_head.set_vocab(model.tokenizer.itos)
    load_model_state(model, state)
