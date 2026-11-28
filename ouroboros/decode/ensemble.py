"""Batched ensemble + test-time augmentation (TTA) decoding over OCSR models."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from ouroboros.decode.rerank import Candidate, choose, ensemble_rank, max_view_rank
from ouroboros.model import OCSRModel

ROT4_KS = (0, 1, 2, 3)


def tta_pad(images: torch.Tensor, scale: float = 0.9) -> torch.Tensor:
    """Shrink the whole image to ``scale`` and recentre it on a white (zero-ink) canvas."""
    h_in, w_in = images.shape[-2:]
    h, w = max(1, round(h_in * scale)), max(1, round(w_in * scale))
    small = F.interpolate(
        images.float(), size=(h, w), mode="bilinear", align_corners=False, antialias=True
    )
    out = torch.zeros_like(images)
    top, left = (h_in - h) // 2, (w_in - w) // 2
    out[..., top : top + h, left : left + w] = small.clamp(0.0, 1.0).to(images.dtype)
    return out


def tta_sharpen(images: torch.Tensor) -> torch.Tensor:
    """PIL unsharp mask on the grayscale rendering of each single-channel ink image."""
    out = []
    for img in images.detach().float().cpu():
        gray = ((1.0 - img[0].clamp(0.0, 1.0)) * 255.0).round().to(torch.uint8).numpy()
        sharp = Image.fromarray(gray, "L").filter(
            ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3)
        )
        out.append(1.0 - torch.from_numpy(np.array(sharp, dtype=np.float32)) / 255.0)
    return torch.stack(out)[:, None].to(images.device, images.dtype)


def tta_rot4(images: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Four exact 90-degree pixel-permutation views (``k = 0, 1, 2, 3`` via ``torch.rot90``)."""
    return tuple(images if k == 0 else torch.rot90(images, k=k, dims=(-2, -1)) for k in ROT4_KS)


TTA = {"pad": tta_pad, "sharpen": tta_sharpen, "rot4": tta_rot4}


def _expand_views(images: torch.Tensor, tta: list[str]) -> list[torch.Tensor]:
    views = [images]
    for name in tta:
        if name == "rot4":
            views.extend(tta_rot4(images)[1:])
        else:
            views.append(TTA[name](images))
    return views


def predict_rot4(
    model: OCSRModel,
    images: torch.Tensor,
    *,
    beam: int = 1,
    prefer_valid: bool = False,
    length_penalty: float = 1.0,
) -> list[tuple[str, list[Candidate], list[str]]]:
    """Decode all four 90-degree views and select the MAXIMUM single-view normalized log-prob.

    Returns ``(best_smiles, ranked_candidates, per_view_top1_smiles)`` for each image in the batch.
    Sideways views are never averaged into upright view scores.
    """
    views = tta_rot4(images)
    n = images.shape[0]
    if beam == 1 and hasattr(model, "generate_with_logprob"):
        per_view_raw = [
            model.generate_with_logprob(v, length_penalty=length_penalty) for v in views
        ]
        already_norm = True
        nbest = [
            [[(smi, norm_lp)] for smi, _sum_lp, norm_lp in view_out]
            for view_out in per_view_raw
        ]
    else:
        nbest = [model.generate_nbest(v, beam_size=beam) for v in views]
        already_norm = False

    out: list[tuple[str, list[Candidate], list[str]]] = []
    for i in range(n):
        cands_i = [per_v[i] for per_v in nbest]
        ranked = max_view_rank(
            cands_i,
            length_penalty=length_penalty,
            already_normalized=already_norm,
        )
        pred = choose(ranked)[0] if prefer_valid else ranked[0][0]
        view_preds = [
            (choose(c)[0] if prefer_valid else max(c, key=lambda item: item[1])[0])
            for c in cands_i
        ]
        out.append((pred, ranked, view_preds))
    return out


def predict_batch(
    models: list[OCSRModel],
    images: torch.Tensor,
    beam: int,
    tta: list[str],
    prefer_valid: bool,
    diagnostics: list | None = None,
) -> list[tuple[str, list[Candidate]]]:
    """Per image: ``(prediction, ranked pooled candidates)`` over all (model, view) sources."""
    if len(models) == 1 and tta == ["rot4"]:
        rot_out = predict_rot4(models[0], images, beam=beam, prefer_valid=prefer_valid)
        if diagnostics is not None:
            for _pred, _ranked, view_preds in rot_out:
                diagnostics.append(view_preds)
        return [(pred, ranked) for pred, ranked, _ in rot_out]

    views = _expand_views(images, tta)
    use_max_over_views = "rot4" in tta
    sources = [(m, x) for m in models for x in views]
    nbest = [m.generate_nbest(x, beam_size=beam) for m, x in sources]  # [source][image]
    n = images.shape[0]
    if use_max_over_views:
        # Score within each view (averaging across models only on the SAME view), then take max
        # across views so sideways rotations never dilute upright log-probabilities.
        n_views = len(views)
        per_view_ranked: list[list[list[Candidate]]] = [[] for _ in range(n_views)]
        for v_idx, view in enumerate(views):
            view_nbest = [nbest[m_idx * n_views + v_idx] for m_idx in range(len(models))]
            view_rescored: list[dict[str, list[float]]] = [{} for _ in range(n)]
            if len(models) > 1:
                flat = [
                    (i, s)
                    for i in range(n)
                    for s in dict.fromkeys(s for per_m in view_nbest for s, _ in per_m[i])
                ]
                idx, smiles = [i for i, _ in flat], [s for _, s in flat]
                per_model = [m.score_smiles(view, smiles, image_index=idx).tolist() for m in models]
                for j, (i, s) in enumerate(flat):
                    view_rescored[i][s] = [scores[j] for scores in per_model]
            for i in range(n):
                per_view_ranked[v_idx].append(
                    ensemble_rank([per_m[i] for per_m in view_nbest], view_rescored[i])
                )
        out = []
        for i in range(n):
            ranked = max_view_rank(
                [per_view_ranked[v_idx][i] for v_idx in range(n_views)],
                already_normalized=True,
            )
            pred = choose(ranked)[0] if prefer_valid else ranked[0][0]
            if diagnostics is not None:
                predictions = []
                for per_src in nbest:
                    if prefer_valid:
                        predictions.append(choose(per_src[i])[0])
                    else:
                        predictions.append(max(per_src[i], key=lambda c: c[1])[0])
                diagnostics.append(predictions)
            out.append((pred, ranked))
        return out

    rescored: list[dict[str, list[float]]] = [{} for _ in range(n)]
    if len(sources) > 1:  # a single source's beam scores are already its own log probs
        flat = [
            (i, s)
            for i in range(n)
            for s in dict.fromkeys(s for per_src in nbest for s, _ in per_src[i])
        ]
        idx, smiles = [i for i, _ in flat], [s for _, s in flat]
        per_source = [m.score_smiles(x, smiles, image_index=idx).tolist() for m, x in sources]
        for j, (i, s) in enumerate(flat):
            rescored[i][s] = [scores[j] for scores in per_source]
    out = []
    for i in range(n):
        ranked = ensemble_rank([per_src[i] for per_src in nbest], rescored[i])
        pred = choose(ranked)[0] if prefer_valid else ranked[0][0]
        if diagnostics is not None:
            predictions = []
            for per_src in nbest:
                if prefer_valid:
                    predictions.append(choose(per_src[i])[0])
                else:
                    predictions.append(max(per_src[i], key=lambda c: c[1])[0])
            diagnostics.append(predictions)
        out.append((pred, ranked))
    return out
