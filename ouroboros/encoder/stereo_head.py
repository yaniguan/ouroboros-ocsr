"""Spatial 2D stereochemistry auxiliary head over image encoder feature maps.

Predicts a 4-channel heatmap ``[B, 4, H_g, W_g]`` aligned with the encoder's spatial grid:
  0: ``chiral_R``         - CIP (R) tetrahedral stereocenters
  1: ``chiral_S``         - CIP (S) tetrahedral stereocenters
  2: ``wedge_dash_bond``  - solid wedge or dashed hash bond midpoints
  3: ``ez_double_bond``   - stereogenic (E)/(Z) double-bond midpoints

Exact ``C_4`` spatial equivariance contract:
  * ``_Rot90SymmetricConv3`` projects its ``3x3`` kernel onto the ``C_4``-invariant subspace
    ``W_sym = 0.25 * ((W + rot90(W, 2)) + (rot90(W, 1) + rot90(W, 3)))`` on every ``forward``
    call (both at initialization and after arbitrary optimizer updates), followed by pointwise
    ``GELU`` and a ``1x1`` convolution.
  * When given per-cell rotation-invariant scalar channels ``f`` (where a 90-degree image
    rotation acts purely as ``torch.rot90(f, k, dims=(-2, -1))`` without channel permutation),
    ``SpatialStereoHead(rot90(f, k)) == rot90(SpatialStereoHead(f), k)`` holds to float32
    precision. ``SteerableEncoder`` and ``ExportedSteerableEncoder`` satisfy this contract
    because ``EncoderOutput.spatial`` is produced after ``C_N`` group/orbit pooling and ``1x1``
    projection. For unpooled regular-representation fiber maps ``[B, F * N, H_g, W_g]``, pass
    ``orbit_size=N`` so fiber orbits are mean-pooled to ``C_N``-invariant scalars first.
    (Attaching the head to the non-equivariant ``BaselineEncoder`` does not make the overall
    pipeline rotation-equivariant.)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

STEREO_CHANNELS = ("chiral_R", "chiral_S", "wedge_dash_bond", "ez_double_bond")


@dataclass
class StereoHeadConfig:
    enabled: bool = False
    hidden: int = 128
    out_channels: int = 4
    pos_weight: float = 8.0
    loss_weight: float = 0.5
    feedback: bool = False
    feedback_detach: bool = False


class _Rot90SymmetricConv3(nn.Conv2d):
    """3x3 Conv2d with dynamic C_4 kernel symmetrization in every forward pass."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(in_ch, out_ch, kernel_size=3, padding=1)
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        nn.init.zeros_(self.bias)

    def symmetric_weight(self) -> torch.Tensor:
        w = self.weight
        w02 = w + torch.rot90(w, 2, dims=(-2, -1))
        w13 = torch.rot90(w, 1, dims=(-2, -1)) + torch.rot90(w, 3, dims=(-2, -1))
        return 0.25 * (w02 + w13)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._conv_forward(x, self.symmetric_weight(), self.bias)


def _rot90_symmetric_conv3(in_ch: int, out_ch: int) -> nn.Conv2d:
    """Return a 3x3 Conv2d whose effective filter is strictly C_4-symmetric."""
    return _Rot90SymmetricConv3(in_ch, out_ch)


class SpatialStereoHead(nn.Module):
    """Lightweight C_4-equivariant 2-layer head mapping ``[B, D, H_g, W_g] -> [B, 4, H_g, W_g]``."""

    def __init__(
        self,
        d_model: int,
        hidden: int = 128,
        out_channels: int = 4,
        pos_weight: float = 8.0,
        orbit_size: int = 1,
        feedback_dim: int | None = None,
        feedback_detach: bool = False,
    ):
        """When ``feedback_dim`` is set, ``forward_with_memory`` returns a zero-initialized
        ``[B, H_g * W_g, feedback_dim]`` residual token projection so the decoder can read
        predicted 2D stereo evidence directly via cross-attention."""
        super().__init__()
        if orbit_size < 1 or d_model % orbit_size != 0:
            raise ValueError(f"orbit_size={orbit_size} must be >= 1 and divide d_model={d_model}")
        self.d_model = d_model
        self.orbit_size = int(orbit_size)
        self.out_channels = out_channels
        self.pos_weight = float(pos_weight)
        in_ch = d_model // self.orbit_size
        self.net = nn.Sequential(
            _rot90_symmetric_conv3(in_ch, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, out_channels, kernel_size=1),
        )
        # Prior bias around -2.2 (~0.10 foreground probability) stabilizes early sparse heatmap loss
        nn.init.constant_(self.net[-1].bias, -2.2)
        self.feedback = None
        self.feedback_detach = bool(feedback_detach)
        if feedback_dim:
            self.feedback = nn.Conv2d(hidden + out_channels, int(feedback_dim), kernel_size=1)
            nn.init.zeros_(self.feedback.weight)
            nn.init.zeros_(self.feedback.bias)

    def _grid_input(self, spatial: torch.Tensor) -> torch.Tensor:
        if spatial.ndim != 4:
            raise ValueError(
                f"Expected 4D spatial map [B, D, H, W], got shape {tuple(spatial.shape)}"
            )
        if self.orbit_size > 1:
            b, c, h, w = spatial.shape
            if c != self.d_model:
                raise ValueError(f"Expected {self.d_model} channels, got {c}")
            spatial = spatial.view(b, c // self.orbit_size, self.orbit_size, h, w).mean(dim=2)
        return spatial

    def forward(self, spatial: torch.Tensor) -> torch.Tensor:
        return self.net(self._grid_input(spatial))

    def forward_features(
        self, spatial: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return ``(heatmap_logits, stereo_hidden, memory_tokens)``."""
        hidden = self.net[1](self.net[0](self._grid_input(spatial)))
        logits = self.net[2](hidden)
        if self.feedback is None:
            return logits, hidden, None
        feats = torch.cat([hidden, torch.sigmoid(logits.float()).to(hidden.dtype)], dim=1)
        if self.feedback_detach:
            feats = feats.detach()
        return logits, hidden, self.feedback(feats).flatten(2).transpose(1, 2)

    def forward_with_memory(
        self, spatial: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(heatmap_logits, memory_tokens)``; memory is None when feedback is off."""
        logits, _, memory = self.forward_features(spatial)
        return logits, memory

    def loss(self, spatial: torch.Tensor, target_heatmaps: torch.Tensor) -> torch.Tensor:
        """Positive-weighted binary cross-entropy against soft target heatmaps in ``[0, 1]``."""
        return self.loss_from_logits(self.forward(spatial), target_heatmaps)

    def loss_from_logits(self, logits: torch.Tensor, target_heatmaps: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        targets = target_heatmaps.to(device=logits.device, dtype=torch.float32)
        if targets.shape[-2:] != logits.shape[-2:]:
            targets = F.interpolate(
                targets, size=logits.shape[-2:], mode="bilinear", align_corners=False
            )
        targets = targets.clamp(0.0, 1.0)
        weights = 1.0 + (self.pos_weight - 1.0) * targets
        return F.binary_cross_entropy_with_logits(logits, targets, weight=weights)

    @torch.no_grad()
    def predict_probs(self, spatial: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(spatial))


__all__ = ["STEREO_CHANNELS", "SpatialStereoHead", "StereoHeadConfig"]
