"""PyTorch models for sequence-to-methylation prediction.

Two input paths per PIX-5240:

- ``SequenceCNN``: one-hot (4, L) -> dilated 1D conv stack -> scalar
  head read out at each observed CpG index.
- ``EmbeddingHeadModel``: frozen per-position embeddings (e.g. from a
  DNA language model) -> small trainable head -> per-CpG beta. The LM
  itself is an ops-gated download; this model consumes whatever
  embedding tensor the caller supplies.
"""

from __future__ import annotations

import torch
from torch import nn


def masked_beta_loss(
    pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, *, eps: float = 1e-8
) -> torch.Tensor:
    """Coverage-aware masked MSE over beta values in [0, 1].

    ``weight`` is per-observation coverage: 0 masks the site out
    entirely; fractional coverage downweights noisy calls. Returns NaN
    only if every weight is zero.
    """
    w = weight.clamp(min=0.0)
    denom = w.sum()
    if denom <= eps:
        return pred.sum() * float("nan")
    se = (pred - target) ** 2
    return (se * w).sum() / denom


class SequenceCNN(nn.Module):
    """One-hot sequence -> per-CpG beta predictions.

    Args:
        window_len: expected input length L (one-hot is 4 x L).
        channels: conv channel widths per block.
        kernel: conv kernel size.
        dilation: dilation per block (exponential context growth).
    """

    def __init__(
        self,
        *,
        window_len: int = 2000,
        channels: tuple[int, ...] = (64, 128, 256),
        kernel: int = 9,
        dilation_growth: int = 2,
    ) -> None:
        super().__init__()
        self.window_len = window_len
        layers: list[nn.Module] = []
        in_ch = 4
        dil = 1
        for out_ch in channels:
            pad = (kernel - 1) * dil // 2
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel, padding=pad, dilation=dil),
                nn.BatchNorm1d(out_ch),
                nn.GELU(),
            ]
            in_ch = out_ch
            dil *= dilation_growth
        self.trunk = nn.Sequential(*layers)
        # head sees both the local context at the CpG and a global
        # window summary: composition statistics (CG count, GC, motif
        # density) are window-level quantities a local receptive field
        # cannot compute on its own
        self.local_proj = nn.Conv1d(in_ch, in_ch // 2, 1)
        self.global_proj = nn.Conv1d(in_ch, in_ch // 2, 1)
        self.head = nn.Linear(in_ch, 1)

    def forward(self, one_hot: torch.Tensor, cpg_index: torch.Tensor) -> torch.Tensor:
        """one_hot: (B, 4, L); cpg_index: (B,) long -> predictions (B,)."""
        feat = self.trunk(one_hot)  # (B, C, L)
        b, _, length = feat.shape
        idx = cpg_index.clamp(0, length - 1).view(b, 1, 1)
        local = self.local_proj(feat)  # (B, C/2, L)
        loc = local.gather(2, idx.expand(-1, local.shape[1], -1)).squeeze(2)  # (B, C/2)
        glob = self.global_proj(feat).mean(dim=2)  # (B, C/2)
        return torch.sigmoid(self.head(torch.cat([loc, glob], dim=1)).squeeze(-1))


class EmbeddingHeadModel(nn.Module):
    """Frozen per-position embeddings -> trainable per-CpG head.

    The embedding extractor (DNA LM, k-mer model, ...) is upstream and
    frozen; only ``head`` trains. ``embed_dim`` is whatever the caller
    supplies per position.
    """

    def __init__(self, *, embed_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.head = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, embeddings: torch.Tensor, cpg_index: torch.Tensor) -> torch.Tensor:
        """embeddings: (B, L, D); cpg_index: (B,) -> predictions (B,)."""
        b, length, _ = embeddings.shape
        idx = cpg_index.clamp(0, length - 1)
        pos = embeddings[torch.arange(b, device=embeddings.device), idx]  # (B, D)
        return torch.sigmoid(self.head(pos).squeeze(-1))
