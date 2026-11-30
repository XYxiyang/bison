"""A trainable structure-similarity correction inside the DLM conditioner.

Anchors contain TRAIN molecular fingerprints only, never expression responses.
The correction modifies condition tokens, not decoded expression predictions.
"""
from __future__ import annotations

import torch
from torch import nn


class TanimotoResidualConditioner(nn.Module):
    def __init__(self, base: nn.Module, anchors: torch.Tensor, output_dim: int, power: int):
        super().__init__()
        if power not in (1, 2):
            raise ValueError("kernel power must be one or two")
        if anchors.ndim != 2 or len(anchors) < 1:
            raise ValueError("anchors must be nonempty molecular fingerprints")
        if not bool(((anchors == 0) | (anchors == 1)).all()):
            raise ValueError("anchors must contain binary Morgan bits")
        self.base = base
        self.base.requires_grad_(False)
        self.register_buffer("anchors", anchors.detach().float().clone())
        self.power = power
        self.correction = nn.Linear(len(anchors), output_dim, bias=False).to(anchors.device)
        nn.init.zeros_(self.correction.weight)

    def features(self, fingerprints: torch.Tensor) -> torch.Tensor:
        fingerprints = fingerprints.float()
        overlap = fingerprints @ self.anchors.T
        union = fingerprints.sum(-1, keepdim=True) + self.anchors.sum(-1) - overlap
        return (overlap / union.clamp_min(1)).pow(self.power)

    def forward(self, fingerprints: torch.Tensor) -> torch.Tensor:
        return self.base(fingerprints) + self.correction(self.features(fingerprints))


def training_compound_ids(panels) -> list[int]:
    """Select anchors only from TRAIN rows, including observed vehicle controls."""
    selected: set[int] = set()
    for panel in panels:
        rows = panel.rows
        if not bool((panel.partition[rows] == "train").all()):
            raise ValueError("kernel anchors may only come from TRAIN panels")
        selected.update(int(value) for value in panel.compound[rows])
    if not selected:
        raise ValueError("no training compounds for molecular kernel")
    return sorted(selected)
