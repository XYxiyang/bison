"""Zero-initialized chemical-feature residual inside DLM condition tokens."""
from __future__ import annotations

import torch
from torch import nn


class UniMolConditionFusion(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim, elementwise_affine=False),
            nn.Linear(input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, chemical_cls: torch.Tensor):
        if chemical_cls.ndim != 2:
            raise ValueError("chemical CLS features must be a matrix")
        return self.network(chemical_cls.float())


def attach_unimol_fusion(dlm, *, input_dim=512, hidden_dim=256):
    if dlm.separate_effect_path or hasattr(dlm, "unimol_fusion"):
        raise ValueError("fusion requires a plain DLM without existing fusion/effect modules")
    anchor = next(dlm.compound.parameters())
    dlm.unimol_fusion = UniMolConditionFusion(
        input_dim, hidden_dim, dlm.morgan_tokens * dlm.token.embedding_dim,
    ).to(device=anchor.device, dtype=anchor.dtype)
    return dlm.unimol_fusion
