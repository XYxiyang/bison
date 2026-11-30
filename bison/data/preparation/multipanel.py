"""Two additions to `SlotTokenizer` aimed at what actually broke the 5-panel run.

Measured failure: adding sci-Plex to Tahoe is harmless (codebook 11,906/15,360,
OP3 pearson 0.5780 vs 0.5792), but adding the three DRUG-seq panels collapses the
codebook to 518/15,360 and drops Tahoe's own variance-explained from 0.780 to
0.435 -- while novartis reaches 0.751, the highest of any panel. The model is not
failing to learn; it is reallocating onto three mutually similar, single-context,
low-variance panels that hold 62% of the sampling weight.

So the two levers are:

  * `PanelScaler` -- put every panel's residual on the same scale before the
    encoder and undo it after the decoder, so "quiet" stops meaning "easy". The
    scale is estimated from control rows only. Controls are training-only under
    the OP3 protocol and carry no treated response, so the same statistic is
    computable on the held-out panel without leaking anything.
  * `PanelConditionedTokenizer` -- give the model an explicit panel token so that
    panel identity has somewhere to live other than the codebook. The token is
    concatenated as an extra sequence element on both sides, never broadcast-added
    onto the slots: adding a side vector to every slot query is exactly the bug
    that produced rank-1 slot collapse in the previous implementation
    (`flextok.py:169`, slot cosine 0.994).

The held-out panel is unseen at training time, so it gets a reserved UNKNOWN panel
id. That id is trained by randomly substituting it during training
(`panel_dropout`), which is what stops it from being an untrained embedding at
evaluation time.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


from bison.tokenizers.slotfsq import SlotTokenizer  # noqa: E402


class PanelScaler:
    """Per-panel residual scale estimated from control rows only."""

    def __init__(self, panels, floor: float = 1e-3) -> None:
        self.scale = {}
        for panel in panels:
            residual = panel.values - panel.baseline[panel.context]
            control = residual[panel.is_control]
            if len(control) < 2:
                raise RuntimeError(f"panel {panel.name} has too few controls to scale")
            self.scale[panel.name] = max(float(control.std()), floor)
        self.reference = float(np.mean(list(self.scale.values())))

    def factor(self, name: str) -> float:
        """Multiplier applied to a panel's residual before encoding.

        Normalised to the mean control scale rather than to 1.0 so the absolute
        size of the encoder's input, and therefore the loss, stays where the
        single-panel recipe was tuned.
        """
        return self.reference / self.scale[name]

    def summary(self) -> dict:
        return {
            "control_residual_std": dict(self.scale),
            "reference_scale": self.reference,
            "factors": {name: self.factor(name) for name in self.scale},
        }


class PanelConditionedTokenizer(SlotTokenizer):
    """`SlotTokenizer` plus a panel token on the encoder and decoder sequences."""

    def __init__(self, *, n_panels: int, **kwargs) -> None:
        super().__init__(**kwargs)
        # One extra row for the reserved UNKNOWN id used by the held-out panel.
        self.n_panels = n_panels
        self.unknown_panel = n_panels
        dim = self.slots.shape[1]
        self.panel_embed = nn.Embedding(n_panels + 1, dim)
        nn.init.normal_(self.panel_embed.weight, std=1.0 / dim**0.5)

    def _panel_token(self, panel_id: int, batch: int, device) -> torch.Tensor:
        index = torch.full((batch,), int(panel_id), dtype=torch.long, device=device)
        return self.panel_embed(index).unsqueeze(1)

    def encode(self, gene_ids, values, panel_id: int, return_slots: bool = False, side=None):
        tokens = self.genes(gene_ids, values, side)
        tokens = torch.cat([self._panel_token(panel_id, values.shape[0], values.device), tokens], dim=1)
        slots = self.slots.unsqueeze(0).expand(values.shape[0], -1, -1)
        for depth, cross in enumerate(self.encoder_cross):
            slots = cross(slots, tokens)
            if depth < len(self.encoder_self):
                slots = self.encoder_self[depth](slots)
        code = self.to_code(slots)
        quantized = self.quantizer(code) if self.quantizer else code
        return (quantized, slots, code) if return_slots else quantized

    def decode(self, code, query_ids, panel_id: int, side=None):
        memory = self.from_code(code) + self.slot_position
        memory = torch.cat([memory, self._panel_token(panel_id, code.shape[0], code.device)], dim=1)
        queries = self.genes.query(query_ids, code.shape[0], side)
        for block in self.decoder_cross:
            queries = block(queries, memory)
        return self.readout(self.readout_norm(queries)).squeeze(-1)

    def forward(self, gene_ids, values, query_ids, panel_id: int, code_threshold=None, side=None):
        # Needed so DDP can drive a full iteration through `__call__`; calling
        # `encode`/`decode` directly bypasses the reducer's per-iteration setup.
        if code_threshold is None:
            return self.decode(
                self.encode(gene_ids, values, panel_id, side=side).float(),
                query_ids, panel_id, side=side,
            )
        # FSQ bounds the code with tanh, and rounding is straight-through, so the
        # encoder is rewarded for pushing |code| past the point where tanh is
        # flat: the digits stop moving under jitter. Once there the gradient
        # through tanh is ~0 and the slot cannot come back, which spends the rate
        # without spending the bits. Returning the pre-tanh code lets the caller
        # hold it inside the range where every level is still reachable.
        quantized, _, code = self.encode(
            gene_ids, values, panel_id, return_slots=True, side=side
        )
        output = self.decode(quantized.float(), query_ids, panel_id, side=side)
        excess = (code.abs() - code_threshold).clamp(min=0)
        return output, (excess ** 2).mean(), code.detach().abs().mean()
