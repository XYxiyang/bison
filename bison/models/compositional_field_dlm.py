"""Scratch DLM with a compositional chemical field in categorical log-probability.

The denoising transformer sees noisy FSQ tokens and observed control state, but
not treatment chemistry. A learned state-gated linear Morgan map adds a field
only at the categorical readout. At fixed tokens/state the logits are affine in
the fingerprint difference. No response lookup, fitted predictor, expression
head, tokenizer adaptation, or checkpoint initialization is used.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from bison.models.models import ChainedDigitHead, ReferenceSetEncoder, timestep_embedding
from bison.models.structured_scratch_dlm import (
    StructuredAdaptiveControlMaskedDLM, StructuredScratchDLM,
)


class FieldReadout(nn.Module):
    def __init__(self, dim, level, field_offset, mode, baseline=None):
        super().__init__()
        self.dim, self.level, self.field_offset, self.mode = dim, level, field_offset, mode
        if mode == "categorical":
            self.baseline = baseline if baseline is not None else nn.Linear(dim, level)
        elif mode == "ordinal":
            self.baseline = nn.Linear(dim, 2)
            coordinate = (torch.arange(level).float() - level // 2) / (level // 2)
            self.register_buffer("coordinate", coordinate)
        else:
            raise ValueError("unknown compositional field readout")

    def forward(self, packed):
        state, field = packed[..., :self.dim], packed[..., self.dim:]
        baseline = self.baseline(state)
        if self.mode == "categorical":
            return baseline + field[..., self.field_offset:self.field_offset + self.level]
        # Discrete quadratic exponential family on the ORIGINAL FSQ values.
        # Chemistry changes the linear natural parameter, not the precision.
        # Ordinary categorical CE and sampling still operate on all levels.
        location = baseline[..., :1] + field[..., self.field_offset:self.field_offset + 1]
        precision = F.softplus(baseline[..., 1:2].float()) + 1e-4
        return location.float() * self.coordinate - precision * self.coordinate.square()


class FieldDigitHead(ChainedDigitHead):
    def __init__(self, dim, levels, mode):
        super().__init__(dim, levels, chained=False)
        old = self.readouts
        offset, readouts = 0, []
        for index, level in enumerate(levels):
            readouts.append(FieldReadout(dim, level, offset, mode, baseline=old[index]))
            offset += level if mode == "categorical" else 1
        self.readouts = nn.ModuleList(readouts)
        self.field_width = offset
        self.field_mode = mode


class CompositionalFieldDLM(StructuredScratchDLM):
    def __init__(self, *, field_mode, **kwargs):
        if kwargs.get("chemical_route") != "factorized" or kwargs.get("digit_head") != "independent":
            raise ValueError("field DLM requires factorized conditioning and independent FSQ digits")
        super().__init__(**kwargs)
        dim = self.token.embedding_dim
        # Isolate the new modules so shared initialization remains identical.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((torch.initial_seed() + 1_010_327) % (2**63))
            self.head = FieldDigitHead(dim, kwargs["levels"], field_mode)
            self.effect_feature_factors = nn.Parameter(
                torch.randn(self.chemical_rank, self.head.field_width) / math.sqrt(self.head.field_width)
            )
        self.field_mode = field_mode

    def hidden(self, noisy_ids, t, morgan, scalars, reference_tokens,
               drop_condition=None, control_morgan=None, unimol_cls=None,
               unimol_atoms=None, unimol_atom_mask=None, control_code=None):
        if any(value is not None for value in (unimol_cls, unimol_atoms, unimol_atom_mask, control_code)):
            raise ValueError("field DLM has no external chemical/control encoder")
        if noisy_ids.ndim != 2 or noisy_ids.shape[1] != self.slots:
            raise ValueError("wrong token slot shape")
        if reference_tokens.shape[0] != noisy_ids.shape[0] or morgan.shape[0] != noisy_ids.shape[0]:
            raise ValueError("unaligned DLM inputs")
        field = self.chemical_effect(morgan, scalars, reference_tokens, control_morgan, drop_condition)
        scalar = self.scalars(self._control_scalars(scalars).float()).unsqueeze(1)
        memory = torch.cat([scalar, self.reference_projection(reference_tokens)], dim=1)
        slots = self.token(noisy_ids) + self.slot_position.unsqueeze(0)
        slots = slots + self.time(timestep_embedding(t, slots.shape[-1])).unsqueeze(1)
        for block in self.blocks:
            slots = block(slots, memory)
        # Packing, not mutable cached state: CFG and concurrent calls carry their
        # own chemical field, and the readout never feeds it back into the prior.
        return torch.cat([self.output_norm(slots), field.to(slots.dtype)], dim=-1)


class CompositionalFieldModel(StructuredAdaptiveControlMaskedDLM):
    def __init__(self, *, field_mode, identity_weight, levels, slots, morgan_bits,
                 scalar_features, dim=256, heads=8, blocks=4, morgan_tokens=4,
                 compound_bottleneck=0, reference_tokens=4, reference_blocks=2,
                 digit_head="independent", guidance_scope="perturbation",
                 reference_feature_channels=(0, 1, 2, 3, 4), input_embedding="coordinates",
                 chemical_route="factorized", chemical_rank=32,
                 separate_effect_path=False, control_slots=0, reference_gain=False,
                 unimol_dim=512, unimol_query_tokens=4, control_dz=8,
                 reference_gain_span=1.0, reference_gain_mode="gene"):
        nn.Module.__init__(self)
        if separate_effect_path or control_slots or reference_gain or compound_bottleneck:
            raise ValueError("field model forbids other predictor/encoder/adaptation branches")
        if input_embedding != "coordinates" or identity_weight.ndim != 2:
            raise ValueError("field model requires existing FSQ geometry and gene identities")
        identity = nn.Embedding.from_pretrained(identity_weight.detach().float().clone(), freeze=True)
        self.reference_feature_channels = tuple(reference_feature_channels)
        self.reference = ReferenceSetEncoder(identity, identity_dim=identity_weight.shape[1],
            feature_dim=len(self.reference_feature_channels), dim=dim, tokens=reference_tokens,
            heads=heads, blocks=reference_blocks)
        self.dlm = CompositionalFieldDLM(field_mode=field_mode, codebook=math.prod(levels),
            levels=levels, slots=slots, morgan_bits=morgan_bits, scalar_features=scalar_features,
            reference_dim=dim, dim=dim, heads=heads, blocks=blocks, morgan_tokens=morgan_tokens,
            compound_bottleneck=0, digit_head=digit_head, guidance_scope=guidance_scope,
            input_embedding=input_embedding, chemical_route=chemical_route, chemical_rank=chemical_rank)
        self.reference_gain = None
