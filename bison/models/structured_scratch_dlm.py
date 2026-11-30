"""Unlaunched scratch-only denoiser prototypes; existing FSQ tokenizer is unchanged.

Two separable hypotheses: preserve FSQ coordinate geometry at the input, and
replace molecular prefix tokens with a shared low-rank chemical/state interaction
injected into every denoising block. Neither path predicts expression outside the
categorical DLM. No fitted response table, external predictor, or checkpoint load.
This module is deliberately separate from all live phase-4 source files.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from bison.models.models import (
    AdaptiveControlMaskedDLM, ReferenceSetEncoder, V2MaskedDLM, timestep_embedding,
)


class FSQGeometryEmbedding(nn.Module):
    """Embed the existing integer vocabulary through its actual FSQ coordinates.

    The extra mask row has a separate trainable vector, not an imputed FSQ code.
    Lookup buffers are derived solely from the quantizer levels, never expression.
    """

    def __init__(self, levels: list[int], dim: int, *, mask_weight=None):
        super().__init__()
        if len(levels) < 2 or any(type(level) is not int or level < 2 for level in levels):
            raise ValueError("FSQ levels must be at least two integer radices >= 2")
        if dim < 1:
            raise ValueError("embedding dimension must be positive")
        self.levels = tuple(levels)
        self.codebook = math.prod(levels)
        self.mask_id = self.codebook
        self.num_embeddings = self.codebook + 1
        self.embedding_dim = dim
        basis, running = [], 1
        for level in reversed(levels):
            basis.append(running)
            running *= level
        radix = torch.tensor(levels, dtype=torch.long)
        digits = (torch.arange(self.codebook)[:, None] // torch.tensor(basis[::-1])) % radix
        coordinates = (digits - radix // 2).float() / (radix // 2)
        coordinates = torch.cat([coordinates, torch.zeros(1, len(levels))])
        self.register_buffer("coordinates", coordinates)
        self.projection = nn.Sequential(
            nn.Linear(len(levels), dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim)
        )
        if mask_weight is None:
            mask_weight = torch.randn(dim)
        if mask_weight.shape != (dim,):
            raise ValueError("mask vector has the wrong shape")
        self.mask_weight = nn.Parameter(mask_weight.detach().clone())

    def forward(self, ids):
        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("FSQ input ids must be integer tensors")
        # embedding rejects negative/out-of-range IDs instead of modular wrap.
        coordinates = F.embedding(ids, self.coordinates)
        projected = self.projection(coordinates)
        return torch.where((ids == self.mask_id).unsqueeze(-1), self.mask_weight, projected)


class StructuredScratchDLM(V2MaskedDLM):
    """A single categorical denoiser with optional compositional conditioning.

    prefix/joint is an exact constructor/forward regression control for V2.
    factorized has no original molecular MLP: chemical information enters only
    through a linear fingerprint map and shared state-gated slot/feature factors.
    All nonlinear token prediction still occurs inside the learned DLM blocks.
    """

    def __init__(self, *, input_embedding="joint", chemical_route="prefix",
                 chemical_rank=32, **kwargs):
        if input_embedding not in ("joint", "coordinates"):
            raise ValueError("unknown token input representation")
        if chemical_route not in ("prefix", "factorized"):
            raise ValueError("unknown chemical route")
        if chemical_rank < 1:
            raise ValueError("chemical rank must be positive")
        if kwargs.get("separate_effect_path") or kwargs.get("control_slots", 0):
            raise ValueError("structured scratch prototype excludes extra effect/control encoders")
        if chemical_route == "factorized" and (
                kwargs.get("guidance_scope", "all") != "perturbation"
                or kwargs.get("scalar_features") != 5):
            raise ValueError("factorized route requires perturbation guidance and five scalars")
        super().__init__(**kwargs)
        self.input_embedding = input_embedding
        self.chemical_route = chemical_route
        self.chemical_rank = chemical_rank
        dim = self.token.embedding_dim
        seed = torch.initial_seed()
        if input_embedding == "coordinates":
            # Preserve the freshly random mask vector, not a trained checkpoint.
            # Isolated CPU RNG keeps shared blocks and the other factor's initial
            # weights matched across an input-representation factorial comparison.
            fresh_mask = self.token.weight[self.mask_id].detach().clone()
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((seed + 710_311) % (2**63))
                self.token = FSQGeometryEmbedding(kwargs["levels"], dim, mask_weight=fresh_mask)
        if chemical_route == "factorized":
            del self.compound
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((seed + 810_317) % (2**63))
                self.chemical_projection = nn.Linear(kwargs["morgan_bits"], chemical_rank, bias=False)
                self.state_gate = nn.Sequential(
                    nn.Linear(kwargs["reference_dim"] + 5, chemical_rank), nn.SiLU(),
                    nn.Linear(chemical_rank, chemical_rank),
                )
                self.effect_slot_factors = nn.Parameter(torch.randn(self.slots, chemical_rank))
                self.effect_feature_factors = nn.Parameter(torch.randn(chemical_rank, dim))

    def chemical_effect(self, morgan, scalars, reference_tokens, control_morgan,
                        drop_condition=None):
        if self.chemical_route != "factorized":
            raise ValueError("chemical_effect is only defined for the factorized route")
        if control_morgan is None or control_morgan.shape != morgan.shape:
            raise ValueError("factorized route needs aligned observed vehicle fingerprints")
        chemical = self.chemical_projection(morgan.float() - control_morgan.float())
        state = torch.cat([reference_tokens.float().mean(dim=1), scalars.float()], dim=-1)
        coefficients = chemical * (1.0 + torch.tanh(self.state_gate(state)))
        active = (1.0 - scalars[:, 4].float()).clamp(0.0, 1.0)
        if drop_condition is not None:
            active = active * (~drop_condition.bool()).float()
        coefficients = coefficients * active[:, None]
        return torch.einsum("br,sr,rd->bsd", coefficients,
                            self.effect_slot_factors, self.effect_feature_factors) / math.sqrt(self.chemical_rank)

    def hidden(self, noisy_ids, t, morgan, scalars, reference_tokens,
               drop_condition=None, control_morgan=None, unimol_cls=None,
               unimol_atoms=None, unimol_atom_mask=None, control_code=None):
        if any(value is not None for value in (unimol_cls, unimol_atoms, unimol_atom_mask, control_code)):
            raise ValueError("structured prototype does not consume external chemical/control encoders")
        if self.chemical_route == "prefix":
            return super().hidden(noisy_ids, t, morgan, scalars, reference_tokens,
                                  drop_condition=drop_condition, control_morgan=control_morgan)
        if noisy_ids.ndim != 2 or noisy_ids.shape[1] != self.slots:
            raise ValueError("noisy token rows must have the configured slot count")
        effect = self.chemical_effect(morgan, scalars, reference_tokens, control_morgan, drop_condition)
        # The unperturbed memory carries measured state and time, not treatment
        # identity. Dose and molecule interact only inside the learned effect.
        scalar = self.scalars(self._control_scalars(scalars).float()).unsqueeze(1)
        reference = self.reference_projection(reference_tokens)
        memory = torch.cat([scalar, reference], dim=1)
        slots = self.token(noisy_ids) + self.slot_position.unsqueeze(0)
        slots = slots + self.time(timestep_embedding(t, slots.shape[-1])).unsqueeze(1)
        for block in self.blocks:
            slots = block(slots + effect / math.sqrt(len(self.blocks)), memory)
        return self.output_norm(slots)


class StructuredAdaptiveControlMaskedDLM(AdaptiveControlMaskedDLM):
    """Reuse the canonical trainable control encoder and inherited DLM interface.

    Explicit construction avoids global model monkey-patches and creates each
    trainable component exactly once from the current random stream.
    """

    def __init__(self, *, identity_weight, levels, slots, morgan_bits, scalar_features,
                 dim=512, heads=8, blocks=12, morgan_tokens=4, compound_bottleneck=0,
                 reference_tokens=4, reference_blocks=2, digit_head="chained",
                 guidance_scope="perturbation", reference_feature_channels=(0, 1, 2, 3, 4),
                 input_embedding="joint", chemical_route="prefix", chemical_rank=32,
                 separate_effect_path=False, control_slots=0, reference_gain=False,
                 unimol_dim=512, unimol_query_tokens=4, control_dz=8,
                 reference_gain_span=1.0, reference_gain_mode="gene"):
        nn.Module.__init__(self)
        if separate_effect_path or control_slots or reference_gain:
            raise ValueError("structured system excludes extra encoders and reference gain")
        if identity_weight.ndim != 2:
            raise ValueError("tokenizer gene identities must be two-dimensional")
        identity = nn.Embedding.from_pretrained(identity_weight.detach().float().clone(), freeze=True)
        self.reference_feature_channels = tuple(int(c) for c in reference_feature_channels)
        self.reference = ReferenceSetEncoder(
            identity, identity_dim=int(identity_weight.shape[1]),
            feature_dim=len(self.reference_feature_channels), dim=dim,
            tokens=reference_tokens, heads=heads, blocks=reference_blocks,
        )
        self.dlm = StructuredScratchDLM(
            codebook=math.prod(levels), levels=levels, slots=slots, morgan_bits=morgan_bits,
            scalar_features=scalar_features, reference_dim=dim, dim=dim, heads=heads,
            blocks=blocks, morgan_tokens=morgan_tokens, compound_bottleneck=compound_bottleneck,
            digit_head=digit_head, guidance_scope=guidance_scope,
            input_embedding=input_embedding, chemical_route=chemical_route, chemical_rank=chemical_rank,
        )
        self.reference_gain = None
