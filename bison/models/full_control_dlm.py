"""Chemical-conditioned reading of observed full-gene controls inside a DLM.

No expression-response lookup, external target annotation, decoder adaptation,
or output blending. Only the control encoder's information interface changes.
All prediction remains categorical generation in the existing FSQ vocabulary.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from bison.models.chemical_geometry_dlm import GeometryFieldDLM
from bison.models.models import ReferenceSetEncoder, timestep_embedding
from bison.models.structured_scratch_dlm import StructuredAdaptiveControlMaskedDLM

READOUTS = ("pooled", "query")
REFERENCE_TOKENS = 4
REFERENCE_MICROBATCH = 8


def make_full_reference_panel(base):
    class FullReferencePanel(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.original_reference_local = self.reference_local.copy()
            self.reference_local = np.arange(len(self.gene_ids), dtype=np.int64)
            if len(self.reference_local) != 20573 or len(self.original_reference_local) != 512:
                raise ValueError("unexpected original/full Tahoe control gene axes")
            self.full_reference_draw_calls = 0

        def draw(self, *args, **kwargs):
            result = super().draw(*args, **kwargs)
            for key in ("reference_features", "delta_reference_features"):
                if key in result and result[key].shape[1:] != (20573, 5):
                    raise ValueError("actual training draw did not use full observed-control features")
            self.full_reference_draw_calls += 1
            if self.full_reference_draw_calls == 1:
                print("FULL_CONTROL_REFERENCE_WITNESS", json.dumps(dict(
                    split=str(self.partition[self.rows[0]]),
                    reference_features_shape=list(result["reference_features"].shape),
                    reference_gene_ids=list(result["reference_gene_ids"].shape))), flush=True)
            return result
    return FullReferencePanel


class GeneMemoryReferenceEncoder(ReferenceSetEncoder):
    """Original exact pooling plus optional per-gene memory; batch chunks only.

Checkpointing trades recomputation for memory. It never slices or independently
normalizes gene-axis attention: every query attends the entire control panel.
"""
    def __init__(self, *args, retain_gene_memory=False, microbatch=REFERENCE_MICROBATCH, **kwargs):
        super().__init__(*args, **kwargs)
        if microbatch < 1:
            raise ValueError("positive reference microbatch required")
        self.retain_gene_memory = bool(retain_gene_memory)
        self.microbatch = int(microbatch)

    def _complete(self, gene_ids, features, mask=None):
        if features.ndim != 3 or features.shape[-1] != self.feature_dim:
            raise ValueError("wrong control feature dimensions")
        if gene_ids.ndim == 1:
            identity = self.identity(gene_ids).unsqueeze(0).expand(features.shape[0], -1, -1)
        elif gene_ids.ndim == 2:
            identity = self.identity(gene_ids)
        else:
            raise ValueError("control gene ids must be one- or two-dimensional")
        if identity.shape[:2] != features.shape[:2]:
            raise ValueError("control feature/gene axes differ")
        source = self.input_norm(self.gene_projection(identity) + self.feature_projection(features.float()))
        query = self.pool_queries.unsqueeze(0).expand(features.shape[0], -1, -1)
        padding = None if mask is None else ~mask.bool()
        if self.retain_gene_memory and mask is not None:
            raise ValueError("full-control query route requires its complete unmasked gene panel")
        for attention, norm, mlp_norm, mlp in zip(self.cross, self.cross_norm, self.mlp_norm, self.mlp):
            query = query + attention(norm(query), source, source,
                key_padding_mask=padding, need_weights=False)[0]
            query = query + mlp(mlp_norm(query))
        pooled = self.output_norm(query)
        return torch.cat([pooled, source], dim=1) if self.retain_gene_memory else pooled

    def forward(self, gene_ids, features, mask=None):
        if features.shape[0] < 1:
            raise ValueError("empty control batch")
        outputs = []
        for start in range(0, len(features), self.microbatch):
            selected = slice(start, start + self.microbatch)
            genes = gene_ids if gene_ids.ndim == 1 else gene_ids[selected]
            values = features[selected]
            subset_mask = None if mask is None else mask[selected]
            if self.training and torch.is_grad_enabled():
                outputs.append(checkpoint(self._complete, genes, values, subset_mask,
                                          use_reentrant=False, preserve_rng_state=True))
            else:
                outputs.append(self._complete(genes, values, subset_mask))
        return torch.cat(outputs, dim=0)


class FullControlFieldDLM(GeometryFieldDLM):
    def __init__(self, *, control_readout, **kwargs):
        if control_readout not in READOUTS:
            raise ValueError("unknown full-control readout")
        super().__init__(**kwargs)
        self.control_readout = control_readout
        if control_readout == "query":
            dim = self.token.embedding_dim
            # New conditioning pieces must not shift shared fresh initialization.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed((torch.initial_seed() + 1_210_349) % (2**63))
                self.control_queries = nn.Parameter(torch.randn(REFERENCE_TOKENS, dim) / math.sqrt(dim))
                self.chemical_queries = nn.Linear(self.chemical_rank, REFERENCE_TOKENS * dim, bias=False)
                self.control_attention = nn.MultiheadAttention(dim, kwargs["heads"], batch_first=True)
                self.control_readout_projection = nn.Linear(dim, self.chemical_rank, bias=False)
                nn.init.zeros_(self.control_readout_projection.weight)

    def chemical_effect(self, morgan, scalars, reference_tokens, control_morgan, drop_condition=None):
        if self.control_readout == "pooled":
            if reference_tokens.shape[1] != REFERENCE_TOKENS:
                raise ValueError("pooled control route has unexpected per-gene memory")
            return super().chemical_effect(morgan, scalars, reference_tokens, control_morgan, drop_condition)
        if reference_tokens.shape[1] <= REFERENCE_TOKENS:
            raise ValueError("query control route lacks full-gene memory")
        if control_morgan is None or control_morgan.shape != morgan.shape:
            raise ValueError("query route requires the aligned observed vehicle structure")
        if self.molecular_geometry == "tanimoto":
            morgan, control_morgan = self.geometry(morgan), self.geometry(control_morgan)
        chemical = self.chemical_projection(morgan.float() - control_morgan.float())
        active = (1. - scalars[:, 4].float()).clamp(0., 1.)
        if drop_condition is not None:
            active = active * (~drop_condition.bool()).float()
        chemical = chemical * active[:, None]
        pooled, genes = reference_tokens[:, :REFERENCE_TOKENS], reference_tokens[:, REFERENCE_TOKENS:]
        state = torch.cat([pooled.float().mean(1), scalars.float()], dim=-1)
        coefficients = chemical * (1. + torch.tanh(self.state_gate(state)))
        base_query = self.control_queries.unsqueeze(0).expand(len(chemical), -1, -1)
        # Read each absolute structure before subtracting attention outputs.
        # Attention is nonlinear in its query, so a constant vehicle query and
        # a projected drug-minus-vehicle query are not equivalent to this pair.
        drug_query = base_query + self.chemical_queries(
            self.chemical_projection(morgan.float())).view_as(base_query)
        vehicle_query = base_query + self.chemical_queries(
            self.chemical_projection(control_morgan.float())).view_as(base_query)
        # No dropout in either attention call: identical queries give exactly
        # zero difference for vehicle/CFG, including after the new path learns.
        drug_read = self.control_attention(drug_query, genes, genes, need_weights=False)[0]
        vehicle_read = self.control_attention(vehicle_query, genes, genes, need_weights=False)[0]
        response = self.control_readout_projection((drug_read - vehicle_read).float().mean(1))
        coefficients = (coefficients + response) * active[:, None]
        return torch.einsum("br,sr,rd->bsd", coefficients,
            self.effect_slot_factors, self.effect_feature_factors) / math.sqrt(self.chemical_rank)

    def hidden(self, noisy_ids, t, morgan, scalars, reference_tokens,
               drop_condition=None, control_morgan=None, unimol_cls=None,
               unimol_atoms=None, unimol_atom_mask=None, control_code=None):
        if any(x is not None for x in (unimol_cls, unimol_atoms, unimol_atom_mask, control_code)):
            raise ValueError("full-control model forbids external chemical/control encoders")
        if noisy_ids.ndim != 2 or noisy_ids.shape[1] != self.slots:
            raise ValueError("wrong original FSQ slot shape")
        if reference_tokens.shape[0] != noisy_ids.shape[0] or morgan.shape[0] != noisy_ids.shape[0]:
            raise ValueError("DLM input row axes differ")
        field = self.chemical_effect(morgan, scalars, reference_tokens, control_morgan, drop_condition)
        pooled = reference_tokens[:, :REFERENCE_TOKENS]
        scalar = self.scalars(self._control_scalars(scalars).float()).unsqueeze(1)
        memory = torch.cat([scalar, self.reference_projection(pooled)], dim=1)
        slots = self.token(noisy_ids) + self.slot_position.unsqueeze(0)
        slots = slots + self.time(timestep_embedding(t, slots.shape[-1])).unsqueeze(1)
        for block in self.blocks:
            slots = block(slots, memory)
        return torch.cat([self.output_norm(slots), field.to(slots.dtype)], dim=-1)


class FullControlModel(StructuredAdaptiveControlMaskedDLM):
    def __init__(self, *, molecular_geometry, chemical_anchors, control_readout,
                 identity_weight, levels, slots, morgan_bits, scalar_features,
                 dim=256, heads=8, blocks=4, morgan_tokens=4, compound_bottleneck=0,
                 reference_tokens=4, reference_blocks=2, digit_head="independent",
                 guidance_scope="perturbation", reference_feature_channels=(0, 1, 2, 3, 4),
                 input_embedding="coordinates", chemical_route="factorized", chemical_rank=32,
                 separate_effect_path=False, control_slots=0, reference_gain=False,
                 unimol_dim=512, unimol_query_tokens=4, control_dz=8,
                 reference_gain_span=1., reference_gain_mode="gene", field_mode="categorical"):
        nn.Module.__init__(self)
        if (control_readout not in READOUTS or separate_effect_path or control_slots or reference_gain
                or compound_bottleneck or reference_tokens != REFERENCE_TOKENS
                or input_embedding != "coordinates" or chemical_route != "factorized"
                or digit_head != "independent" or field_mode != "categorical" or identity_weight.ndim != 2):
            raise ValueError("unsupported full-control DLM branch")
        identity = nn.Embedding.from_pretrained(identity_weight.detach().float().clone(), freeze=True)
        self.reference_feature_channels = tuple(reference_feature_channels)
        self.reference = GeneMemoryReferenceEncoder(identity, identity_dim=identity_weight.shape[1],
            feature_dim=len(self.reference_feature_channels), dim=dim, tokens=reference_tokens,
            heads=heads, blocks=reference_blocks, retain_gene_memory=control_readout == "query")
        self.dlm = FullControlFieldDLM(control_readout=control_readout,
            molecular_geometry=molecular_geometry, chemical_anchors=chemical_anchors,
            codebook=math.prod(levels), levels=levels, slots=slots, morgan_bits=morgan_bits,
            scalar_features=scalar_features, reference_dim=dim, dim=dim, heads=heads,
            blocks=blocks, morgan_tokens=morgan_tokens, compound_bottleneck=0,
            digit_head=digit_head, guidance_scope=guidance_scope, input_embedding=input_embedding,
            chemical_route=chemical_route, chemical_rank=chemical_rank)
        self.reference_gain = None
