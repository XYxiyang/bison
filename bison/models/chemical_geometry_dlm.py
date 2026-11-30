"""Fresh categorical DLM conditioning by TRAIN molecular structure geometry.

Landmarks contain binary molecular fingerprints only. They contain no measured,
predicted, encoded, or fitted expression responses. All response prediction is
performed by the learned DLM and the unchanged expression tokenizer.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bison.models.models import ReferenceSetEncoder
from bison.models.structured_scratch_dlm import (
    StructuredAdaptiveControlMaskedDLM, StructuredScratchDLM,
)
from bison.models.compositional_field_dlm import CompositionalFieldDLM


def train_structure_landmarks(feature_root: Path):
    """No expression file is loaded or used to choose/construct landmarks."""
    with np.load(feature_root / "tahoe.npz") as feature:
        train = feature["partition"] == "train"
        ids = np.unique(feature["compound"][train]).astype(np.int64)
    if not len(ids):
        raise ValueError("no TRAIN molecular support")
    table = np.load(feature_root / "morgan_table.npy", mmap_mode="r")
    if ids.min() < 0 or ids.max() >= len(table):
        raise ValueError("TRAIN compound outside molecular table")
    anchors = np.unique(np.asarray(table[ids], dtype=np.float32), axis=0)
    if anchors.ndim != 2 or not np.isin(anchors, [0, 1]).all():
        raise ValueError("landmarks must be finite binary fingerprints")
    # Lexicographic fingerprint deduplication is independent of observed effects.
    anchors = np.ascontiguousarray(anchors)
    report = dict(source="TRAIN compound identities and binary Morgan table only",
        expression_used=False, response_lookup=False, training_compound_ids=ids.tolist(),
        train_feature_ids=len(ids), unique_fingerprints=len(anchors), bits=anchors.shape[1],
        landmarks_float32_le_sha256=hashlib.sha256(anchors.astype("<f4").tobytes()).hexdigest())
    return torch.from_numpy(anchors), report


class TanimotoStructureFeatures(nn.Module):
    def __init__(self, anchors):
        super().__init__()
        if (anchors is None or anchors.ndim != 2 or not len(anchors)
                or not bool(((anchors == 0) | (anchors == 1)).all())):
            raise ValueError("nonempty binary molecular landmarks required")
        if len(torch.unique(anchors, dim=0)) != len(anchors):
            raise ValueError("duplicate structure landmarks")
        self.register_buffer("anchors", anchors.detach().float().clone())

    def forward(self, fingerprint):
        if fingerprint.ndim != 2 or fingerprint.shape[1] != self.anchors.shape[1]:
            raise ValueError("molecular fingerprint axis differs")
        if not bool(((fingerprint == 0) | (fingerprint == 1)).all()):
            raise ValueError("Tanimoto inputs must be binary fingerprints, not differences")
        with torch.autocast(device_type=fingerprint.device.type, enabled=False):
            x = fingerprint.float()
            overlap = x @ self.anchors.T
            union = x.sum(-1, keepdim=True) + self.anchors.sum(-1) - overlap
            return overlap / union.clamp_min(1)


class GeometryEffectMixin:
    def initialize_geometry(self, geometry, anchors):
        if geometry not in ("morgan", "tanimoto"):
            raise ValueError("unknown molecular geometry")
        self.molecular_geometry = geometry
        if geometry == "morgan":
            if anchors is not None:
                raise ValueError("raw Morgan control must not install a landmark bank")
            return
        self.geometry = TanimotoStructureFeatures(anchors)
        # Only the conditional map differs; shared fresh initialization is kept.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((torch.initial_seed() + 1_110_333) % (2**63))
            self.chemical_projection = nn.Linear(len(anchors), self.chemical_rank, bias=False)

    def chemical_effect(self, morgan, scalars, reference_tokens, control_morgan,
                        drop_condition=None):
        if self.molecular_geometry == "tanimoto":
            if control_morgan is None or control_morgan.shape != morgan.shape:
                raise ValueError("geometry conditioning needs the aligned observed vehicle")
            morgan, control_morgan = self.geometry(morgan), self.geometry(control_morgan)
        # Difference is taken AFTER each molecular structure has been mapped.
        # The inherited control/CFG gate and learned state interaction are intact.
        return super().chemical_effect(morgan, scalars, reference_tokens,
                                       control_morgan, drop_condition)


class GeometryFieldDLM(GeometryEffectMixin, CompositionalFieldDLM):
    def __init__(self, *, molecular_geometry, chemical_anchors, **kwargs):
        super().__init__(field_mode="categorical", **kwargs)
        self.initialize_geometry(molecular_geometry, chemical_anchors)


class GeometryFactorDLM(GeometryEffectMixin, StructuredScratchDLM):
    def __init__(self, *, molecular_geometry, chemical_anchors, **kwargs):
        super().__init__(**kwargs)
        self.initialize_geometry(molecular_geometry, chemical_anchors)


class ChemicalGeometryModel(StructuredAdaptiveControlMaskedDLM):
    def __init__(self, *, molecular_geometry, chemical_anchors, geometry_architecture,
                 identity_weight, levels, slots, morgan_bits, scalar_features,
                 dim=256, heads=8, blocks=4, morgan_tokens=4, compound_bottleneck=0,
                 reference_tokens=4, reference_blocks=2, digit_head="independent",
                 guidance_scope="perturbation", reference_feature_channels=(0, 1, 2, 3, 4),
                 input_embedding="coordinates", chemical_route="factorized", chemical_rank=32,
                 separate_effect_path=False, control_slots=0, reference_gain=False,
                 unimol_dim=512, unimol_query_tokens=4, control_dz=8,
                 reference_gain_span=1.0, reference_gain_mode="gene", field_mode="categorical"):
        nn.Module.__init__(self)
        if (separate_effect_path or control_slots or reference_gain or compound_bottleneck
                or input_embedding != "coordinates" or chemical_route != "factorized"
                or digit_head != "independent" or field_mode != "categorical"
                or identity_weight.ndim != 2 or geometry_architecture not in ("field", "factor")):
            raise ValueError("unsupported chemical-geometry DLM branch")
        identity = nn.Embedding.from_pretrained(identity_weight.detach().float().clone(), freeze=True)
        self.reference_feature_channels = tuple(reference_feature_channels)
        self.reference = ReferenceSetEncoder(identity, identity_dim=identity_weight.shape[1],
            feature_dim=len(self.reference_feature_channels), dim=dim, tokens=reference_tokens,
            heads=heads, blocks=reference_blocks)
        cls = GeometryFieldDLM if geometry_architecture == "field" else GeometryFactorDLM
        self.dlm = cls(molecular_geometry=molecular_geometry, chemical_anchors=chemical_anchors,
            codebook=math.prod(levels), levels=levels, slots=slots, morgan_bits=morgan_bits,
            scalar_features=scalar_features, reference_dim=dim, dim=dim, heads=heads,
            blocks=blocks, morgan_tokens=morgan_tokens, compound_bottleneck=0,
            digit_head=digit_head, guidance_scope=guidance_scope, input_embedding=input_embedding,
            chemical_route=chemical_route, chemical_rank=chemical_rank)
        self.reference_gain = None
