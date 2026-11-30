"""Pair complete biological groups without transporting between backgrounds.

Plate composition restricts TRAIN pair selection only. It is never a primary
scoring-group key. Unmatched groups keep their original decoded supervision.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np
import torch


def normalized_composition(values, weights=None):
    if weights is None: weights = np.ones(len(values), dtype=np.int64)
    if len(values) != len(weights): raise ValueError("misaligned replicate weights")
    counts = Counter()
    for value, weight in zip(values, weights):
        if not np.isfinite(weight) or weight <= 0 or int(weight) != weight:
            raise ValueError("replicate multiplicities must be positive integers")
        counts[value] += int(weight)
    total = sum(counts.values())
    if not total: raise ValueError("empty biological group")
    return tuple(sorted((key, Fraction(count, total)) for key, count in counts.items()))


def nonchemical_composition(drawn, group):
    take = np.flatnonzero(drawn["delta_group_index"] == group)
    fields = ("delta_scalars", "delta_reference_features", "delta_model_reference",
              "delta_plate_control", "delta_control_compound")
    keys = [b"".join(np.ascontiguousarray(drawn[key][row]).tobytes() for key in fields) for row in take]
    return normalized_composition(keys, drawn["delta_replicate_weight"][take])


def validate_drawn_background(drawn):
    groups = np.unique(drawn["delta_group_index"])
    if not np.array_equal(groups, [0, 1]): raise ValueError("background pair needs two complete groups")
    return nonchemical_composition(drawn, 0) == nonchemical_composition(drawn, 1)


def make_background_panel(original_panel):
    class BackgroundPanel(original_panel):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.background_bins = defaultdict(list)
            self.background_keys = {}
            self.background_layer = {}
            for layer_no, layer in enumerate(self.delta_layer_groups):
                for group_no in layer:
                    group_no = int(group_no)
                    rows = self.delta_groups[group_no]
                    key = (layer_no, normalized_composition([str(p) for p in self.plate[rows]]))
                    self.background_bins[key].append(group_no)
                    self.background_keys[group_no] = key
                    self.background_layer[group_no] = layer
            if set(self.background_keys) != set(range(len(self.delta_groups))):
                raise ValueError("background sampler lost biological groups")
            self.background_supported_groups = sum(len(v) for v in self.background_bins.values() if len(v) > 1)

        def draw(self, batch_size, rng, *, delta_batch_size=0, delta_sampling="uniform"):
            if not delta_batch_size:
                return super().draw(batch_size, rng, delta_batch_size=0, delta_sampling=delta_sampling)
            if delta_batch_size != 2 or delta_sampling != "same_context_dose_time":
                raise ValueError("background sampler requires exactly one pair")
            # Every complete biological group has equal anchor probability,
            # including groups without an exact-background partner.
            anchor = int(rng.integers(len(self.delta_groups)))
            candidates = [g for g in self.background_bins[self.background_keys[anchor]] if g != anchor]
            aligned = bool(candidates)
            if not aligned:
                candidates = [int(g) for g in self.background_layer[anchor] if int(g) != anchor]
            if not candidates: raise ValueError("no same-context/dose/time partner for original delta supervision")
            partner = candidates[int(rng.integers(len(candidates)))]
            original_layers = self.delta_layer_groups
            self.delta_layer_groups = [np.asarray([anchor, partner], dtype=np.int64)]
            try:
                drawn = super().draw(batch_size, rng, delta_batch_size=2, delta_sampling=delta_sampling)
            finally:
                self.delta_layer_groups = original_layers
            # Verify actual vectors and normalized replicate weights, not just
            # plate labels. No target expression participates in this decision.
            actual = validate_drawn_background(drawn)
            if aligned and not actual:
                raise ValueError("plate composition matches but actual nonchemical predictive inputs differ")
            drawn["delta_pair_background_aligned"] = np.asarray(actual, dtype=bool)
            drawn["delta_pair_anchor_group"] = np.asarray(anchor, dtype=np.int64)
            drawn["delta_pair_partner_group"] = np.asarray(partner, dtype=np.int64)
            return drawn
    return BackgroundPanel


def with_background_flag(original, drawn, *args, **kwargs):
    result = original(drawn, *args, **kwargs)
    if "delta_pair_background_aligned" not in drawn:
        raise ValueError("missing measured background-alignment witness")
    result["pair_background_aligned"] = torch.as_tensor(drawn["delta_pair_background_aligned"], device=result["morgan"].device)
    return result
