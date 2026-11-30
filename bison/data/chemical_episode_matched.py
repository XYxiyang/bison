"""Prefer identical observed-control backgrounds; unmatched pairs remain ERM.

Version 1 metadata/assembly evidence is preserved. Plate composition selects
TRAIN partners only and never becomes a primary score key or control fallback.
"""
from collections import defaultdict
import hashlib
import json
import math

import numpy as np

from bison.data.background_matched_pairs import normalized_composition
from bison.data.chemical_episode_integration import bind_train_panel, draw_episode_batch


class MatchedEpisodeIndex:
    def __init__(self, index, plate):
        self.original = index
        self.background_keys = {}
        self.background_bins = defaultdict(list)
        for layer, groups in enumerate(index.layer_groups):
            for group in groups:
                group = int(group)
                key = (layer, normalized_composition([str(p) for p in np.asarray(plate)[index.groups[group]]]))
                self.background_keys[group] = key
                self.background_bins[key].append(group)
        if set(self.background_keys) != set(range(len(index.groups))):
            raise ValueError("background metadata lost a complete biological group")

    def __getattr__(self, name):
        return getattr(self.original, name)

    def report(self):
        result = self.original.report()
        supported = sum(len(groups) for groups in self.background_bins.values()
            if len(set(self.group_domain[groups])) >= 2)
        return {**result, "background_partner_version":2,
                "groups_with_distinct_domain_background_partner":supported,
                "groups_without_background_partner_retained":len(self.groups)-supported}

    def draw(self, *, seed, step, rank):
        original = self.original.draw(seed=seed, step=step, rank=rank)
        support = original["support_group"]
        query_domains = set(original["query_domains"])
        candidates = [g for g in self.background_bins[self.background_keys[support]]
                      if int(self.group_domain[g]) in query_domains]
        result = {**original, "original_episode_sha256":original["sha256"],
                  "background_partner_version":2, "metadata_background_match":bool(candidates)}
        if candidates:
            rng = np.random.default_rng(np.random.SeedSequence([seed, step, rank, 61504]))
            group = int(rng.choice(candidates))
            result["query_group"] = group
            result["query_rows"] = self.groups[group].tolist()
        # No opposite-pool background partner: preserve the original complete
        # same-layer pair. Only the virtual update is disabled later, not loss.
        if set(result["support_rows"]) & set(result["query_rows"]):
            raise ValueError("matched partner crossed support/query boundary")
        result.pop("sha256")
        result["sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True,
            separators=(",", ":")).encode()).hexdigest()
        return result


def bind_matched_train_panel(panel, morgan_table):
    index, mapping = bind_train_panel(panel, morgan_table)
    return MatchedEpisodeIndex(index, panel.plate), mapping


def draw_matched_episode_batch(panel, index, mapping, *, step, rank, seed=2027):
    if not isinstance(index, MatchedEpisodeIndex):
        raise ValueError("version2 background-aware episode index required")
    drawn, witness = draw_episode_batch(panel, index, mapping, step=step, rank=rank, seed=seed)
    if witness["metadata_background_match"] and not witness["actual_background_aligned"]:
        raise ValueError("plate composition agrees but actual observed-control inputs differ")
    witness["meta_update_allowed"] = bool(witness["actual_background_aligned"])
    witness["ordinary_delta_supervision_retained"] = True
    return drawn, witness


def effective_episode_alpha(alpha, witness):
    if isinstance(alpha, bool) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("invalid fixed alpha")
    if (witness.get("background_partner_version") != 2
            or type(witness.get("meta_update_allowed")) is not bool
            or type(witness.get("actual_background_aligned")) is not bool
            or witness["meta_update_allowed"] != witness["actual_background_aligned"]
            or witness.get("ordinary_delta_supervision_retained") is not True):
        raise ValueError("missing or inconsistent actual-background update witness")
    return alpha if witness["meta_update_allowed"] else 0.
