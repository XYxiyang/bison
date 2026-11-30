"""TRAIN metadata-only domains and complete cross-drug episode selection.

No expression, tokenizer, checkpoint or prediction is accepted by this module.
Unmatched groups are reported, never silently removed by the episode sampler.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd


def normalized(value):
    if pd.isna(value):
        return "__missing__"
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


@dataclass
class EpisodeIndex:
    train_rows: np.ndarray
    treated_rows: np.ndarray
    row_domain: np.ndarray
    groups: tuple
    group_domain: np.ndarray
    layer_keys: tuple
    layer_groups: tuple
    domains: tuple
    exact_control_counts: np.ndarray

    def report(self):
        counts = [len(np.unique(self.group_domain[g])) for g in self.layer_groups]
        unmatched = [g for g, count in zip(self.layer_groups, counts) if count < 2]
        return dict(train_rows=len(self.train_rows), treated_rows=len(self.treated_rows),
            complete_groups=len(self.groups), canonical_domains=len(self.domains),
            feature_compounds=sum(len(d["feature_compounds"]) for d in self.domains),
            layers=len(self.layer_groups), domains_per_layer_min=min(counts),
            domains_per_layer_max=max(counts), unmatched_layers=len(unmatched),
            unmatched_groups=sum(len(g) for g in unmatched),
            unmatched_rows=sum(len(self.groups[int(i)]) for g in unmatched for i in g),
            missing_exact_controls=int((self.exact_control_counts == 0).sum()),
            domains=list(self.domains))

    def draw(self, *, seed: int, step: int, rank: int):
        """Shared layer/domain split, rank-local group draw; no global RNG use."""
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (seed, step, rank)):
            raise ValueError("seed, step and rank must be nonnegative integers")
        if rank not in (0, 1):
            raise ValueError("this execution contract has exactly two ranks")
        if any(len(np.unique(self.group_domain[g])) < 2 for g in self.layer_groups):
            raise ValueError("unmatched TRAIN layer: no silent episode group exclusion")
        shared = np.random.default_rng(np.random.SeedSequence([seed, step, 61501]))
        weights = np.asarray([len(g) for g in self.layer_groups], dtype=np.float64)
        layer = int(shared.choice(len(weights), p=weights / weights.sum()))
        groups = self.layer_groups[layer]
        domains = shared.permutation(np.unique(self.group_domain[groups]))
        cut = len(domains) // 2
        support, query = np.sort(domains[:cut]), np.sort(domains[cut:])
        local = np.random.default_rng(np.random.SeedSequence([seed, step, rank, 61502]))
        selected = [int(local.choice(groups[np.isin(self.group_domain[groups], pool)]))
                    for pool in (support, query)]
        result = dict(seed=seed, step=step, rank=rank, layer=layer,
            support_domains=support.tolist(), query_domains=query.tolist(),
            support_group=selected[0], query_group=selected[1],
            support_rows=self.groups[selected[0]].tolist(),
            query_rows=self.groups[selected[1]].tolist())
        result["sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True,
            separators=(",", ":")).encode()).hexdigest()
        return result


def build_episode_index(*, partition, is_control, context, condition, plate,
                        time, compound, scalars, morgan_table):
    arrays = [np.asarray(a) for a in
              (partition, is_control, context, condition, plate, time, compound, scalars)]
    partition, is_control, context, condition, plate, time, compound, scalars = arrays
    n = len(partition)
    if not n or any(len(a) != n for a in arrays) or any(a.ndim != 1 for a in arrays[:-1]):
        raise ValueError("misaligned row metadata")
    if is_control.dtype != np.bool_ or compound.dtype.kind not in "iu" or scalars.ndim != 2:
        raise ValueError("invalid control/compound/scalar metadata dtype or shape")
    train = np.flatnonzero(partition == "train")
    treated = train[~is_control[train]]
    controls = train[is_control[train]]
    if not len(treated) or not len(controls):
        raise ValueError("TRAIN treated and exact TRAIN controls required")
    if not np.isfinite(scalars[train]).all():
        raise ValueError("nonfinite TRAIN scalars")
    ids = np.unique(compound[treated])
    if ids.min() < 0 or ids.max() >= len(morgan_table):
        raise ValueError("TRAIN compound outside molecular table")
    fingerprints = np.asarray(morgan_table[ids])
    if fingerprints.ndim != 2 or not np.isin(fingerprints, [0, 1]).all() or not fingerprints.any(axis=1).all():
        raise ValueError("treated TRAIN fingerprints must be nonempty and binary")

    parent = {int(i): int(i) for i in ids}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    first_fp, aliases = {}, {}
    for i, fp in zip(ids, fingerprints, strict=True):
        key = np.packbits(fp.astype(np.uint8)).tobytes()
        union(int(i), first_fp.setdefault(key, int(i)))
    for row in treated:
        label = str(condition[row])
        if not label or label == "nan" or not label.split("|", 1)[0]:
            raise ValueError("missing TRAIN benchmark compound")
        alias = label.split("|", 1)[0]
        i = int(compound[row])
        union(i, aliases.setdefault(alias, i))
    roots = sorted({root(int(i)) for i in ids})
    domain_id = {r: j for j, r in enumerate(roots)}
    row_domain = np.full(n, -1, dtype=np.int64)
    row_domain[treated] = [domain_id[root(int(compound[row]))] for row in treated]
    domains = tuple(dict(domain=j,
        feature_compounds=[int(i) for i in ids if root(int(i)) == r],
        benchmark_compounds=sorted(a for a, i in aliases.items() if root(i) == r))
        for j, r in enumerate(roots))

    control_keys = {}
    for row in controls:
        key = tuple(normalized(a[row]) for a in (context, plate, time))
        control_keys[key] = control_keys.get(key, 0) + 1
    control_counts = np.asarray([control_keys.get(tuple(normalized(a[row]) for a in
        (context, plate, time)), 0) for row in treated], dtype=np.int64)
    if (control_counts == 0).any():
        raise ValueError("missing exact TRAIN plate/time/context controls; no fallback")

    biological = {}
    for row in treated:
        key = (str(context[row]), str(condition[row]), normalized(time[row]))
        biological.setdefault(key, []).append(int(row))
    groups = tuple(np.asarray(rows, dtype=np.int64) for rows in biological.values())
    group_domain, layers = [], {}
    for j, rows in enumerate(groups):
        first = rows[0]
        if len(np.unique(row_domain[rows])) != 1:
            raise ValueError("one biological group spans canonical drug domains")
        if not np.array_equal(scalars[rows], np.broadcast_to(scalars[first], scalars[rows].shape)):
            raise ValueError("inconsistent scalar conditioning within biological group")
        # Domain aliases may merge different feature IDs, but a biological
        # condition may not silently contain distinct chemical structures.
        group_ids = np.unique(compound[rows])
        if not np.all(np.asarray(morgan_table[group_ids]) == morgan_table[int(compound[first])]):
            raise ValueError("inconsistent molecular structures within biological group")
        group_domain.append(int(row_domain[first]))
        key = (str(context[first]), normalized(time[first]),
               tuple(np.asarray(scalars[first], dtype=np.float32)))
        layers.setdefault(key, []).append(j)
    if not np.array_equal(np.sort(np.concatenate(groups)), treated):
        raise ValueError("complete biological group coverage changed")
    return EpisodeIndex(train, treated, row_domain, groups, np.asarray(group_domain),
        tuple(layers), tuple(np.asarray(g, dtype=np.int64) for g in layers.values()),
        domains, control_counts)
