"""Explicit full-control DLM integration; no global model/function monkeypatch."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from bison.training import train_full_dlm as base
from bison.data.background_matched_pairs import validate_drawn_background
from bison.data.chemical_episode_data import build_episode_index
from bison.models.full_control_dlm import FullControlModel


class TrainRowsOnly:
    """Read-only array view denying even accidental heldout expression indexing."""
    def __init__(self, values, partition):
        self._values = values
        self._allowed = np.asarray(partition) == "train"
        if len(values) != len(self._allowed):
            raise ValueError("TRAIN row guard misalignment")
        self.shape, self.dtype = values.shape, values.dtype

    def __len__(self):
        return len(self._allowed)

    def __getitem__(self, key):
        rows = key[0] if isinstance(key, tuple) else key
        if rows is Ellipsis or rows is None:
            raise ValueError("implicit all-row expression access forbidden")
        try:
            selected = np.arange(len(self))[rows]
        except (IndexError, TypeError) as exc:
            raise ValueError("invalid expression row selection") from exc
        if np.asarray(selected).size == 0 or not self._allowed[selected].all():
            raise ValueError("non-TRAIN expression/token row access forbidden")
        return self._values[key]

    def __array__(self, *args, **kwargs):
        raise ValueError("whole expression/token array materialization forbidden")


def bind_train_panel(panel, morgan_table):
    if panel.dataset != "tahoe" or not np.all(panel.partition[panel.rows] == "train"):
        raise ValueError("episode integration permits only a TRAIN Tahoe panel")
    if panel.delta_invalid_rows != 0 or panel.delta_excluded_groups != 0:
        raise ValueError("missing exact TRAIN controls or excluded delta groups")
    index = build_episode_index(partition=panel.partition, is_control=panel.is_control,
        context=panel.observed_context, condition=panel.condition, plate=panel.plate,
        time=panel.time, compound=panel.compound, scalars=panel.scalars, morgan_table=morgan_table)
    actual = {tuple(rows.tolist()): j for j, rows in enumerate(panel.delta_groups)}
    if len(actual) != len(index.groups) or len(actual) != len(panel.delta_groups):
        raise ValueError("metadata/panel complete-group count differs or repeats")
    try:
        mapping = np.asarray([actual[tuple(rows.tolist())] for rows in index.groups], dtype=np.int64)
    except KeyError as exc:
        raise ValueError("metadata/panel complete-group membership differs") from exc
    if not np.array_equal(index.train_rows, panel.rows) or not np.array_equal(index.treated_rows, panel.treated_rows):
        raise ValueError("metadata/panel TRAIN row coverage differs")
    if panel.delta_eligible_rows != len(index.treated_rows):
        raise ValueError("eligible delta rows were changed")
    panel.values = TrainRowsOnly(panel.values, panel.partition)
    panel.tokens = TrainRowsOnly(panel.tokens, panel.partition)
    # The existing matcher keeps a reference to its input array. Replace that
    # reference as well so controls can never be fetched outside TRAIN.
    panel.control_matcher.values = panel.values
    return index, mapping


class FixedEpisodeDraw:
    """Supplies preselected rows/groups to the unchanged canonical assembler."""
    def __init__(self, panel, ce_rows, selected_groups):
        self.panel, self.ce_rows = panel, np.asarray(ce_rows, dtype=np.int64)
        self.selected = np.asarray(selected_groups, dtype=np.int64)
        self.calls = 0

    def choice(self, values, size, replace):
        if self.calls != 0 or not replace or size != len(self.ce_rows) or not np.array_equal(values, self.panel.rows):
            raise ValueError("canonical assembler CE draw interface changed")
        self.calls += 1
        return self.ce_rows.copy()

    def integers(self, low, high, size):
        if self.calls != 1 or low != 0 or high != len(self.panel.delta_groups) or size != 2 or self.selected.shape != (2,):
            raise ValueError("canonical assembler group draw interface changed")
        self.calls += 1
        return self.selected.copy()


def draw_episode_batch(panel, index, group_mapping, *, step, rank, seed=2027):
    episode = index.draw(seed=seed, step=step, rank=rank)
    rng = np.random.default_rng(np.random.SeedSequence([seed, step, rank, 61503]))
    ce_rows = rng.choice(index.train_rows, size=64, replace=True).astype(np.int64)
    selected = group_mapping[[episode["support_group"], episode["query_group"]]]
    forced = FixedEpisodeDraw(panel, ce_rows, selected)
    drawn = panel.draw(64, forced, delta_batch_size=2, delta_sampling="uniform")
    if forced.calls != 2 or not np.array_equal(drawn["rows"], ce_rows):
        raise ValueError("canonical assembler did not consume the locked episode")
    if np.any(panel.partition[drawn["delta_rows"]] != "train") or panel.is_control[drawn["delta_rows"]].any():
        raise ValueError("invalid episode delta row")
    expected = np.asarray([len(index.groups[episode[side + "_group"]]) for side in ("support", "query")])
    represented = np.bincount(drawn["delta_group_index"], weights=drawn["delta_replicate_weight"], minlength=2)
    if not np.array_equal(represented, expected):
        raise ValueError("canonical assembler changed complete replicate weights")
    episode = {**episode, "ce_rows": ce_rows.tolist(),
               "actual_background_aligned": validate_drawn_background(drawn)}
    digest = hashlib.sha256()
    for name in sorted(drawn):
        value = np.ascontiguousarray(drawn[name])
        if value.dtype.kind == "O":
            raise ValueError("non-canonical object array in actual episode batch")
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    episode["actual_batch_sha256"] = digest.hexdigest()
    return drawn, episode


@dataclass
class CanonicalDelta:
    loss: torch.Tensor
    predicted_delta: torch.Tensor
    expected_codes: torch.Tensor


def functional_canonical_delta(model, tokenizer, batch, *, parameters=None, scale, decoder_chunk=2):
    if not isinstance(model, FullControlModel) or model.reference_gain is not None:
        raise ValueError("only the explicit full-control model without reference adaptation is supported")
    if any(p.requires_grad for p in tokenizer.parameters()):
        raise ValueError("the entire tokenizer must remain frozen")
    if not math.isfinite(scale) or scale <= 0 or decoder_chunk != 2:
        raise ValueError("invalid canonical decode scale or memory chunk")
    if any(key in batch for key in ("tokens", "target_ids", "control_code", "unimol_cls")):
        raise ValueError("target tokens or additional predictive paths forbidden in delta input")
    size = len(batch["morgan"])
    device = batch["morgan"].device
    parameters = OrderedDict(model.named_parameters()) if parameters is None else parameters
    buffers = OrderedDict(model.named_buffers())
    noisy = torch.full((size, model.slots), model.mask_id, device=device, dtype=torch.long)
    with torch.autocast(device_type=device.type, enabled=False):
        output = functional_call(model, (parameters, buffers),
            (noisy, torch.ones(size, device=device), batch["morgan"], batch["scalars"],
             batch["reference_gene_ids"], batch["reference_features"]),
            dict(drop_condition=torch.zeros(size, device=device, dtype=torch.bool),
                 control_morgan=batch["control_morgan"], soft_conditioning=True,
                 straight_through=False, target_ids=None), strict=True)
        codes = output.expected_codes
        if codes is None or not codes.requires_grad or not torch.isfinite(codes).all():
            raise ValueError("differentiable full-mask FSQ expected codes required")
        codes.retain_grad()
        decoded = torch.cat([checkpoint(tokenizer.decode, chunk.float(), batch["full_gene_ids"],
            use_reentrant=False, preserve_rng_state=True) for chunk in codes.split(decoder_chunk)], dim=0).float()
        absolute = (decoded / scale + batch["model_reference"].float()).clamp_min(0.)
        predicted = base.groupwise_mean(absolute - batch["plate_control"].float(), batch["group_index"],
            len(batch["target_delta"]), batch["replicate_weight"])
        target = batch["target_delta"].float()
        if predicted.shape != target.shape or not torch.isfinite(predicted).all() or not torch.isfinite(target).all():
            raise ValueError("nonfinite or misaligned canonical delta")
        hvg = batch["hvg_local"]
        loss = 1 - .5 * (base.rowwise_pearson(predicted, target).mean()
            + base.rowwise_pearson(predicted[:, hvg], target[:, hvg]).mean())
    return CanonicalDelta(loss, predicted, codes)
