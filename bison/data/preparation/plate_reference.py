"""Plate-matched control references for the canonical multi-panel tokenizer.

The original v3 tokenizer subtracts one control mean per cell context.  This
module adds a separate, opt-in reference cache whose groups are
``cell_type x plate``.  The original ``baseline.npy`` is never modified, so
historical checkpoints keep their exact preprocessing contract.

For a treated row, the reference is the mean of training controls in the same
group.  For a control row, the reference excludes that row itself.  A group
without a matched training control falls back to the original context mean.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ASSET_VERSION = 3
INDEX_FILE = "plate_reference_index.npy"
BASELINE_FILE = "plate_reference_baseline.npy"
COUNT_FILE = "plate_reference_control_count.npy"
CONTEXT_COUNT_FILE = "plate_reference_context_control_count.npy"
CONTEXT_BASELINE_FILE = "plate_reference_context_baseline.npy"
SHRINKAGE_FILE = "plate_reference_shrinkage.npy"
MANIFEST_FILE = "plate_reference.json"


@dataclass(frozen=True)
class PlateReferenceAssets:
    row_index: np.ndarray
    baseline: np.ndarray
    control_count: np.ndarray
    context_control_count: np.ndarray
    context_baseline: np.ndarray
    shrinkage: float
    manifest: dict


def _hash_arrays(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(f"plate_reference_v{ASSET_VERSION}".encode())
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode())
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def load_plate_reference(
    directory: Path,
    *,
    verify: bool = True,
    expected_sha256: str | None = None,
) -> PlateReferenceAssets:
    """Load and optionally content-verify one panel's plate reference cache."""

    manifest = json.loads((directory / MANIFEST_FILE).read_text())
    if manifest.get("version") != ASSET_VERSION:
        raise RuntimeError(
            f"{directory}: plate reference version {manifest.get('version')} "
            f"!= {ASSET_VERSION}"
        )
    row_index = np.load(directory / INDEX_FILE)
    baseline = np.load(directory / BASELINE_FILE)
    control_count = np.load(directory / COUNT_FILE)
    context_control_count = np.load(directory / CONTEXT_COUNT_FILE)
    matched_context_baseline = np.load(directory / CONTEXT_BASELINE_FILE)
    shrinkage_array = np.load(directory / SHRINKAGE_FILE)
    if shrinkage_array.shape != (1,):
        raise RuntimeError(f"{directory}: invalid shrinkage shape {shrinkage_array.shape}")
    shrinkage = float(shrinkage_array[0])
    if not 0.0 <= shrinkage <= 1.0:
        raise RuntimeError(f"{directory}: invalid shrinkage {shrinkage}")
    if row_index.shape != (int(manifest["rows"]),):
        raise RuntimeError(f"{directory}: row-index shape does not match manifest")
    if baseline.shape != (int(manifest["reference_groups"]), int(manifest["genes"])):
        raise RuntimeError(f"{directory}: plate baseline shape does not match manifest")
    if control_count.shape != (len(baseline),):
        raise RuntimeError(f"{directory}: plate control-count shape mismatch")
    if context_control_count.shape != (int(manifest["contexts"]),):
        raise RuntimeError(f"{directory}: context control-count shape mismatch")
    if matched_context_baseline.shape != (
        int(manifest["contexts"]), int(manifest["genes"])
    ):
        raise RuntimeError(f"{directory}: context reference baseline shape mismatch")
    if verify:
        actual = _hash_arrays(
            row_index,
            baseline,
            control_count,
            context_control_count,
            matched_context_baseline,
            shrinkage_array,
        )
        if actual != manifest["reference_sha256"]:
            raise RuntimeError(
                f"{directory}: plate reference hash mismatch "
                f"{actual} != {manifest['reference_sha256']}"
            )
    if expected_sha256 is not None and manifest["reference_sha256"] != expected_sha256:
        raise RuntimeError(
            f"{directory}: checkpoint expects plate reference {expected_sha256}, "
            f"but current cache is {manifest['reference_sha256']}"
        )
    return PlateReferenceAssets(
        row_index,
        baseline,
        control_count,
        context_control_count,
        matched_context_baseline,
        shrinkage,
        manifest,
    )


def residual_from_reference(
    values: np.ndarray,
    rows: np.ndarray,
    context: np.ndarray,
    is_control: np.ndarray,
    context_baseline: np.ndarray,
    assets: PlateReferenceAssets,
) -> np.ndarray:
    """Return ``values[rows] - matched_reference(rows)`` without a reference cube.

    ``values`` and both baseline tables must already address the same gene
    columns.  Group-wise subtraction avoids materialising a second matrix as
    large as the training panel.
    """

    rows = np.asarray(rows, dtype=np.int64)
    residual = np.asarray(values[rows], dtype=np.float32)
    reference_index = assets.row_index[rows]
    row_context = context[rows]

    # Unmatched treated rows retain the historical context baseline exactly.
    # Every control row is matched by construction.
    for context_id in np.unique(row_context):
        local = row_context == context_id
        residual[local] -= context_baseline[context_id]

    # Replace matched rows by a train-control-selected convex combination. The
    # context table here was recomputed from the stored float16 values, making
    # both the context and plate control references exact leave-one-out means.
    alpha = assets.shrinkage
    matched = reference_index >= 0
    for group in np.unique(reference_index[matched]):
        local = reference_index == group
        x = np.asarray(values[rows[local]], dtype=np.float32)
        group_context = row_context[local]
        if np.unique(group_context).size != 1:
            raise RuntimeError(f"plate reference group {group} spans multiple contexts")
        context_id = int(group_context[0])
        context_residual = x - assets.context_baseline[context_id]
        plate_residual = x - assets.baseline[group]
        local_control = is_control[rows[local]]
        if local_control.any():
            plate_count = int(assets.control_count[group])
            context_count = int(assets.context_control_count[context_id])
            if plate_count < 2 or context_count < 2:
                raise RuntimeError("leave-one-out reference requires at least two controls")
            plate_residual[local_control] *= plate_count / (plate_count - 1)
            context_residual[local_control] *= context_count / (context_count - 1)
        residual[local] = (
            (1.0 - alpha) * context_residual + alpha * plate_residual
        )
    return residual


SIDE_CHANNELS = 3


@dataclass(frozen=True)
class SideChannels:
    """Compact form of the per-row, per-gene reference description.

    Materialising `(rows, genes, 3)` for a whole panel would cost three times the
    residual itself (3.2 GB on l1000_phase1), so the two large pieces are stored
    once per *group* and expanded by `gather` at batch time.

      channel 0  (plate reference - context reference), in residual units
      channel 1  1/sqrt(m), m = controls behind that plate reference
      channel 2  1.0 matched, 0.0 fallback

    Channel 1 is the point of the whole design. The MSE-optimal weight on the
    plate offset is `Var(offset) / (Var(offset) + sigma^2/m)`, so a model that is
    told `m` can learn the shrinkage instead of being handed a fitted scalar that
    cannot express it -- one number per panel is ~3x too high for the genes
    outside the benchmark table, where 43-48% of them deserve a weight below 0.2.

    Control rows get a leave-one-out offset. Their own value sits in both means
    with weights 1/m and 1/k, and m << k, so without the correction the side
    channel would hand the decoder a fraction of the very target it is scored
    against. The *target* is deliberately NOT leave-one-out: it stays exactly
    `values - baseline[context]`, byte-identical to what the historical context
    arm trained on, because that comparability is the point of the arm.
    """

    offset_table: np.ndarray      # (n_groups, n_genes)  float32, residual units
    control_offset: np.ndarray    # (n_controls, n_genes) float32, leave-one-out
    group_of_row: np.ndarray      # (n_rows,) int64, -1 when unmatched
    control_slot: np.ndarray      # (n_rows,) int64, -1 when not a train control
    reliability: np.ndarray       # (n_rows,) float32, 0.0 when unmatched
    matched: np.ndarray           # (n_rows,) float32, 1.0 / 0.0

    def gather(self, index: np.ndarray, columns: np.ndarray | None = None) -> np.ndarray:
        """`(len(index), len(columns), 3)` side channels for these rows.

        `index` addresses positions within the row set this cache was *built*
        from, not absolute panel rows -- the same convention the residual matrix
        uses, so a batch index can drive both.
        """
        index = np.asarray(index, dtype=np.int64)
        table = self.offset_table if columns is None else self.offset_table[:, columns]
        control = self.control_offset if columns is None else self.control_offset[:, columns]
        group = self.group_of_row[index]
        offset = np.where(
            (group >= 0)[:, None], table[np.clip(group, 0, None)], 0.0
        ).astype(np.float32)
        slot = self.control_slot[index]
        is_ctrl = slot >= 0
        if is_ctrl.any():
            offset[is_ctrl] = control[slot[is_ctrl]]
        genes = offset.shape[1]
        return np.stack(
            [
                offset,
                np.repeat(self.reliability[index][:, None], genes, axis=1),
                np.repeat(self.matched[index][:, None], genes, axis=1),
            ],
            axis=-1,
        ).astype(np.float32)


def side_from_reference(
    values: np.ndarray,
    rows: np.ndarray,
    context: np.ndarray,
    is_control: np.ndarray,
    assets: PlateReferenceAssets,
    *,
    scale: float = 1.0,
) -> SideChannels:
    """Build `SideChannels` for `rows`, in the same units as the scaled residual.

    No shrinkage coefficient is read or applied: `assets.shrinkage` is exactly the
    scalar this mode exists to remove, and the caller is expected to assert that
    it never reaches the data path.
    """

    rows = np.asarray(rows, dtype=np.int64)
    n_rows = len(rows)
    reference_index = assets.row_index[rows]
    row_context = context[rows]
    row_control = np.asarray(is_control)[rows]

    offset_table = (
        assets.baseline.astype(np.float32)
        - assets.context_baseline.astype(np.float32)[_group_context(assets, context)]
    ) * scale

    group_of_row = np.where(reference_index >= 0, reference_index, -1).astype(np.int64)
    control_slot = np.full(n_rows, -1, dtype=np.int64)
    reliability = np.zeros(n_rows, dtype=np.float32)
    matched = (group_of_row >= 0).astype(np.float32)

    control_rows = np.flatnonzero(row_control & (group_of_row >= 0))
    control_offset = np.zeros((len(control_rows), assets.baseline.shape[1]), dtype=np.float32)
    control_slot[control_rows] = np.arange(len(control_rows), dtype=np.int64)

    for slot, position in enumerate(control_rows):
        group = int(group_of_row[position])
        context_id = int(row_context[position])
        m = int(assets.control_count[group])
        k = int(assets.context_control_count[context_id])
        if m < 2 or k < 2:
            raise RuntimeError("leave-one-out reference requires at least two controls")
        x = np.asarray(values[rows[position]], dtype=np.float32)
        # offset_loo = P_loo - C_loo = (x - C_loo) - (x - P_loo), and each of those
        # is the plain residual times the same multiplier residual_from_reference
        # already uses, so the two paths cannot drift apart on what LOO means.
        context_residual = (x - assets.context_baseline[context_id]) * (k / (k - 1))
        plate_residual = (x - assets.baseline[group]) * (m / (m - 1))
        control_offset[slot] = (context_residual - plate_residual) * scale

    counts = np.where(
        group_of_row >= 0, assets.control_count[np.clip(group_of_row, 0, None)], 0
    ).astype(np.float32)
    counts[control_slot >= 0] -= 1.0   # the row itself is out of its own reference
    reliability = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)

    return SideChannels(
        offset_table=offset_table,
        control_offset=control_offset,
        group_of_row=group_of_row,
        control_slot=control_slot,
        reliability=reliability.astype(np.float32),
        matched=matched,
    )


def side_for_run(
    directory: Path,
    run: dict,
    values: np.ndarray,
    context: np.ndarray,
    is_control: np.ndarray,
    *,
    columns: np.ndarray | None = None,
    scale: float = 1.0,
) -> np.ndarray | None:
    """`(rows, genes, 3)` side channels for a whole panel, or None.

    One construction shared by every consumer that drives a checkpoint itself, so
    the trainer, the tokenizer and the evaluators cannot drift apart on what the
    model is told about its reference. `values` must already be restricted to
    `columns` if columns are given.
    """
    if run.get("reference", {}).get("mode", "context") != "plate_conditioned":
        return None
    expected = (
        run.get("reference", {}).get("panels", {}).get(directory.name, {})
        .get("reference_sha256")
    )
    assets = load_plate_reference(directory, expected_sha256=expected)
    if columns is not None:
        assets = PlateReferenceAssets(
            row_index=assets.row_index,
            baseline=assets.baseline[:, columns],
            control_count=assets.control_count,
            context_control_count=assets.context_control_count,
            context_baseline=assets.context_baseline[:, columns],
            shrinkage=assets.shrinkage,
            manifest=assets.manifest,
        )
    rows = np.arange(len(values))
    return side_from_reference(
        values, rows, context, is_control, assets, scale=scale
    ).gather(rows)


def _group_context(assets: PlateReferenceAssets, context: np.ndarray) -> np.ndarray:
    """(n_groups,) context id of each plate reference group."""
    groups = assets.baseline.shape[0]
    out = np.full(groups, -1, dtype=np.int64)
    index = assets.row_index
    matched = index >= 0
    out[index[matched]] = context[matched]
    if (out < 0).any():
        raise RuntimeError("plate reference group with no rows; cache is inconsistent")
    return out


def references_from_plate(
    values: np.ndarray,
    rows: np.ndarray,
    context: np.ndarray,
    is_control: np.ndarray,
    context_baseline: np.ndarray,
    assets: PlateReferenceAssets,
) -> np.ndarray:
    """Materialise absolute references for evaluation or downstream decoding."""

    rows = np.asarray(rows, dtype=np.int64)
    residual = residual_from_reference(
        values, rows, context, is_control, context_baseline, assets
    )
    return np.asarray(values[rows], dtype=np.float32) - residual


def train_control_means(
    directory: Path, columns: np.ndarray, block: int = 8192
) -> tuple[np.ndarray, np.ndarray]:
    """(table, index) of raw per-plate train-control means, one row per group.

    This is the plate's own controls, not the shrunk convex blend the cached
    reference uses and not the cell-type mean pooled over plates. Kept here so
    the scorer and the baselines cannot drift apart on what "the plate's
    control" means.
    """
    values = np.load(directory / "values.npy", mmap_mode="r")
    partition = np.load(directory / "partition.npy", allow_pickle=True)
    control = np.load(directory / "is_control.npy")
    group = np.load(directory / INDEX_FILE).astype(np.int64)

    rows = np.flatnonzero((partition == "train") & control)
    groups = int(group.max()) + 1
    total = np.zeros((groups, len(columns)), dtype=np.float64)
    count = np.zeros(groups, dtype=np.int64)
    for start in range(0, len(rows), block):
        take = rows[start : start + block]
        np.add.at(total, group[take], np.asarray(values[take][:, columns], dtype=np.float64))
        np.add.at(count, group[take], 1)
    used = np.unique(group[group >= 0])
    if (count[used] < 2).any():
        raise RuntimeError(f"{directory}: a plate group has fewer than two train controls")
    return (total / np.maximum(count, 1)[:, None]).astype(np.float32), group


def reference_hash(
    row_index: np.ndarray,
    baseline: np.ndarray,
    count: np.ndarray,
    context_count: np.ndarray,
    context_baseline: np.ndarray,
    shrinkage: np.ndarray,
) -> str:
    """Public helper used by the deterministic cache builder."""

    return _hash_arrays(
        row_index, baseline, count, context_count, context_baseline, shrinkage
    )
