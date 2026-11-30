"""Dataset-agnostic gene-wise empirical-Bayes plate references.

The historical pipeline fits one scalar plate weight per panel.  V2 instead
estimates a reliability weight for every ``(plate, gene)`` from train controls:

    reference = context_mean + weight * (plate_mean - context_mean)
    weight    = tau2 / (tau2 + within_plate_variance / n_controls)

``tau2`` is a train-control-only, gene-wise between-plate variance estimate.
No dataset or panel id is part of the estimator or its model-facing features.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np


ASSET_VERSION = 2
REFERENCE_MODES = ("context", "plate", "eb")


def _as_float32(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.float32)


def _hash_arrays(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256(f"tokenizer_dlm_v2_reference_{ASSET_VERSION}".encode())
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str(value.dtype).encode())
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.view(np.uint8))
    return digest.hexdigest()


@dataclass(frozen=True)
class GeneWiseEBReference:
    """Sufficient assets for residualization and model reference features."""

    row_group: np.ndarray
    group_context: np.ndarray
    plate_mean: np.ndarray
    context_mean: np.ndarray
    within_variance: np.ndarray
    control_count: np.ndarray
    tau2: np.ndarray
    weight: np.ndarray
    reference: np.ndarray
    noise_scale: np.ndarray
    manifest: dict

    @property
    def genes(self) -> int:
        return int(self.reference.shape[1])

    def validate(self) -> None:
        groups, genes = self.plate_mean.shape
        if self.group_context.shape != (groups,):
            raise ValueError("group_context shape mismatch")
        if self.context_mean.ndim != 2 or self.context_mean.shape[1] != genes:
            raise ValueError("context_mean shape mismatch")
        for name, value in (
            ("within_variance", self.within_variance),
            ("weight", self.weight),
            ("reference", self.reference),
        ):
            if value.shape != (groups, genes):
                raise ValueError(f"{name} shape mismatch")
        if self.control_count.shape != (groups,):
            raise ValueError("control_count shape mismatch")
        if self.tau2.shape != (genes,):
            raise ValueError("tau2 shape mismatch")
        if self.noise_scale.shape != (genes,):
            raise ValueError("noise_scale shape mismatch")
        if self.row_group.ndim != 1:
            raise ValueError("row_group must be one-dimensional")
        if np.any(self.row_group < -1) or np.any(self.row_group >= groups):
            raise ValueError("row_group contains an invalid reference group")
        if groups and (self.group_context.min() < 0 or self.group_context.max() >= len(self.context_mean)):
            raise ValueError("group_context out of range")
        if not np.isfinite(self.reference).all() or not np.isfinite(self.weight).all():
            raise ValueError("non-finite reference assets")
        for name, value in (
            ("plate_mean", self.plate_mean),
            ("context_mean", self.context_mean),
            ("within_variance", self.within_variance),
            ("tau2", self.tau2),
        ):
            if not np.isfinite(value).all():
                raise ValueError(f"non-finite {name}")
        if np.any(self.within_variance < 0) or np.any(self.tau2 <= 0):
            raise ValueError("variance assets must be non-negative/positive")
        if np.any(self.control_count < 2):
            raise ValueError("every reference group needs at least two controls")
        if np.any(self.weight < 0) or np.any(self.weight > 1):
            raise ValueError("empirical-Bayes weights outside [0,1]")
        if not np.isfinite(self.noise_scale).all() or np.any(self.noise_scale <= 0):
            raise ValueError("noise scale must be finite and positive")

    def rows_reference(
        self,
        rows: np.ndarray,
        row_context: np.ndarray,
        columns: np.ndarray | None = None,
        *,
        mode: str = "eb",
    ) -> np.ndarray:
        """Absolute reference for treated rows, with context fallback."""

        if mode not in REFERENCE_MODES:
            raise ValueError(f"unknown reference mode {mode!r}; expected {REFERENCE_MODES}")

        rows = np.asarray(rows, dtype=np.int64)
        contexts = np.asarray(row_context, dtype=np.int64)[rows]
        groups = self.row_group[rows]
        context = self.context_mean[contexts]
        table = self.reference if mode == "eb" else self.plate_mean
        if columns is not None:
            columns = np.asarray(columns, dtype=np.int64)
            context = context[:, columns]
            table = table[:, columns]
        output = _as_float32(context.copy())
        # The context arm deliberately ignores an available plate.  The two
        # plate-aware arms retain context fallback for genuinely unmatched rows.
        matched = (groups >= 0) & (mode != "context")
        if matched.any():
            output[matched] = table[groups[matched]]
        return output

    def rows_scale(
        self, rows: np.ndarray, columns: np.ndarray | None = None
    ) -> np.ndarray:
        """Train-control-only gene noise scale, broadcast over requested rows.

        This is deliberately not a learned panel scalar or model input.  A new
        dataset obtains it from its own controls using the same fixed formula.
        """

        scale = self.noise_scale
        if columns is not None:
            scale = scale[np.asarray(columns, dtype=np.int64)]
        return np.broadcast_to(scale, (len(rows), len(scale))).astype(np.float32)

    @cached_property
    def control_center(self) -> np.ndarray:
        """Gene-wise baseline level of this panel's train controls.

        Derived, never stored: adding an asset file would bump ``ASSET_VERSION``
        and invalidate the frozen delta tokenizer that is bound to the current
        ``reference_sha256``.  Groups are weighted equally, matching
        ``fit_gene_wise_eb``'s principle that no plate's row count may define a
        gene.  Like ``noise_scale`` this is a fixed formula over the panel's own
        train controls and carries no panel or dataset id; a new dataset obtains
        it the same way.
        """

        return _as_float32(
            np.asarray(self.plate_mean, dtype=np.float64).mean(axis=0)
        )

    def rows_control_target(
        self,
        rows: np.ndarray,
        row_context: np.ndarray,
        columns: np.ndarray | None = None,
        *,
        mode: str = "eb",
    ) -> np.ndarray:
        """Centred, noise-scaled ABSOLUTE control state for each row.

        This is what a control encoder consumes.  ``rows_reference`` already
        returns the absolute per-row baseline; centring by ``control_center``
        and dividing by ``noise_scale`` puts it in the same regime as the
        residual target so the unnormalised value MLP in ``GeneTokens`` needs
        no change.
        """

        reference = self.rows_reference(rows, row_context, columns, mode=mode)
        center = self.control_center
        if columns is not None:
            center = center[np.asarray(columns, dtype=np.int64)]
        return _as_float32(
            (reference - center) / self.rows_scale(rows, columns)
        )

    @cached_property
    def _loo_statistics(self) -> dict[str, np.ndarray | float]:
        """Aggregates needed to refit gene-wise EB after holding out one row.

        These are derived from the hashed sufficient statistics and cached only
        in memory.  Keeping context-wise offset sums makes a row-exact EB refit
        O(batch * genes), rather than O(batch * groups * genes).
        """

        plate = np.asarray(self.plate_mean, dtype=np.float64)
        context = np.asarray(self.context_mean, dtype=np.float64)
        within = np.maximum(np.asarray(self.within_variance, dtype=np.float64), 0.0)
        count = np.asarray(self.control_count, dtype=np.float64)
        offset = plate - context[self.group_context]
        noise = within / count[:, None]
        context_offset_sum = np.zeros(
            (len(context), self.genes), dtype=np.float64
        )
        context_group_count = np.bincount(
            self.group_context, minlength=len(context)
        ).astype(np.float64)
        for index in range(len(context)):
            context_offset_sum[index] = offset[self.group_context == index].sum(
                axis=0
            )
        degrees = np.maximum(count - 1.0, 1.0)
        return {
            "context_offset_sum": context_offset_sum,
            "context_group_count": context_group_count,
            "tau_numerator": np.sum(offset * offset - noise, axis=0),
            "variance_ss": np.sum(within * degrees[:, None], axis=0),
            "variance_df": float(degrees.sum()),
        }

    def _control_loo_components(
        self,
        values: np.ndarray,
        rows: np.ndarray,
        row_context: np.ndarray,
        is_control: np.ndarray,
        *,
        columns: np.ndarray | None = None,
        context_control_count: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Return exact train-control leave-one-out reference components.

        The cached EB tables deliberately describe treated rows: their plate and
        context means include every training control.  A control profile used as
        a tokenizer/DLM null target must not be subtracted from a mean containing
        itself, so callers that train on controls use this row-specific path.

        Returns ``(positions, matched, context_loo, plate_loo, eb_loo,
        variance_loo)`` where ``positions`` index the supplied ``rows`` and the
        remaining arrays contain only those control rows.  The within-plate
        variance and gene-wise between-plate EB prior are both refit without the
        held-out row.  If a two-control plate leaves only one observation, its
        unidentifiable variance is replaced by the pooled unbiased variance of
        all *other* plates (or the fixed 1e-6 floor in the degenerate one-plate
        case), so the held-out value cannot leak through the fallback.
        """

        rows = np.asarray(rows, dtype=np.int64)
        contexts_all = np.asarray(row_context, dtype=np.int64)
        controls_all = np.asarray(is_control, dtype=bool)
        context_count = np.asarray(context_control_count, dtype=np.int64)
        if len(context_count) != len(self.context_mean):
            raise ValueError("context_control_count does not match reference contexts")
        if len(contexts_all) != len(controls_all) or len(contexts_all) != len(self.row_group):
            raise ValueError("row context/control arrays do not align with reference rows")

        positions = np.flatnonzero(controls_all[rows])
        genes = self.genes if columns is None else len(np.asarray(columns))
        if not len(positions):
            empty = np.empty((0, genes), dtype=np.float32)
            return (
                positions,
                np.empty(0, dtype=bool),
                empty,
                empty.copy(),
                empty.copy(),
                empty.copy(),
            )

        control_rows = rows[positions]
        contexts = contexts_all[control_rows]
        groups = self.row_group[control_rows]
        if np.any(context_count[contexts] <= 1):
            raise RuntimeError("control leave-one-out requires at least two controls per context")

        if columns is None:
            x = np.asarray(values[control_rows], dtype=np.float32)
            context_table = self.context_mean
            plate_table = self.plate_mean
            variance_table = self.within_variance
        else:
            columns = np.asarray(columns, dtype=np.int64)
            x = np.asarray(values[control_rows][:, columns], dtype=np.float32)
            context_table = self.context_mean[:, columns]
            plate_table = self.plate_mean[:, columns]
            variance_table = self.within_variance[:, columns]

        n_context = context_count[contexts].astype(np.float32)[:, None]
        context_loo = (n_context * context_table[contexts] - x) / (n_context - 1.0)
        plate_loo = context_loo.copy()
        eb_loo = context_loo.copy()
        matched = groups >= 0
        variance_loo = np.zeros_like(context_loo)
        if matched.any():
            matched_groups = groups[matched]
            n_plate = self.control_count[matched_groups].astype(np.float64)[:, None]
            if np.any(n_plate <= 1):
                raise RuntimeError("control leave-one-out requires at least two controls per plate")
            local_mean = np.asarray(plate_table[matched_groups], dtype=np.float64)
            local_x = np.asarray(x[matched], dtype=np.float64)
            local_plate = (n_plate * local_mean - local_x) / (n_plate - 1.0)

            # Exact sample variance deletion for n>2.
            local_variance = np.asarray(
                variance_table[matched_groups], dtype=np.float64
            )
            m2 = (n_plate - 1.0) * local_variance
            m2_loo = m2 - (local_x - local_mean) * (local_x - local_plate)
            local_variance_loo = np.maximum(
                m2_loo / np.maximum(n_plate - 2.0, 1.0), 0.0
            )

            # n=2 has no row-deleted sample variance.  Pool only other plates,
            # excluding this plate's entire one-degree-of-freedom statistic.
            two = (n_plate[:, 0] == 2)
            if two.any():
                statistics = self._loo_statistics
                all_ss = np.asarray(statistics["variance_ss"])
                if columns is not None:
                    all_ss = all_ss[columns]
                all_df = float(statistics["variance_df"])
                selected_variance = local_variance[two]
                selected_df = n_plate[two] - 1.0
                other_df = all_df - selected_df
                pooled_other = np.divide(
                    all_ss[None, :] - selected_variance * selected_df,
                    other_df,
                    out=np.full_like(selected_variance, 1e-6),
                    where=other_df > 0,
                )
                local_variance_loo[two] = np.maximum(pooled_other, 1e-6)

            # Refit tau2 from the row-deleted plate/context sufficient
            # statistics.  Removing a control changes the context baseline for
            # every plate in that context, not just its own plate.
            statistics = self._loo_statistics
            old_offset = np.asarray(local_mean) - np.asarray(
                context_table[self.group_context[matched_groups]], dtype=np.float64
            )
            if columns is None:
                context_offset_sum = np.asarray(
                    statistics["context_offset_sum"]
                )[contexts[matched]]
                tau_numerator = np.asarray(statistics["tau_numerator"])[None, :]
            else:
                context_offset_sum = np.asarray(
                    statistics["context_offset_sum"]
                )[contexts[matched]][:, columns]
                tau_numerator = np.asarray(statistics["tau_numerator"])[
                    None, columns
                ]
            context_group_count = np.asarray(
                statistics["context_group_count"]
            )[contexts[matched]][:, None]
            context_shift = (
                np.asarray(context_table[contexts[matched]], dtype=np.float64)
                - np.asarray(context_loo[matched], dtype=np.float64)
            )
            updated_tau_numerator = (
                tau_numerator
                + 2.0 * context_shift * context_offset_sum
                + context_group_count * context_shift * context_shift
            )
            offset_after_context_loo = old_offset + context_shift
            local_offset = local_plate - np.asarray(
                context_loo[matched], dtype=np.float64
            )
            old_noise = local_variance / n_plate
            noise_loo = local_variance_loo / (n_plate - 1.0)
            updated_tau_numerator += (
                local_offset * local_offset
                - offset_after_context_loo * offset_after_context_loo
                + old_noise
                - noise_loo
            )
            tau2_loo = np.maximum(
                updated_tau_numerator / len(self.plate_mean), 1e-6
            )
            weight = tau2_loo / (tau2_loo + noise_loo + 1e-6)
            plate_loo[matched] = local_plate
            eb_loo[matched] = context_loo[matched] + weight * (
                local_plate - context_loo[matched]
            )
            variance_loo[matched] = local_variance_loo
        return (
            positions,
            matched,
            _as_float32(context_loo),
            _as_float32(plate_loo),
            _as_float32(eb_loo),
            _as_float32(variance_loo),
        )

    def rows_training_reference(
        self,
        values: np.ndarray,
        rows: np.ndarray,
        row_context: np.ndarray,
        is_control: np.ndarray,
        *,
        columns: np.ndarray | None = None,
        context_control_count: np.ndarray,
        mode: str = "eb",
    ) -> np.ndarray:
        """Reference for mixed treated/control training batches.

        Treated rows use the frozen train-control table.  Control rows are
        replaced by their exact leave-one-out context/plate/EB reference.
        """

        output = self.rows_reference(rows, row_context, columns, mode=mode)
        positions, _, context_loo, plate_loo, eb_loo, _ = self._control_loo_components(
            values,
            rows,
            row_context,
            is_control,
            columns=columns,
            context_control_count=context_control_count,
        )
        if len(positions):
            replacement = {
                "context": context_loo,
                "plate": plate_loo,
                "eb": eb_loo,
            }[mode]
            output[positions] = replacement
        return _as_float32(output)

    def rows_features(
        self,
        rows: np.ndarray,
        row_context: np.ndarray,
        columns: np.ndarray | None = None,
        *,
        mode: str = "eb",
    ) -> np.ndarray:
        """Return per-gene model features.

        Channels are ``reference``, ``plate-context offset``, ``log1p(n)``,
        ``log(within variance + eps)`` and ``matched``.  They contain no panel id.
        """

        if mode not in REFERENCE_MODES:
            raise ValueError(f"unknown reference mode {mode!r}; expected {REFERENCE_MODES}")
        rows = np.asarray(rows, dtype=np.int64)
        groups = self.row_group[rows]
        reference = self.rows_reference(rows, row_context, columns, mode=mode)
        genes = reference.shape[1]
        offset_table = self.plate_mean - self.context_mean[self.group_context]
        variance_table = self.within_variance
        if columns is not None:
            columns = np.asarray(columns, dtype=np.int64)
            offset_table = offset_table[:, columns]
            variance_table = variance_table[:, columns]
        clipped = np.clip(groups, 0, None)
        matched = (groups >= 0) & (mode != "context")
        offset = np.zeros_like(reference)
        variance = np.zeros_like(reference)
        count = np.zeros((len(rows), 1), dtype=np.float32)
        if matched.any():
            offset[matched] = offset_table[clipped[matched]]
            variance[matched] = variance_table[clipped[matched]]
            count[matched, 0] = self.control_count[clipped[matched]]
        return np.stack(
            [
                reference,
                offset,
                np.broadcast_to(np.log1p(count), (len(rows), genes)),
                np.log(np.maximum(variance, 1e-8)),
                np.broadcast_to(matched.astype(np.float32)[:, None], (len(rows), genes)),
            ],
            axis=-1,
        ).astype(np.float32)

    def rows_training_features(
        self,
        values: np.ndarray,
        rows: np.ndarray,
        row_context: np.ndarray,
        is_control: np.ndarray,
        *,
        columns: np.ndarray | None = None,
        context_control_count: np.ndarray,
        mode: str = "eb",
    ) -> np.ndarray:
        """Model-facing reliability features with control leave-one-out."""

        rows = np.asarray(rows, dtype=np.int64)
        features = self.rows_features(rows, row_context, columns, mode=mode)
        (
            positions,
            matched,
            context_loo,
            plate_loo,
            eb_loo,
            variance_loo,
        ) = self._control_loo_components(
            values,
            rows,
            row_context,
            is_control,
            columns=columns,
            context_control_count=context_control_count,
        )
        if not len(positions):
            return features

        reference = {"context": context_loo, "plate": plate_loo, "eb": eb_loo}[mode]
        features[positions, :, 0] = reference
        # Context mode intentionally exposes no plate metadata, exactly like
        # rows_features().  Plate-aware modes expose LOO offset/reliability.
        features[positions, :, 1:] = 0.0
        if mode != "context" and matched.any():
            control_rows = rows[positions]
            groups = self.row_group[control_rows]
            selected = np.flatnonzero(matched)
            matched_groups = groups[matched]
            effective_count = self.control_count[matched_groups] - 1
            features[positions[selected], :, 1] = (
                plate_loo[matched] - context_loo[matched]
            )
            features[positions[selected], :, 2] = np.log1p(effective_count)[:, None]
            features[positions[selected], :, 3] = np.log(
                np.maximum(variance_loo[matched], 1e-8)
            )
            features[positions[selected], :, 4] = 1.0
        return features.astype(np.float32, copy=False)


def fit_gene_wise_eb(
    plate_mean: np.ndarray,
    context_mean: np.ndarray,
    group_context: np.ndarray,
    within_variance: np.ndarray,
    control_count: np.ndarray,
    *,
    variance_floor: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit shared gene-wise reliability from train-control sufficient stats.

    Returns ``(tau2, weight, reference)``.  The estimator has no learned panel
    parameter; a group influences its own reference only through its controls.
    """

    plate = np.asarray(plate_mean, dtype=np.float64)
    context = np.asarray(context_mean, dtype=np.float64)
    group_context = np.asarray(group_context, dtype=np.int64)
    within = np.maximum(np.asarray(within_variance, dtype=np.float64), 0.0)
    count = np.asarray(control_count, dtype=np.float64)
    if plate.ndim != 2 or within.shape != plate.shape:
        raise ValueError("plate_mean and within_variance must have equal 2-D shapes")
    if context.ndim != 2 or context.shape[1] != plate.shape[1]:
        raise ValueError("context_mean gene axis mismatch")
    if group_context.shape != (plate.shape[0],):
        raise ValueError("group_context shape mismatch")
    if count.shape != (plate.shape[0],) or np.any(count < 2):
        raise ValueError("every reference group needs at least two controls")
    if group_context.min(initial=0) < 0 or group_context.max(initial=-1) >= len(context):
        raise ValueError("group_context out of range")

    offset = plate - context[group_context]
    observation_noise = within / count[:, None]
    # Method-of-moments EB variance.  Equal group weighting makes the rule
    # independent of panel row count and avoids letting L1000 define every gene.
    tau2 = np.maximum(np.mean(offset * offset - observation_noise, axis=0), variance_floor)
    weight = tau2[None, :] / (tau2[None, :] + observation_noise + variance_floor)
    weight = np.clip(weight, 0.0, 1.0)
    reference = context[group_context] + weight * offset
    return _as_float32(tau2), _as_float32(weight), _as_float32(reference)


def make_assets(
    *,
    row_group: np.ndarray,
    group_context: np.ndarray,
    plate_mean: np.ndarray,
    context_mean: np.ndarray,
    within_variance: np.ndarray,
    control_count: np.ndarray,
    source: str = "synthetic",
) -> GeneWiseEBReference:
    tau2, weight, reference = fit_gene_wise_eb(
        plate_mean, context_mean, group_context, within_variance, control_count
    )
    within = np.maximum(np.asarray(within_variance, dtype=np.float64), 0.0)
    degrees = np.maximum(np.asarray(control_count, dtype=np.float64) - 1.0, 1.0)
    pooled_variance = (within * degrees[:, None]).sum(axis=0) / degrees.sum()
    positive = pooled_variance[np.isfinite(pooled_variance) & (pooled_variance > 0)]
    if not len(positive):
        raise ValueError("controls contain no positive within-group variance")
    # The lower decile is a deterministic robustness floor: it prevents nearly
    # constant genes from acquiring unbounded standardized targets while keeping
    # the scale entirely measurable from a new dataset's controls.
    noise_floor = max(float(np.quantile(positive, 0.1)), 1e-8)
    noise_scale = _as_float32(np.sqrt(np.maximum(pooled_variance, noise_floor)))
    arrays = (
        np.ascontiguousarray(row_group, dtype=np.int64),
        np.ascontiguousarray(group_context, dtype=np.int64),
        _as_float32(plate_mean),
        _as_float32(context_mean),
        _as_float32(within_variance),
        np.ascontiguousarray(control_count, dtype=np.int64),
        tau2,
        weight,
        reference,
        noise_scale,
    )
    manifest = {
        "version": ASSET_VERSION,
        "method": "gene_wise_empirical_bayes",
        "source": source,
        "rows": int(len(arrays[0])),
        "groups": int(len(arrays[1])),
        "contexts": int(arrays[3].shape[0]),
        "genes": int(arrays[2].shape[1]),
        "noise_normalization": {
            "method": "pooled_within_control_sd_per_gene",
            "variance_floor_quantile": 0.1,
            "variance_floor": noise_floor,
            "scale_median": float(np.median(noise_scale)),
        },
        "reference_sha256": _hash_arrays(*arrays),
    }
    assets = GeneWiseEBReference(*arrays, manifest)
    assets.validate()
    return assets


FILES = {
    "row_group": "row_group.npy",
    "group_context": "group_context.npy",
    "plate_mean": "plate_mean.npy",
    "context_mean": "context_mean.npy",
    "within_variance": "within_variance.npy",
    "control_count": "control_count.npy",
    "tau2": "tau2.npy",
    "weight": "weight.npy",
    "reference": "reference.npy",
    "noise_scale": "noise_scale.npy",
}


def save_assets(assets: GeneWiseEBReference, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, filename in FILES.items():
        np.save(directory / filename, getattr(assets, name))
    (directory / "reference.json").write_text(json.dumps(assets.manifest, indent=2))


def load_assets(directory: Path, *, verify: bool = True) -> GeneWiseEBReference:
    manifest = json.loads((directory / "reference.json").read_text())
    if manifest.get("version") != ASSET_VERSION:
        raise RuntimeError(f"unsupported V2 reference version {manifest.get('version')}")
    values = {name: np.load(directory / filename, mmap_mode="r") for name, filename in FILES.items()}
    assets = GeneWiseEBReference(**values, manifest=manifest)
    assets.validate()
    if verify:
        actual = _hash_arrays(*(values[name] for name in FILES))
        if actual != manifest["reference_sha256"]:
            raise RuntimeError(f"reference hash mismatch: {actual} != {manifest['reference_sha256']}")
    return assets
