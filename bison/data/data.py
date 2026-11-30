"""Canonical eight-panel data view for V2 training."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "multi_ae"
if str(OLD) not in sys.path:
    sys.path.insert(0, str(OLD))

from prepare_v3 import PREPARED_ROOT, PROJECT_ROOT  # noqa: E402
from splits import PANEL_OF  # noqa: E402

from bison.data.reference import REFERENCE_MODES, GeneWiseEBReference, load_assets  # noqa: E402
from overlap import benchmark_keys  # noqa: E402


DEFAULT_REFERENCE_ROOT = PROJECT_ROOT / "artifacts" / "tokenizer_dlm_v2" / "reference"
DEFAULT_FEATURE_ROOT = PROJECT_ROOT / "artifacts" / "dlm_features"
DEFAULT_OVERLAP_ROOT = PROJECT_ROOT / "artifacts" / "tokenizer_dlm_v2" / "overlap"


@dataclass
class ProfileBatch:
    rows: np.ndarray
    core_gene_ids: np.ndarray
    core_delta: np.ndarray
    core_scale: np.ndarray
    full_gene_ids: np.ndarray
    full_delta: np.ndarray
    tail_gene_ids: np.ndarray
    tail_delta: np.ndarray
    tail_scale: np.ndarray
    reference_gene_ids: np.ndarray
    reference_features: np.ndarray
    compound: np.ndarray
    scalars: np.ndarray


@dataclass
class ControlBatch:
    """One draw for the absolute-control encoder.

    ``a`` and ``b`` are two independently sampled gene views of the SAME control
    units; ``q`` is a third independent view used only as the decode query, so
    the reconstruction target is held out from both encoders.
    """

    rows: np.ndarray
    a_gene_ids: np.ndarray
    a_target: np.ndarray
    b_gene_ids: np.ndarray
    b_target: np.ndarray
    q_gene_ids: np.ndarray
    q_target: np.ndarray
    q_scale: np.ndarray


TARGET_MODES = ("residual", "control")


class V2Panel:
    """Memory-mapped panel with group-uniform treated-row sampling."""

    def __init__(
        self,
        dataset: str,
        *,
        split: str = "train",
        prepared_root: Path = PREPARED_ROOT,
        reference_root: Path = DEFAULT_REFERENCE_ROOT,
        feature_root: Path = DEFAULT_FEATURE_ROOT,
        overlap_root: Path = DEFAULT_OVERLAP_ROOT,
        reference_mode: str = "eb",
        target: str = "residual",
        verify_reference: bool = True,
    ) -> None:
        if dataset not in PANEL_OF:
            raise ValueError(f"unknown canonical dataset {dataset!r}")
        self.dataset = dataset
        self.panel = PANEL_OF[dataset]
        if reference_mode not in REFERENCE_MODES:
            raise ValueError(
                f"unknown reference mode {reference_mode!r}; expected {REFERENCE_MODES}"
            )
        if target not in TARGET_MODES:
            raise ValueError(f"unknown target {target!r}; expected {TARGET_MODES}")
        self.reference_mode = reference_mode
        self.target = target
        self.directory = prepared_root / self.panel
        self.values = np.load(self.directory / "values.npy", mmap_mode="r")
        self.gene_ids = np.load(self.directory / "vocab_index.npy").astype(np.int64)
        self.context = np.load(self.directory / "context.npy").astype(np.int64)
        self.partition = np.load(self.directory / "partition.npy", allow_pickle=True)
        self.is_control = np.load(self.directory / "is_control.npy").astype(bool)
        self.reference: GeneWiseEBReference = load_assets(
            reference_root / self.panel, verify=verify_reference
        )
        if len(self.reference.row_group) != len(self.values):
            raise RuntimeError(f"{dataset}: reference rows do not align with prepared values")

        benchmark = np.load(prepared_root / f"{dataset}_benchmark_vocab_index.npy")
        position = {int(gene): index for index, gene in enumerate(self.gene_ids)}
        missing = [int(gene) for gene in benchmark if int(gene) not in position]
        if missing:
            raise RuntimeError(f"{dataset}: {len(missing)} benchmark genes missing from panel")
        self.core_local = np.asarray([position[int(gene)] for gene in benchmark], dtype=np.int64)
        core_mask = np.zeros(len(self.gene_ids), dtype=bool)
        core_mask[self.core_local] = True
        self.tail_local = np.flatnonzero(~core_mask).astype(np.int64)

        features = np.load(feature_root / f"{dataset}.npz", allow_pickle=True)
        if not np.array_equal(features["partition"], self.partition):
            raise RuntimeError(f"{dataset}: conditioning feature split is misaligned")
        self.compound = features["compound"].astype(np.int64)
        self.scalars = features["scalars"].astype(np.float32)
        if not (len(self.compound) == len(self.scalars) == len(self.values)):
            raise RuntimeError(f"{dataset}: conditioning rows are misaligned")

        keep = (self.partition == split) & ~self.is_control
        if split == "train" and target == "residual":
            # The strict global-overlap mask constrains which TREATED rows may
            # carry a residual target.  The control encoder never reads treated
            # rows, so requiring a mask built for a different prepared root
            # would fail for no benefit.
            strict_path = overlap_root / f"{dataset}_train_keep.npy"
            if not strict_path.exists():
                raise RuntimeError(
                    f"{dataset}: strict global-overlap asset missing: {strict_path}; "
                    "use the matching overlap mask from the prepared benchmark bundle"
                )
            strict = np.load(strict_path).astype(bool)
            if strict.shape != keep.shape or np.any(strict & ~keep):
                raise RuntimeError(f"{dataset}: global-overlap mask is invalid")
            self.global_overlap_removed = int((keep & ~strict).sum())
            keep = strict
        else:
            self.global_overlap_removed = 0
        self.rows = np.flatnonzero(keep).astype(np.int64)
        if not len(self.rows):
            raise RuntimeError(f"{dataset}: split {split!r} has no treated rows")
        keys = benchmark_keys(dataset, prepared_root)
        if len(keys) != len(self.values):
            raise RuntimeError(f"{dataset}: benchmark keys are misaligned")
        codes, _ = pd.factorize(pd.MultiIndex.from_arrays(keys.T), sort=True)
        row_codes = codes[self.rows]
        self.groups = [self.rows[row_codes == group] for group in np.unique(row_codes)]
        self.control_units = self._enumerate_control_units()

    def _enumerate_control_units(self) -> np.ndarray:
        """One representative row per distinct absolute control state.

        ``rows_control_target`` is a pure function of ``(row_group, context)``,
        so a representative row identifies its unit exactly.  Units are NOT
        filtered by partition: the EB reference is a train-control statistic
        attached to every row regardless of that row's own split, and it is a
        model input rather than a label.  Restricting units would protect
        nothing and would only degrade the codes for val/test rows.
        """

        group = np.asarray(self.reference.row_group, dtype=np.int64)
        representatives: list[int] = []
        matched = np.flatnonzero(group >= 0)
        if len(matched):
            order = np.argsort(group[matched], kind="stable")
            ordered = matched[order]
            first = np.flatnonzero(
                np.r_[True, group[ordered][1:] != group[ordered][:-1]]
            )
            representatives.extend(ordered[first].tolist())
        unmatched = np.flatnonzero(group < 0)
        if len(unmatched):
            context = np.asarray(self.context, dtype=np.int64)[unmatched]
            order = np.argsort(context, kind="stable")
            ordered = unmatched[order]
            first = np.flatnonzero(
                np.r_[True, context[order][1:] != context[order][:-1]]
            )
            representatives.extend(ordered[first].tolist())
        if not representatives:
            raise RuntimeError(f"{self.dataset}: no control units to enumerate")
        return np.asarray(sorted(representatives), dtype=np.int64)

    def draw_rows(
        self, batch_size: int, rng: np.random.Generator, *, group_uniform: bool = True
    ) -> np.ndarray:
        if not group_uniform:
            return rng.choice(self.rows, size=batch_size, replace=True)
        groups = rng.integers(0, len(self.groups), size=batch_size)
        return np.asarray(
            [rng.choice(self.groups[int(group)]) for group in groups], dtype=np.int64
        )

    def _delta(self, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        values = np.asarray(self.values[rows][:, columns], dtype=np.float32)
        reference = self.reference.rows_reference(
            rows, self.context, columns, mode=self.reference_mode
        )
        scale = self.reference.rows_scale(rows, columns)
        return (values - reference) / scale

    def _control_target(
        self, rows: np.ndarray, columns: np.ndarray, *, noise: np.random.Generator | None
    ) -> np.ndarray:
        """Centred absolute control state, optionally with plate-mean noise.

        The noise model is the true sampling distribution of a plate mean,
        ``sd = sqrt(within_variance / control_count)``, so a noisy draw is a
        physically realisable estimate of the same state.  It is applied to the
        ENCODER INPUT only; the decode target stays clean, which turns the task
        into denoising and suppresses learning a hash of the gene values.
        """

        target = self.reference.rows_control_target(
            rows, self.context, columns, mode=self.reference_mode
        )
        if noise is None:
            return target
        group = np.asarray(self.reference.row_group, dtype=np.int64)[rows]
        matched = group >= 0
        if not matched.any():
            return target
        within = np.asarray(self.reference.within_variance, dtype=np.float64)
        count = np.asarray(self.reference.control_count, dtype=np.float64)
        scale = np.asarray(self.reference.noise_scale, dtype=np.float64)[columns]
        sd = np.sqrt(
            np.maximum(within[group[matched]][:, columns], 0.0)
            / np.maximum(count[group[matched]], 1.0)[:, None]
        )
        target = np.array(target, dtype=np.float32, copy=True)
        target[matched] += (
            noise.standard_normal(sd.shape) * sd / scale[None, :]
        ).astype(np.float32)
        return target

    def draw_control_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        view_genes: int = 2048,
        query_genes: int = 2048,
        template_mix: float = 0.5,
        token_budget: int = 420_000,
        input_noise_fraction: float = 0.5,
        max_view_fraction: float = 0.75,
        units: np.ndarray | None = None,
    ) -> ControlBatch:
        """Three independent gene views of a batch of control units.

        Unlike ``draw_batch`` the paired view is drawn independently rather than
        being a superset of the primary one, so L1000 -- whose measured list has
        no tail beyond the benchmark panel -- receives a real gene-list
        invariance signal instead of comparing a view against itself.
        """

        if self.target != "control":
            raise RuntimeError(f"{self.dataset}: panel was not built with target='control'")
        pool = self.control_units if units is None else np.asarray(units, dtype=np.int64)
        genes = len(self.gene_ids)
        # A view must be a STRICT subset, otherwise two "independent" draws of a
        # narrow panel are the same full gene set and the invariance term is
        # identically zero -- the defect that left both L1000 phases with
        # consistency == 0.0 in the completed 120k residual run.
        ceiling = max(1, int(genes * max_view_fraction))
        view = min(view_genes, ceiling)
        query = min(query_genes, ceiling)

        def draw_view(size: int) -> np.ndarray:
            return np.sort(rng.choice(genes, size=size, replace=False))

        a = self.core_local if rng.uniform() < template_mix else draw_view(view)
        b = draw_view(view)
        q = draw_view(query)
        span = len(a) + len(b) + len(q)
        rows_per_step = max(4, min(batch_size, max(1, token_budget // max(span, 1))))
        rows = rng.choice(pool, size=rows_per_step, replace=True).astype(np.int64)
        noisy = rng if rng.uniform() < input_noise_fraction else None
        return ControlBatch(
            rows=rows,
            a_gene_ids=self.gene_ids[a],
            a_target=self._control_target(rows, a, noise=noisy),
            b_gene_ids=self.gene_ids[b],
            b_target=self._control_target(rows, b, noise=noisy),
            q_gene_ids=self.gene_ids[q],
            q_target=self._control_target(rows, q, noise=None),
            q_scale=self.reference.rows_scale(rows, q),
        )

    def draw_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        tail_genes: int = 512,
        reference_genes: int = 512,
        group_uniform: bool = True,
    ) -> ProfileBatch:
        rows = self.draw_rows(batch_size, rng, group_uniform=group_uniform)
        core = self.core_local
        if len(self.tail_local):
            count = min(tail_genes, len(self.tail_local))
            tail = np.sort(rng.choice(self.tail_local, size=count, replace=False))
            full = np.concatenate([core, tail])
        else:
            # L1000 has no full-gene tail.  A random core subset still provides
            # the paired-view invariance signal without inventing unmeasured genes.
            count = min(max(1, len(core) // 2), tail_genes)
            tail = np.sort(rng.choice(core, size=count, replace=False))
            full = core
        if len(full) > reference_genes:
            ref = np.sort(rng.choice(full, size=reference_genes, replace=False))
        else:
            ref = full
        return ProfileBatch(
            rows=rows,
            core_gene_ids=self.gene_ids[core],
            core_delta=self._delta(rows, core),
            core_scale=self.reference.rows_scale(rows, core),
            full_gene_ids=self.gene_ids[full],
            full_delta=self._delta(rows, full),
            tail_gene_ids=self.gene_ids[tail],
            tail_delta=self._delta(rows, tail),
            tail_scale=self.reference.rows_scale(rows, tail),
            reference_gene_ids=self.gene_ids[ref],
            reference_features=self.reference.rows_features(
                rows, self.context, ref, mode=self.reference_mode
            ),
            compound=self.compound[rows],
            scalars=self.scalars[rows],
        )
