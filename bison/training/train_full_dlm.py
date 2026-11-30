"""Train one adaptive-control masked DLM on canonical measured-full tokens.

This is the deliberately short path selected for the current experiment:
freeze the 128-token adaptive-EB tokenizer, train a chained-digit MDLM directly
on its full-view token dump, and learn the reference-set encoder jointly.  It
does not require a deterministic predictor and never consumes panel/dataset ids.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.multi_ae.prepare_v3 import PREPARED_ROOT  # noqa: E402
from scripts.multi_ae.splits import HANDOFF, PANEL_OF  # noqa: E402
from scripts.multi_ae.tokenize_v3 import load_tokenizer  # noqa: E402
from bison.models.models import (  # noqa: E402
    AdaptiveControlMaskedDLM,
    adaptive_masked_diffusion_loss,
)
from bison.evaluation.plate_matched_control_eval import (  # noqa: E402
    ControlMatcher,
    dataset_metadata,
    group_positions,
)
from bison.data.reference import load_assets  # noqa: E402
from bison.models.molecular_kernel import (  # noqa: E402
    TanimotoResidualConditioner, training_compound_ids,
)
from bison.training.decoder_adaptation import (  # noqa: E402
    enable_decoder_adaptation, decoder_adaptation_state, load_decoder_adaptation,
    preservation_loss,
)
from bison.training.training_state import (  # noqa: E402
    assert_resume_arguments,
    collect_rng_states,
    restore_rng_state,
)


DEFAULT_REFERENCE_ROOT = PROJECT_ROOT / "artifacts/tokenizer_dlm_v2/reference"
DEFAULT_FEATURE_ROOT = PROJECT_ROOT / "artifacts/dlm_features"
DEFAULT_UNIMOL_FEATURE_ROOT = (
    PROJECT_ROOT / "artifacts/unimol_features_unseen_drug_seed2027_all_data_hvg"
)
GROUP_DELTA_CONTRACT = "plate_control_then_combine_replicates_then_score_v1"


def file_sha256(path: Path, block: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-root", type=Path, required=True)
    parser.add_argument("--token-root", type=Path, required=True)
    parser.add_argument("--datasets", default=",".join(PANEL_OF))
    parser.add_argument(
        "--dataset-sampling",
        choices=("sqrt_train_rows", "equal"),
        default="sqrt_train_rows",
        help="probability used to select the next training dataset",
    )
    parser.add_argument("--prepared-root", type=Path, default=PREPARED_ROOT)
    parser.add_argument("--handoff-root", type=Path, default=HANDOFF)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument(
        "--separate-effect-path",
        action="store_true",
        help="separate control/context base memory from gated perturbation effect",
    )
    parser.add_argument(
        "--freeze-base-for-effect",
        action="store_true",
        help=(
            "with a warm-started separate effect path, freeze the reference and "
            "base DLM and optimize only Morgan/Uni-Mol effect modules"
        ),
    )
    parser.add_argument(
        "--init-model-from",
        type=Path,
        default=None,
        help=(
            "strictly initialize the same architecture from a learned DLM "
            "checkpoint while resetting optimizer and scheduler state"
        ),
    )
    parser.add_argument(
        "--train-conditioning-only",
        action="store_true",
        help=(
            "after same-model initialization, freeze reference/generator/head "
            "and optimize only molecule plus dose/time conditioning encoders"
        ),
    )
    parser.add_argument(
        "--conditioning-adapter-scope",
        choices=("all", "molecule", "scalars"),
        default="all",
        help=(
            "when training only conditioning, select all conditioning encoders, "
            "only the molecular encoder, or only dose/time scalar encoders"
        ),
    )
    parser.add_argument(
        "--unimol-feature-root", type=Path, default=DEFAULT_UNIMOL_FEATURE_ROOT
    )
    parser.add_argument("--unimol-query-tokens", type=int, default=4)
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--morgan-tokens", type=int, default=4)
    parser.add_argument("--decoder-adaptation", choices=("none", "readout", "boundary"), default="none")
    parser.add_argument("--decoder-lr", type=float, default=1e-5)
    parser.add_argument("--decoder-preservation-weight", type=float, default=1.0)
    parser.add_argument(
        "--molecular-kernel-power", type=int, choices=(0, 1, 2), default=0,
        help="TRAIN fingerprint kernel correction inside molecular condition tokens; zero disables",
    )
    parser.add_argument(
        "--compound-bottleneck",
        type=int,
        default=0,
        help=(
            "low-rank hidden width for the Morgan encoder; zero uses model dim. "
            "Small values regularize unseen-molecule transfer."
        ),
    )
    parser.add_argument(
        "--morgan-bit-dropout",
        type=float,
        default=0.0,
        help="training-only probability of hiding each Morgan bit",
    )
    parser.add_argument("--reference-tokens", type=int, default=4)
    parser.add_argument("--control-code-root", type=Path, default=None)
    parser.add_argument("--control-slots", type=int, default=0)
    parser.add_argument(
        "--reference-feature-channels", default="0,1,2,3,4",
        help="which of the 5 gene-wise reference channels reach the pooled encoder",
    )
    parser.add_argument("--reference-blocks", type=int, default=2)
    parser.add_argument(
        "--digit-head", choices=["independent", "chained"], default="chained"
    )
    parser.add_argument("--guidance-dropout", type=float, default=0.1)
    parser.add_argument(
        "--reference-gain",
        action="store_true",
        help=(
            "learn a per-gene gain on the eb-minus-plate reference offset from "
            "the pooled plate statistics, replacing a hand-set per-dataset "
            "shrinkage constant"
        ),
    )
    parser.add_argument(
        "--reference-gain-mode",
        choices=["gene", "plate"],
        default="gene",
        help=(
            "'gene' lets the gain vary per gene; 'plate' is blind to gene "
            "identity so it can only use the pooled control count and "
            "within-plate variance, which is what has to transfer to a "
            "panel with a different gene vocabulary"
        ),
    )
    parser.add_argument(
        "--guidance-scope",
        choices=["all", "perturbation"],
        default="all",
        help=(
            "what classifier-free dropout removes. 'all' replaces every "
            "condition token with a learned null (legacy). 'perturbation' "
            "replaces only compound and dose/time with the observed vehicle "
            "control and keeps the reference tokens, so guidance amplifies "
            "the molecule rather than the plate reference."
        ),
    )
    parser.add_argument(
        "--mask-schedule", choices=["linear", "cosine"], default="linear"
    )
    parser.add_argument("--delta-weight", type=float, default=0.5)
    parser.add_argument(
        "--delta-batch-size",
        type=int,
        default=4,
        help="number of complete condition groups sampled per rank for delta loss",
    )
    parser.add_argument(
        "--delta-sampling",
        choices=["uniform", "same_context_dose_time"],
        default="uniform",
        help=(
            "sample delta groups independently (legacy) or from one matched "
            "context/dose/time layer so cross-drug objectives cannot use context"
        ),
    )
    parser.add_argument(
        "--delta-set-size",
        type=int,
        default=1,
        help=(
            "number of matched drug groups decoded together; 1 preserves the "
            "legacy one-condition memory path and values above 1 enable "
            "cross-drug losses"
        ),
    )
    parser.add_argument(
        "--drug-contrast-weight",
        type=float,
        default=0.0,
        help="weight of symmetric matched-drug InfoNCE inside each delta set",
    )
    parser.add_argument(
        "--drug-contrast-temperature", type=float, default=0.1
    )
    parser.add_argument(
        "--drug-difference-weight",
        type=float,
        default=0.0,
        help="weight of Pearson loss on every within-layer drug-response difference",
    )
    parser.add_argument(
        "--molecule-swap-weight",
        type=float,
        default=0.0,
        help=(
            "weight of the fixed-nonchemical-input molecule-swap ranking loss; "
            "requires matched sets and soft_expected decoding"
        ),
    )
    parser.add_argument(
        "--molecule-swap-margin",
        type=float,
        default=0.05,
        help="required correct-minus-swapped target-correlation margin",
    )
    parser.add_argument(
        "--molecule-swap-difference-weight",
        type=float,
        default=0.0,
        help=(
            "weight of response-difference Pearson loss when only the "
            "molecule input is exchanged"
        ),
    )
    parser.add_argument(
        "--delta-mode",
        choices=["soft_expected", "paired_st_gumbel"],
        default="soft_expected",
    )
    parser.add_argument("--delta-temperature", type=float, default=1.0)
    parser.add_argument("--validate-delta-batches", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-fraction", type=float, default=1 / 30)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--validate-every", type=int, default=2_000)
    parser.add_argument("--validate-batches", type=int, default=10)
    parser.add_argument("--checkpoint-every", type=int, default=10_000)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ddp-backend", choices=["gloo", "nccl"], default="gloo")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="warm-start shared weights without restoring optimizer or step",
    )
    return parser.parse_args()


def control_scalars(scalars: np.ndarray) -> np.ndarray:
    """Remove drug and dose while preserving time and the control indicator."""

    scalars = np.asarray(scalars, dtype=np.float32)
    if scalars.ndim != 2 or scalars.shape[1] != 5:
        raise ValueError("adaptive DLM control conditioning requires five scalars")
    output = np.zeros_like(scalars)
    output[:, 1] = 1.0
    output[:, 2:4] = scalars[:, 2:4]
    output[:, 4] = 1.0
    return output


class FullTokenPanel:
    """Aligned full tokens and adaptive-control conditions for one dataset."""

    def __init__(
        self,
        dataset: str,
        split: str,
        *,
        token_root: Path,
        token_summary: dict,
        prepared_root: Path,
        handoff_root: Path | None = None,
        reference_root: Path,
        feature_root: Path,
        tokenizer_scale: float,
        control_code_root: Path | None = None,
    ) -> None:
        self.dataset = dataset
        self.panel = PANEL_OF[dataset]
        entry = token_summary["datasets"][dataset]
        full = entry["views"]["full"]
        self.tokens = np.load(token_root / f"{dataset}_full_tokens.npy", mmap_mode="r")
        self.reference_local = np.load(
            token_root / f"{dataset}_reference_local.npy"
        ).astype(np.int64)

        directory = prepared_root / self.panel
        self.values = np.load(directory / "values.npy", mmap_mode="r")
        self.gene_ids = np.load(directory / "vocab_index.npy").astype(np.int64)
        self.context = np.load(directory / "context.npy").astype(np.int64)
        self.partition = np.load(directory / "partition.npy", allow_pickle=True)
        self.is_control = np.load(directory / "is_control.npy").astype(bool)
        self.reference = load_assets(reference_root / self.panel)
        if self.reference.manifest["reference_sha256"] != entry["reference_sha256"]:
            raise RuntimeError(f"{dataset}: token/reference hash mismatch")
        if self.tokens.shape != (len(self.values), int(token_summary["slots"])):
            raise RuntimeError(f"{dataset}: token rows/slots do not align")
        if int(full["genes"]) != len(self.gene_ids):
            raise RuntimeError(f"{dataset}: canonical DLM target is not measured-full")
        if np.any(self.reference_local < 0) or np.any(
            self.reference_local >= len(self.gene_ids)
        ):
            raise RuntimeError(f"{dataset}: invalid reference gene positions")

        features = np.load(feature_root / f"{dataset}.npz", allow_pickle=True)
        if not np.array_equal(features["partition"], self.partition):
            raise RuntimeError(f"{dataset}: feature split is misaligned")
        self.compound = features["compound"].astype(np.int64)
        self.scalars = np.concatenate(
            [
                features["scalars"].astype(np.float32),
                self.is_control.astype(np.float32)[:, None],
            ],
            axis=1,
        )
        if not (
            len(self.compound)
            == len(self.scalars)
            == len(self.context)
            == len(self.tokens)
        ):
            raise RuntimeError(f"{dataset}: conditioning rows are misaligned")
        self.context_control_count = np.bincount(
            self.context[(self.partition == "train") & self.is_control],
            minlength=len(self.reference.context_mean),
        ).astype(np.int64)
        self.rows = np.flatnonzero(self.partition == split).astype(np.int64)
        if not len(self.rows):
            raise RuntimeError(f"{dataset}: no {split} rows")
        self.treated_rows = self.rows[~self.is_control[self.rows]]
        if not len(self.treated_rows):
            raise RuntimeError(f"{dataset}: no treated {split} rows for delta loss")
        training_controls = (self.partition == "train") & self.is_control
        control_compounds = np.unique(self.compound[training_controls])
        if len(control_compounds) != 1:
            raise RuntimeError(
                f"{dataset}: expected one observed training-control compound, "
                f"found {control_compounds.tolist()}"
            )
        self.control_compound = int(control_compounds[0])
        self.tokenizer_scale = float(tokenizer_scale)
        if not np.isfinite(self.tokenizer_scale) or self.tokenizer_scale <= 0:
            raise RuntimeError(f"{dataset}: invalid tokenizer scale")

        self.control_code_root = control_code_root
        self.control_group_code = None
        if control_code_root is not None:
            summary = json.loads(
                (control_code_root / "control_codes_summary.json").read_text()
            )
            entry = summary["datasets"][dataset]
            if entry["reference_sha256"] != self.reference.manifest["reference_sha256"]:
                raise RuntimeError(
                    f"{dataset}: control codes and EB reference assets are not bound"
                )
            stem = control_code_root / dataset
            self.control_group_code = np.load(f"{stem}_control_group_code.npy")
            self.control_context_code = np.load(f"{stem}_control_context_code.npy")
            self.control_row_code = np.load(f"{stem}_control_row_code.npy")
            self.control_row_index = np.load(f"{stem}_control_row_index.npy")
            if len(self.control_row_index) != len(self.values):
                raise RuntimeError(f"{dataset}: control row index is misaligned")

        benchmark = np.load(
            prepared_root / f"{dataset}_benchmark_vocab_index.npy"
        ).astype(np.int64)
        position = {int(gene): index for index, gene in enumerate(self.gene_ids)}
        missing = [int(gene) for gene in benchmark if int(gene) not in position]
        if missing:
            raise RuntimeError(
                f"{dataset}: {len(missing)} benchmark genes are absent from measured-full"
            )
        self.hvg_local = np.asarray(
            [position[int(gene)] for gene in benchmark], dtype=np.int64
        )

        # Sampling/export callers only need aligned tokens and conditioning.
        # Training passes a handoff root explicitly to enable the canonical
        # condition-group delta contract below.
        if handoff_root is None:
            self.delta_groups = []
            return

        # The decoded auxiliary must use the exact same reference and grouping
        # contract as formal scoring.  In particular, neither the adaptive EB
        # reference nor a context-pooled control is a valid scoring baseline.
        (
            metadata_values,
            obs,
            split_label,
            condition,
            observed_context,
            train_controls,
            metadata_control,
        ) = dataset_metadata(prepared_root, handoff_root, dataset)
        if metadata_values.shape != self.values.shape:
            raise RuntimeError(f"{dataset}: evaluation metadata values do not align")
        if not np.array_equal(split_label.astype(str), self.partition.astype(str)):
            raise RuntimeError(f"{dataset}: handoff split differs from prepared partition")
        if not np.array_equal(metadata_control, self.is_control):
            raise RuntimeError(f"{dataset}: handoff control labels differ from prepared rows")
        if np.any(condition[self.treated_rows] == ""):
            raise RuntimeError(f"{dataset}: a treated {split} row lacks benchmark condition")
        self.observed_context = observed_context
        self.condition = condition
        self.plate = obs["plate"].to_numpy()
        self.time = obs["pert_time_h"].to_numpy()
        self.control_matcher = ControlMatcher(
            self.values,
            train_controls,
            self.observed_context,
            self.plate,
            self.time,
        )
        exact_control = np.fromiter(
            (
                self.control_matcher.match(
                    self.observed_context[row], self.plate[row], self.time[row]
                ).level
                != "invalid"
                for row in self.treated_rows
            ),
            dtype=bool,
            count=len(self.treated_rows),
        )
        positions = group_positions(
            self.observed_context[self.treated_rows],
            self.condition[self.treated_rows],
            self.time[self.treated_rows],
        )
        self.delta_groups = [
            self.treated_rows[take] for take in positions if exact_control[take].all()
        ]
        self.delta_invalid_rows = int((~exact_control).sum())
        self.delta_excluded_groups = int(len(positions) - len(self.delta_groups))
        self.delta_eligible_rows = int(sum(len(group) for group in self.delta_groups))
        if not self.delta_groups:
            raise RuntimeError(
                f"{dataset}: no complete condition group has exact TRAIN controls "
                f"for {split} delta loss"
            )
        # Cross-drug objectives must compare drugs under exactly the same
        # biological setting.  The scalar vector contains dose/time while the
        # explicit context key prevents a model from winning the contrastive
        # task through cell identity.  Store indices, rather than row arrays,
        # so the ordinary condition-group construction below stays unchanged.
        layer_groups: dict[tuple, list[int]] = {}
        for index, group in enumerate(self.delta_groups):
            representative = int(group[0])
            layer = (
                int(self.context[representative]),
                float(self.time[representative]),
                tuple(np.asarray(self.scalars[representative], dtype=np.float32)),
            )
            layer_groups.setdefault(layer, []).append(index)
        self.delta_layer_groups = [
            np.asarray(indices, dtype=np.int64)
            for indices in layer_groups.values()
        ]

    @property
    def reference_gene_ids(self) -> np.ndarray:
        return self.gene_ids[self.reference_local]

    def control_code(self, rows: np.ndarray) -> np.ndarray:
        """Frozen absolute-control code for each row.

        A train control row takes its own exact leave-one-out code, because its
        TARGET tokens were built from the same LOO reference; conditioning it on
        the pooled group code would leak that row's own value into its own
        conditioning.  Otherwise the row's plate group is used, falling back to
        the context when the plate has no train controls.
        """

        if self.control_group_code is None:
            raise RuntimeError(f"{self.dataset}: no control codes were loaded")
        rows = np.asarray(rows, dtype=np.int64)
        group = np.asarray(self.reference.row_group, dtype=np.int64)[rows]
        context = np.asarray(self.context, dtype=np.int64)[rows]
        own = self.control_row_index[rows]
        code = np.where(
            (group >= 0)[:, None, None],
            self.control_group_code[np.clip(group, 0, None)],
            self.control_context_code[context],
        )
        control = own >= 0
        if control.any():
            code[control] = self.control_row_code[own[control]]
        return np.ascontiguousarray(code, dtype=np.float32)

    def draw(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        delta_batch_size: int = 0,
        delta_sampling: str = "uniform",
    ) -> dict[str, np.ndarray]:
        rows = rng.choice(self.rows, size=batch_size, replace=True).astype(np.int64)
        reference_features = self.reference.rows_training_features(
            self.values,
            rows,
            self.context,
            self.is_control,
            columns=self.reference_local,
            context_control_count=self.context_control_count,
            mode="eb",
        )
        output = {
            "rows": rows,
            "tokens": np.asarray(self.tokens[rows], dtype=np.int64),
            "compound": self.compound[rows],
            "control_compound": np.full(
                batch_size, self.control_compound, dtype=np.int64
            ),
            "scalars": self.scalars[rows],
            "reference_gene_ids": self.reference_gene_ids,
            "reference_features": reference_features,
        }
        if self.control_group_code is not None:
            output["control_code"] = self.control_code(rows)
        if delta_batch_size:
            if delta_sampling == "uniform":
                selected = rng.integers(
                    0, len(self.delta_groups), size=delta_batch_size
                )
            elif delta_sampling == "same_context_dose_time":
                eligible = [
                    indices
                    for indices in self.delta_layer_groups
                    if len(indices) >= delta_batch_size
                ]
                if not eligible:
                    raise RuntimeError(
                        f"{self.dataset}: no context/dose/time layer contains "
                        f"{delta_batch_size} distinct drug groups"
                    )
                layer = eligible[int(rng.integers(0, len(eligible)))]
                selected = rng.choice(
                    layer, size=delta_batch_size, replace=False
                ).astype(np.int64, copy=False)
            else:
                raise ValueError(f"unknown delta sampling {delta_sampling!r}")
            groups = [self.delta_groups[int(index)] for index in selected]
            delta_rows = np.concatenate(groups).astype(np.int64, copy=False)
            delta_group_index = np.repeat(
                np.arange(delta_batch_size, dtype=np.int64),
                [
                    len(
                        np.unique(
                            np.column_stack(
                                [
                                    self.compound[group].astype(np.float64),
                                    self.scalars[group].astype(np.float64),
                                    self.context[group].astype(np.float64),
                                    self.reference.row_group[group].astype(np.float64),
                                ]
                            ),
                            axis=0,
                        )
                    )
                    for group in groups
                ],
            )
            controls = []
            targets = []
            representatives = []
            replicate_weights = []
            for group in groups:
                group_controls = np.stack(
                    [
                        self.control_matcher.mean(
                            self.control_matcher.match(
                                self.observed_context[row],
                                self.plate[row],
                                self.time[row],
                            )
                        )
                        for row in group
                    ],
                    axis=0,
                ).astype(np.float32)
                controls.append(group_controls)
                targets.append(
                    (
                        np.asarray(self.values[group], dtype=np.float32)
                        - group_controls
                    ).mean(axis=0)
                )
                conditioning = np.column_stack(
                    [
                        self.compound[group].astype(np.float64),
                        self.scalars[group].astype(np.float64),
                        self.context[group].astype(np.float64),
                        self.reference.row_group[group].astype(np.float64),
                    ]
                )
                _, first, count = np.unique(
                    conditioning, axis=0, return_index=True, return_counts=True
                )
                representatives.append(group[first])
                replicate_weights.append(count.astype(np.float32))
                controls[-1] = group_controls[first]
            delta_rows = np.concatenate(representatives).astype(
                np.int64, copy=False
            )
            plate_control = np.concatenate(controls, axis=0).astype(
                np.float32, copy=False
            )
            replicate_weight = np.concatenate(replicate_weights).astype(
                np.float32, copy=False
            )
            represented = np.bincount(
                delta_group_index,
                weights=replicate_weight.astype(np.float64),
                minlength=delta_batch_size,
            )
            expected = np.asarray([len(group) for group in groups], dtype=np.float64)
            if not np.array_equal(represented, expected):
                raise RuntimeError("conditioning compression changed replicate weights")
            target_delta = np.stack(targets, axis=0).astype(
                np.float32, copy=False
            )
            model_reference = self.reference.rows_reference(
                delta_rows,
                self.context,
                mode="eb",
            )
            output.update(
                {
                    "delta_rows": delta_rows,
                    "delta_compound": self.compound[delta_rows],
                    "delta_scalars": self.scalars[delta_rows],
                    "delta_reference_features": self.reference.rows_training_features(
                        self.values,
                        delta_rows,
                        self.context,
                        self.is_control,
                        columns=self.reference_local,
                        context_control_count=self.context_control_count,
                        mode="eb",
                    ),
                    "delta_control_compound": np.full(
                        len(delta_rows), self.control_compound, dtype=np.int64
                    ),
                    "delta_gene_ids": self.gene_ids,
                    "delta_hvg_local": self.hvg_local,
                    "delta_model_reference": model_reference,
                    "delta_plate_control": plate_control,
                    "delta_group_index": delta_group_index,
                    "delta_replicate_weight": replicate_weight,
                    "delta_target": target_delta,
                }
            )
            if self.control_group_code is not None:
                output["delta_control_code"] = self.control_code(delta_rows)
        return output


def to_device(
    batch: dict[str, np.ndarray], morgan_table: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, ...]:
    compound = torch.from_numpy(batch["compound"]).to(device)
    return (
        torch.from_numpy(batch["tokens"]).to(device),
        morgan_table[compound],
        torch.from_numpy(batch["scalars"]).to(device),
        torch.from_numpy(batch["reference_gene_ids"]).to(device),
        torch.from_numpy(batch["reference_features"]).to(device),
    )


def control_code_to_device(
    batch: dict[str, np.ndarray], device: torch.device, key: str = "control_code"
) -> dict[str, torch.Tensor]:
    """Optional control-code kwarg; empty when the arm runs without one."""

    if key not in batch:
        return {}
    return {"control_code": torch.from_numpy(batch[key]).to(device)}


class FrozenUniMolTables:
    """Read-only Uni-Mol lookup tables kept outside the trainable checkpoint."""

    def __init__(self, root: Path, feature_root: Path, device: torch.device) -> None:
        manifest_path = root / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("complete") is not True:
            raise RuntimeError("Uni-Mol feature manifest is not complete")
        morgan_hash = file_sha256(feature_root / "morgan_table.npy")
        if manifest.get("morgan", {}).get("sha256") != morgan_hash:
            raise RuntimeError("Uni-Mol table is not aligned to the Morgan vocabulary")
        cls = np.load(root / "unimol_cls_table.npy", mmap_mode="r")
        atoms = np.load(root / "unimol_atom_table.npy", mmap_mode="r")
        mask = np.load(root / "unimol_atom_mask.npy", mmap_mode="r")
        rows = int(manifest["compound_rows"])
        dim = int(manifest["feature_dim"])
        atom_slots = int(manifest["atom_slots"])
        if cls.shape != (rows, dim):
            raise RuntimeError("Uni-Mol CLS table shape does not match manifest")
        if atoms.shape != (rows, atom_slots, dim) or mask.shape != (
            rows,
            atom_slots,
        ):
            raise RuntimeError("Uni-Mol atom tables do not match manifest")
        # Keep the frozen 0.5 GB table as a shared page-cached mmap.  In DDP,
        # placing every full table on CUDA creates one context/allocation per
        # worker and needlessly consumes several GB on GPU 0.  Only each batch
        # is copied to its rank's device by ``lookup`` below.
        self.cls = cls
        self.atoms = atoms
        self.mask = mask
        self.dim = dim
        self.rows = rows
        self.manifest_path = manifest_path
        self.manifest_sha256 = file_sha256(manifest_path)

    def lookup(
        self, indices: np.ndarray | torch.Tensor, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(indices, torch.Tensor):
            indices = indices.detach().cpu().numpy()
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size and (indices.min() < 0 or indices.max() >= self.rows):
            raise IndexError("compound id outside frozen Uni-Mol table")
        # Advanced NumPy indexing materializes compact writable batch arrays;
        # torch then performs one bounded host-to-device copy per table.
        cls = torch.from_numpy(self.cls[indices]).to(device)
        atoms = torch.from_numpy(self.atoms[indices]).to(device)
        mask = torch.from_numpy(self.mask[indices]).to(device)
        return cls, atoms, mask


def molecular_to_device(
    batch: dict[str, np.ndarray],
    morgan_table: torch.Tensor,
    unimol: FrozenUniMolTables | None,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    control = torch.from_numpy(batch["control_compound"]).to(device)
    # The vehicle fingerprint is the unconditional branch of
    # guidance_scope='perturbation', so it is supplied unconditionally.  Models
    # that do not use it ignore the key, leaving legacy runs bitwise unchanged.
    molecular = {"control_morgan": morgan_table[control]}
    if unimol is None:
        return molecular
    cls, atoms, mask = unimol.lookup(batch["compound"], device)
    molecular.update(
        {"unimol_cls": cls, "unimol_atoms": atoms, "unimol_atom_mask": mask}
    )
    return molecular


def delta_to_device(
    batch: dict[str, np.ndarray],
    morgan_table: torch.Tensor,
    device: torch.device,
    unimol: FrozenUniMolTables | None = None,
) -> dict[str, torch.Tensor]:
    compound = torch.from_numpy(batch["delta_compound"]).to(device)
    control = torch.from_numpy(batch["delta_control_compound"]).to(device)
    output = {
        "morgan": morgan_table[compound],
        "control_morgan": morgan_table[control],
        "scalars": torch.from_numpy(batch["delta_scalars"]).to(device),
        "reference_gene_ids": torch.from_numpy(batch["reference_gene_ids"]).to(
            device
        ),
        "reference_features": torch.from_numpy(
            batch["delta_reference_features"]
        ).to(device),
        "full_gene_ids": torch.from_numpy(batch["delta_gene_ids"]).to(device),
        "hvg_local": torch.from_numpy(batch["delta_hvg_local"]).to(device),
        "model_reference": torch.from_numpy(
            batch["delta_model_reference"]
        ).to(device),
        "plate_control": torch.from_numpy(batch["delta_plate_control"]).to(device),
        "group_index": torch.from_numpy(batch["delta_group_index"]).to(device),
        "replicate_weight": torch.from_numpy(batch["delta_replicate_weight"]).to(
            device
        ),
        "target_delta": torch.from_numpy(batch["delta_target"]).to(device),
    }
    output.update(control_code_to_device(batch, device, key="delta_control_code"))
    if unimol is not None:
        cls, atoms, mask = unimol.lookup(batch["delta_compound"], device)
        output.update(
            {
                "unimol_cls": cls,
                "unimol_atoms": atoms,
                "unimol_atom_mask": mask,
            }
        )
    return output


DELTA_ROW_FIELDS = frozenset(
    {
        "morgan",
        "control_morgan",
        "scalars",
        "reference_features",
        "model_reference",
        "plate_control",
        "replicate_weight",
        "unimol_cls",
        "unimol_atoms",
        "unimol_atom_mask",
        # Per-row and therefore MUST be sliced with the group's rows.  Omitting
        # it does not raise -- the full-batch tensor still broadcasts through
        # the model -- so every condition group would silently be conditioned
        # on the wrong control state.
        "control_code",
    }
)

DELTA_GROUP_FIELDS = frozenset(
    {
        "target_delta",
        "molecule_swap_donor_target",
        "molecule_swap_valid",
    }
)


def iter_delta_condition_sets(
    batch: dict[str, torch.Tensor], set_size: int
):
    """Yield complete contiguous sets of biological condition groups.

    A set size of one is the legacy activation-memory microbatch.  Larger sets
    retain the minimum number of decoder graphs needed to compare matched
    drugs, while preserving equal biological-group weighting.
    """
    group_index = batch["group_index"]
    target = batch["target_delta"]
    if group_index.ndim != 1 or target.ndim != 2 or len(target) < 1:
        raise ValueError("delta group split requires group indices and targets")
    groups = int(target.shape[0])
    if set_size < 1 or groups % set_size:
        raise ValueError("delta set size must be positive and divide target groups")
    if int(group_index.min()) < 0 or int(group_index.max()) >= groups:
        raise ValueError("delta group index outside target rows")
    for start in range(0, groups, set_size):
        stop = start + set_size
        take = (group_index >= start) & (group_index < stop)
        if not bool(take.any()):
            raise ValueError("every delta set must have prediction rows")
        value = {}
        for key, tensor in batch.items():
            if key == "group_index":
                value[key] = tensor[take] - start
            elif key in DELTA_GROUP_FIELDS:
                value[key] = tensor[start:stop]
            elif key in DELTA_ROW_FIELDS:
                if len(tensor) != len(group_index):
                    raise ValueError(f"delta row field {key!r} is misaligned")
                value[key] = tensor[take]
            else:
                value[key] = tensor
        if int(torch.unique(value["group_index"]).numel()) != set_size:
            raise ValueError("every delta target must have prediction rows")
        yield value


def iter_delta_condition_groups(
    batch: dict[str, torch.Tensor],
):
    """Backward-compatible one-condition delta microbatches."""

    yield from iter_delta_condition_sets(batch, 1)


def rowwise_pearson(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError("rowwise Pearson requires aligned two-dimensional arrays")
    prediction = prediction.float() - prediction.float().mean(dim=1, keepdim=True)
    target = target.float() - target.float().mean(dim=1, keepdim=True)
    numerator = (prediction * target).sum(dim=1)
    # Put epsilon inside each norm.  Clamping only after sqrt has a finite
    # forward value at an exactly-zero prediction but leaves sqrt'(0)=inf in
    # the backward graph (0 * inf becomes NaN for a newly zero-gated effect).
    prediction_norm = (prediction.square().sum(dim=1) + eps).sqrt()
    target_norm = (target.square().sum(dim=1) + eps).sqrt()
    return (numerator / (prediction_norm * target_norm)).clamp(-1.0, 1.0)


def pairwise_pearson(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Correlation of every predicted response with every target response."""

    if prediction.ndim != 2 or target.ndim != 2:
        raise ValueError("pairwise Pearson requires two-dimensional arrays")
    if prediction.shape[1] != target.shape[1]:
        raise ValueError("pairwise Pearson requires a shared gene dimension")
    prediction = prediction.float() - prediction.float().mean(dim=1, keepdim=True)
    target = target.float() - target.float().mean(dim=1, keepdim=True)
    prediction = prediction / (
        prediction.square().sum(dim=1, keepdim=True) + eps
    ).sqrt()
    target = target / (target.square().sum(dim=1, keepdim=True) + eps).sqrt()
    return (prediction @ target.T).clamp(-1.0, 1.0)


def drop_morgan_bits(
    morgan: torch.Tensor,
    probability: float,
    *,
    group_index: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Training-only fingerprint masking, optionally shared inside each group."""

    if not 0.0 <= probability < 1.0:
        raise ValueError("Morgan bit dropout must be in [0,1)")
    if probability == 0:
        return morgan
    if morgan.ndim != 2:
        raise ValueError("Morgan bit dropout requires a row-by-bit matrix")
    if group_index is None:
        keep = torch.rand(
            morgan.shape, device=morgan.device, generator=generator
        ) >= probability
    else:
        group_index = group_index.to(device=morgan.device, dtype=torch.long)
        if group_index.ndim != 1 or len(group_index) != len(morgan):
            raise ValueError("Morgan dropout group index is misaligned")
        groups = int(group_index.max()) + 1
        for group in range(groups):
            values = morgan[group_index == group]
            if not len(values) or not torch.equal(
                values, values[0].unsqueeze(0).expand_as(values)
            ):
                raise ValueError("Morgan fingerprints vary inside a dropout group")
        group_keep = torch.rand(
            (groups, morgan.shape[1]), device=morgan.device, generator=generator
        ) >= probability
        keep = group_keep.index_select(0, group_index)
    return morgan * keep.to(morgan.dtype)


def groupwise_mean(
    values: torch.Tensor,
    group_index: torch.Tensor,
    groups: int,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiably average replicate rows into equally weighted groups."""

    if values.ndim != 2 or group_index.ndim != 1 or len(values) != len(group_index):
        raise ValueError("group mean requires aligned row matrix and group index")
    if groups < 1:
        raise ValueError("group mean requires at least one group")
    group_index = group_index.to(device=values.device, dtype=torch.long)
    if int(group_index.min()) < 0 or int(group_index.max()) >= groups:
        raise ValueError("group index outside declared group count")
    if weight is None:
        weight = torch.ones(len(values), device=values.device, dtype=values.dtype)
    else:
        if weight.ndim != 1 or len(weight) != len(values):
            raise ValueError("replicate weights must align with prediction rows")
        weight = weight.to(device=values.device, dtype=values.dtype)
        if not torch.isfinite(weight).all() or torch.any(weight <= 0):
            raise ValueError("replicate weights must be finite and positive")
    total = values.new_zeros((groups, values.shape[1]))
    total.index_add_(0, group_index, values * weight.unsqueeze(1))
    count = values.new_zeros(groups)
    count.index_add_(0, group_index, weight)
    if torch.any(count <= 0):
        raise ValueError("every declared group must contain a replicate")
    return total / count.unsqueeze(1)


MOLECULAR_ROW_FIELDS = (
    "morgan",
    "unimol_cls",
    "unimol_atoms",
    "unimol_atom_mask",
)


def canonicalize_group_molecular_inputs(
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Use one deterministic molecular representation per biological group.

    Tahoe's benchmark condition is connectivity based.  A small number of
    conditions therefore contain multiple compound-table rows with identical
    Morgan fingerprints but different 3D Uni-Mol conformers.  Primary scoring
    treats those rows as one biological condition, so the group delta path uses
    its first (deterministically ordered) representation for every replicate.
    This touches molecular tensors only and prevents conformer choice from
    becoming a replicate/plate side channel.
    """

    group_index = batch["group_index"].long()
    groups = int(batch["target_delta"].shape[0])
    if int(group_index.min()) < 0 or int(group_index.max()) >= groups:
        raise ValueError("molecular canonicalization group index outside targets")
    canonical = dict(batch)
    for key in MOLECULAR_ROW_FIELDS:
        if key not in batch:
            continue
        tensor = batch[key]
        if len(tensor) != len(group_index):
            raise ValueError(f"molecular row field {key!r} is misaligned")
        representatives = []
        for group in range(groups):
            values = tensor[group_index == group]
            if not len(values):
                raise ValueError("every molecular group needs prediction rows")
            if key == "morgan" and not torch.equal(
                values, values[0].unsqueeze(0).expand_as(values)
            ):
                raise ValueError(
                    "Morgan fingerprints vary inside one biological group"
                )
            representatives.append(values[0])
        canonical[key] = torch.stack(representatives).index_select(0, group_index)
    return canonical


def swap_group_molecular_inputs(
    batch: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Exchange only molecule features between biological groups.

    Reference features, exact plate controls, control codes, context, dose,
    time, and replicate layout remain byte-for-byte unchanged.  Donors are
    selected to have a different Morgan fingerprint, so a reported swap gap
    cannot be created by a plate/reference side channel.
    """

    group_index = batch["group_index"].long()
    groups = int(batch["target_delta"].shape[0])
    if groups < 2:
        raise ValueError("molecule swap requires at least two biological groups")
    if int(group_index.min()) < 0 or int(group_index.max()) >= groups:
        raise ValueError("molecule swap group index outside target rows")

    representatives: dict[str, torch.Tensor] = {}
    for key in MOLECULAR_ROW_FIELDS:
        if key not in batch:
            continue
        tensor = batch[key]
        if len(tensor) != len(group_index):
            raise ValueError(f"molecular row field {key!r} is misaligned")
        rows = []
        for group in range(groups):
            values = tensor[group_index == group]
            if not len(values):
                raise ValueError("every molecule-swap group needs prediction rows")
            representative = values[0]
            if not torch.equal(values, representative.unsqueeze(0).expand_as(values)):
                raise ValueError(
                    f"molecule field {key!r} varies inside one biological group"
                )
            rows.append(representative)
        representatives[key] = torch.stack(rows)
    if "morgan" not in representatives:
        raise ValueError("molecule swap requires Morgan fingerprints")

    donor_list = []
    valid_list = []
    fingerprints = representatives["morgan"]
    for group in range(groups):
        donor = next(
            (
                (group + offset) % groups
                for offset in range(1, groups)
                if not torch.equal(
                    fingerprints[group], fingerprints[(group + offset) % groups]
                )
            ),
            None,
        )
        valid_list.append(donor is not None)
        if donor is None:
            # An identity donor is only a shape-preserving placeholder.  The
            # returned validity mask excludes it from every swap objective and
            # metric, so an impossible negative is never reported as a swap.
            donor = group
        donor_list.append(donor)
    donor_index = torch.tensor(
        donor_list, dtype=torch.long, device=group_index.device
    )
    valid = torch.tensor(valid_list, dtype=torch.bool, device=group_index.device)

    swapped = dict(batch)
    row_donor = donor_index.index_select(0, group_index)
    for key, values in representatives.items():
        swapped[key] = values.index_select(0, row_donor)
    swapped["molecule_swap_donor_target"] = batch["target_delta"].index_select(
        0, donor_index
    )
    swapped["molecule_swap_valid"] = valid
    return swapped, donor_index, valid


def decoded_group_prediction(
    model: nn.Module,
    tokenizer: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    scale: float,
    mode: str,
    temperature: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Decode and combine predicted deltas under the locked group contract."""

    core = model.module if hasattr(model, "module") else model
    if not isinstance(core, AdaptiveControlMaskedDLM):
        raise TypeError(
            f"expected AdaptiveControlMaskedDLM, got {type(core).__name__}"
        )
    size = int(batch["morgan"].shape[0])
    noisy = torch.full(
        (size, core.slots),
        core.mask_id,
        dtype=torch.long,
        device=batch["morgan"].device,
    )
    effect_inputs = {}
    if core.dlm.separate_effect_path or hasattr(core.dlm, "unimol_fusion"):
        effect_inputs = {
            "control_morgan": batch["control_morgan"],
            "unimol_cls": batch["unimol_cls"],
            "unimol_atoms": batch["unimol_atoms"],
            "unimol_atom_mask": batch["unimol_atom_mask"],
        }
    control_inputs = (
        {"control_code": batch["control_code"]} if "control_code" in batch else {}
    )
    prediction = model(
        noisy,
        torch.ones(size, device=noisy.device),
        batch["morgan"],
        batch["scalars"],
        batch["reference_gene_ids"],
        batch["reference_features"],
        drop_condition=torch.zeros(size, dtype=torch.bool, device=noisy.device),
        **effect_inputs,
        **control_inputs,
        soft_conditioning=mode == "soft_expected",
        straight_through=mode == "paired_st_gumbel",
        paired_noise_size=None,
        straight_through_temperature=temperature,
        generator=generator,
    )
    if prediction.expected_codes is None:
        raise RuntimeError("soft full-mask DLM did not return expected FSQ codes")
    decoded = tokenizer.decode(
        prediction.expected_codes.float(), batch["full_gene_ids"]
    ).float()
    reference = batch["model_reference"].float()
    plate_control = batch["plate_control"].float()
    gain = core.reference_gain_weights(
        core.reference_tokens(
            batch["reference_gene_ids"], batch["reference_features"]
        ),
        batch["full_gene_ids"],
    )
    if gain is not None:
        reference = plate_control + gain * (reference - plate_control)
    perturbation = (decoded / float(scale) + reference).clamp_min(0.0)
    replicate_delta = perturbation - plate_control
    return groupwise_mean(
        replicate_delta,
        batch["group_index"],
        int(batch["target_delta"].shape[0]),
        batch["replicate_weight"],
    )


def decoded_delta_objective(
    model: nn.Module,
    tokenizer: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    scale: float,
    mode: str = "soft_expected",
    temperature: float = 1.0,
    drug_contrast_weight: float = 0.0,
    drug_contrast_temperature: float = 0.1,
    drug_difference_weight: float = 0.0,
    molecule_swap_weight: float = 0.0,
    molecule_swap_margin: float = 0.05,
    molecule_swap_difference_weight: float = 0.0,
    compute_molecule_swap_metrics: bool = False,
    molecule_swap_batch: dict[str, torch.Tensor] | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Scheme-C condition delta Pearson in full and HVG space.

    Each predicted replicate is decoded as an absolute profile, subtracts the
    same exact TRAIN (context, plate, time) control used by formal evaluation,
    and is then averaged with every replicate in its biological condition
    group. ``paired_st_gumbel`` remains as a backward-compatible CLI spelling;
    it now applies hard straight-through Gumbel digits to perturbation rows
    without constructing a model-generated control arm.
    """

    core = model.module if hasattr(model, "module") else model
    if not isinstance(core, AdaptiveControlMaskedDLM):
        raise TypeError(
            f"expected AdaptiveControlMaskedDLM, got {type(core).__name__}"
        )
    if mode not in ("soft_expected", "paired_st_gumbel"):
        raise ValueError(f"unknown delta mode {mode!r}")
    if temperature <= 0:
        raise ValueError("delta temperature must be positive")
    if drug_contrast_weight or drug_difference_weight:
        raise ValueError(
            "legacy cross-group drug objectives are disabled because they can "
            "exploit plate/reference side channels; use molecule-swap objectives"
        )
    if drug_contrast_temperature <= 0:
        raise ValueError("drug contrast temperature must be positive")
    if molecule_swap_weight < 0 or molecule_swap_difference_weight < 0:
        raise ValueError("molecule-swap weights must be non-negative")
    if molecule_swap_margin < 0:
        raise ValueError("molecule-swap margin must be non-negative")
    use_swap = bool(
        molecule_swap_weight
        or molecule_swap_difference_weight
        or compute_molecule_swap_metrics
    )
    if use_swap and mode != "soft_expected":
        raise ValueError(
            "molecule-swap comparison requires deterministic soft_expected decoding"
        )
    if core.dlm.separate_effect_path or hasattr(core.dlm, "unimol_fusion"):
        batch = canonicalize_group_molecular_inputs(batch)
    target_delta = batch["target_delta"].float()
    predicted_delta = decoded_group_prediction(
        model,
        tokenizer,
        batch,
        scale=scale,
        mode=mode,
        temperature=temperature,
        generator=generator,
    )
    hvg_prediction = predicted_delta.index_select(1, batch["hvg_local"])
    hvg_target = target_delta.index_select(1, batch["hvg_local"])
    full = rowwise_pearson(predicted_delta, target_delta)
    hvg = rowwise_pearson(hvg_prediction, hvg_target)
    correlation = 0.5 * (full.mean() + hvg.mean())
    delta_loss = 1.0 - correlation
    contrast_loss = delta_loss.new_zeros(())
    difference_loss = delta_loss.new_zeros(())
    match_margin = delta_loss.new_zeros(())
    swap_loss = delta_loss.new_zeros(())
    swap_difference_loss = delta_loss.new_zeros(())
    swap_gap = delta_loss.new_zeros(())
    swapped_full_mean = delta_loss.new_zeros(())
    swapped_hvg_mean = delta_loss.new_zeros(())
    swap_valid_fraction = delta_loss.new_zeros(())
    groups = int(target_delta.shape[0])
    if use_swap:
        if groups < 2:
            raise ValueError("molecule-swap objectives require at least two groups")
        if molecule_swap_batch is None:
            swapped_batch, _, valid = swap_group_molecular_inputs(batch)
        else:
            swapped_batch = molecule_swap_batch
            valid = swapped_batch["molecule_swap_valid"].bool()
        if int(swapped_batch["target_delta"].shape[0]) != groups or len(valid) != groups:
            raise ValueError("molecule-swap batch is not aligned to recipient groups")
        swap_valid_fraction = valid.float().mean()
        if bool(valid.any()):
            swapped_delta = decoded_group_prediction(
                model,
                tokenizer,
                swapped_batch,
                scale=scale,
                mode=mode,
                temperature=temperature,
                generator=generator,
            )
            swapped_full = rowwise_pearson(swapped_delta, target_delta)
            swapped_hvg = rowwise_pearson(
                swapped_delta.index_select(1, batch["hvg_local"]), hvg_target
            )
            per_group_gap = 0.5 * ((full - swapped_full) + (hvg - swapped_hvg))
            swap_gap = per_group_gap[valid].mean()
            swap_loss = torch.relu(
                molecule_swap_margin - per_group_gap[valid]
            ).mean()
            target_difference = (
                target_delta - swapped_batch["molecule_swap_donor_target"]
            )
            predicted_difference = predicted_delta - swapped_delta
            full_difference = rowwise_pearson(
                predicted_difference, target_difference
            )
            hvg_difference = rowwise_pearson(
                predicted_difference.index_select(1, batch["hvg_local"]),
                target_difference.index_select(1, batch["hvg_local"]),
            )
            swap_difference_loss = 1.0 - 0.5 * (
                full_difference[valid].mean() + hvg_difference[valid].mean()
            )
            swapped_full_mean = swapped_full[valid].mean()
            swapped_hvg_mean = swapped_hvg[valid].mean()
    loss = delta_loss
    if molecule_swap_weight:
        loss = loss + molecule_swap_weight * swap_loss
    if molecule_swap_difference_weight:
        loss = loss + molecule_swap_difference_weight * swap_difference_loss
    return loss, {
        "delta_loss": float(delta_loss.detach()),
        "delta_objective": float(loss.detach()),
        "drug_contrast_loss": float(contrast_loss.detach()),
        "drug_difference_loss": float(difference_loss.detach()),
        "drug_match_margin": float(match_margin.detach()),
        "molecule_swap_loss": float(swap_loss.detach()),
        "molecule_swap_difference_loss": float(swap_difference_loss.detach()),
        "molecule_swap_gap": float(swap_gap.detach()),
        "molecule_swap_valid_fraction": float(swap_valid_fraction.detach()),
        "molecule_swapped_full_pearson": float(swapped_full_mean.detach()),
        "molecule_swapped_hvg_pearson": float(swapped_hvg_mean.detach()),
        "full_delta_pearson": float(full.mean().detach()),
        "hvg_delta_pearson": float(hvg.mean().detach()),
    }


def warm_start_effect_path(
    core: AdaptiveControlMaskedDLM,
    checkpoint: Path,
    upstream: dict,
    args: argparse.Namespace,
) -> dict:
    """Load all V2-compatible weights and initialize only the new V3 modules."""

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for key in ("tokenizer_checkpoint_sha256", "tokens_summary_sha256"):
        if state.get("upstream", {}).get(key) != upstream[key]:
            raise RuntimeError(f"warm-start checkpoint changed upstream {key}")
    saved = state.get("arguments", {})
    for key in (
        "dim",
        "heads",
        "blocks",
        "morgan_tokens",
        "compound_bottleneck",
        "reference_tokens",
        "reference_blocks",
        "digit_head",
    ):
        saved_value = saved.get(key, 0 if key == "compound_bottleneck" else None)
        if str(saved_value) != str(getattr(args, key)):
            raise RuntimeError(
                f"warm-start architecture mismatch for {key}: "
                f"{saved_value!r} != {getattr(args, key)!r}"
            )
    incompatible = core.load_state_dict(state["state_dict"], strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"unexpected warm-start keys: {incompatible.unexpected_keys[:20]}"
        )
    allowed = (
        "dlm.effect_compound.",
        "dlm.unimol_",
        "dlm.effect_film.",
    )
    illegal = [
        key
        for key in incompatible.missing_keys
        if not key.startswith(allowed) and ".effect_" not in key
    ]
    if illegal:
        raise RuntimeError(f"warm start missed non-V3 keys: {illegal[:20]}")
    core.dlm.initialize_effect_from_base()
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "source_step": int(state.get("step", -1)),
        "loaded_keys": len(state["state_dict"]),
        "new_keys": list(incompatible.missing_keys),
        "effect_gate_initialization": "zeros",
        "effect_morgan_initialization": "copied_from_v2_compound",
        "effect_attention_initialization": "copied_from_v2_cross_attention",
    }


def warm_start_same_model(
    core: AdaptiveControlMaskedDLM,
    checkpoint: Path,
    upstream: dict,
    args: argparse.Namespace,
) -> dict:
    """Strictly load a learned DLM while resetting optimization state."""

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for key in ("tokenizer_checkpoint_sha256", "tokens_summary_sha256"):
        if state.get("upstream", {}).get(key) != upstream[key]:
            raise RuntimeError(f"model initialization changed upstream {key}")
    saved = state.get("arguments", {})
    defaults = {
        "compound_bottleneck": 0,
        "separate_effect_path": False,
        "unimol_query_tokens": 4,
        "control_slots": 0,
        "reference_gain": False,
        "reference_gain_mode": "gene",
    }
    for key in (
        "dim",
        "heads",
        "blocks",
        "morgan_tokens",
        "compound_bottleneck",
        "reference_tokens",
        "reference_blocks",
        "digit_head",
        "separate_effect_path",
        "unimol_query_tokens",
        "control_slots",
        "reference_gain",
        "reference_gain_mode",
    ):
        saved_value = saved.get(key, defaults.get(key))
        if str(saved_value) != str(getattr(args, key)):
            raise RuntimeError(
                f"model initialization architecture mismatch for {key}: "
                f"{saved_value!r} != {getattr(args, key)!r}"
            )
    core.load_state_dict(state["state_dict"], strict=True)
    return {
        "mode": "strict_same_architecture_reset_optimizer_scheduler",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "source_step": int(state.get("step", -1)),
        "source_datasets": str(saved.get("datasets", "")),
        "loaded_keys": len(state["state_dict"]),
    }


def freeze_base_for_effect(core: AdaptiveControlMaskedDLM) -> dict:
    """Freeze a warm-started V2 base and leave only V3 effect modules trainable."""

    prefixes = (
        "dlm.effect_compound.",
        "dlm.unimol_",
        "dlm.effect_film.",
    )
    trainable = []
    frozen = []
    for name, parameter in core.named_parameters():
        is_effect = name.startswith(prefixes) or ".effect_" in name
        parameter.requires_grad_(is_effect)
        (trainable if is_effect else frozen).append(name)
    if not trainable:
        raise RuntimeError("freeze-base-for-effect found no effect parameters")
    return {
        "policy": "freeze_reference_and_base_dlm_train_only_v3_effect",
        "trainable_tensors": len(trainable),
        "frozen_tensors": len(frozen),
        "trainable_names": trainable,
    }


def freeze_for_conditioning_adapter(
    core: AdaptiveControlMaskedDLM, scope: str = "all"
) -> dict:
    """Leave the selected V2 conditioning encoders trainable."""

    prefixes_by_scope = {
        "all": ("dlm.compound.", "dlm.scalars."),
        "molecule": ("dlm.compound.",),
        "scalars": ("dlm.scalars.",),
    }
    try:
        prefixes = prefixes_by_scope[scope]
    except KeyError as error:
        raise ValueError(f"unknown conditioning adapter scope: {scope}") from error
    trainable = []
    frozen = []
    for name, parameter in core.named_parameters():
        selected = name.startswith(prefixes)
        parameter.requires_grad_(selected)
        (trainable if selected else frozen).append(name)
    if not trainable:
        raise RuntimeError("train-conditioning-only found no conditioning parameters")
    return {
        "policy": f"freeze_reference_generator_and_head_train_{scope}_conditioning",
        "scope": scope,
        "trainable_tensors": len(trainable),
        "frozen_tensors": len(frozen),
        "trainable_names": trainable,
    }


def dataset_sampling_weights(train_rows: np.ndarray, mode: str) -> np.ndarray:
    """Return normalized multi-dataset sampling weights."""

    rows = np.asarray(train_rows, dtype=np.float64)
    if rows.ndim != 1 or len(rows) == 0 or np.any(rows <= 0):
        raise ValueError("train rows must be a non-empty positive vector")
    if mode == "sqrt_train_rows":
        weights = np.sqrt(rows)
    elif mode == "equal":
        weights = np.ones_like(rows)
    else:
        raise ValueError(f"unknown dataset sampling mode: {mode}")
    return weights / weights.sum()


def main() -> None:
    args = parse()
    if args.decoder_adaptation != "none" and (
        args.resume is not None or args.init_model_from is None
        or int(os.environ.get("WORLD_SIZE", 1)) != 1
        or args.decoder_lr <= 0 or args.decoder_preservation_weight <= 0
    ):
        raise ValueError("decoder pilots require single-device warm start, positive LR/preservation, and no resume")
    if args.molecular_kernel_power and (
        args.resume is not None or args.init_model_from is None
        or args.separate_effect_path or not args.train_conditioning_only
        or args.conditioning_adapter_scope != "molecule"
    ):
        raise ValueError("kernel pilots require same-model initialization and molecule-only training; no resume/effect path")
    if args.steps < 1 or args.accumulate < 1 or args.steps % args.accumulate:
        raise ValueError("steps must be positive and divisible by accumulate")
    if not 0.0 <= args.guidance_dropout <= 1.0:
        raise ValueError("guidance-dropout must be in [0,1]")
    if args.delta_weight < 0 or args.delta_batch_size < 1:
        raise ValueError("delta weight must be non-negative and delta batch positive")
    if args.compound_bottleneck < 0:
        raise ValueError("compound-bottleneck must be non-negative")
    if not 0.0 <= args.morgan_bit_dropout < 1.0:
        raise ValueError("morgan-bit-dropout must be in [0,1)")
    if args.delta_temperature <= 0:
        raise ValueError("delta temperature must be positive")
    if args.delta_set_size < 1 or args.delta_batch_size % args.delta_set_size:
        raise ValueError("delta set size must divide delta batch size")
    if args.drug_contrast_weight or args.drug_difference_weight:
        raise ValueError(
            "legacy cross-group drug objectives are disabled because plate/reference "
            "side channels can satisfy them; use molecule-swap objectives"
        )
    if args.drug_contrast_temperature <= 0:
        raise ValueError("drug contrast temperature must be positive")
    if args.molecule_swap_weight < 0 or args.molecule_swap_difference_weight < 0:
        raise ValueError("molecule-swap weights must be non-negative")
    if args.molecule_swap_margin < 0:
        raise ValueError("molecule-swap margin must be non-negative")
    if (args.molecule_swap_weight or args.molecule_swap_difference_weight) and (
        args.delta_set_size < 2
        or args.delta_sampling != "same_context_dose_time"
    ):
        raise ValueError(
            "molecule-swap objectives require matched sampling and delta set size >= 2"
        )
    if (args.molecule_swap_weight or args.molecule_swap_difference_weight) and (
        args.delta_mode != "soft_expected"
    ):
        raise ValueError("molecule-swap objectives require soft_expected delta mode")
    if args.validate_delta_batches < 1:
        raise ValueError("validate-delta-batches must be positive")
    if args.checkpoint_every and args.checkpoint_every % args.accumulate:
        raise ValueError("checkpoint interval must end on an optimizer boundary")
    if args.resume is not None and (
        args.init_from is not None or args.init_model_from is not None
    ):
        raise ValueError("resume and model initialization are mutually exclusive")
    if args.init_from is not None and args.init_model_from is not None:
        raise ValueError("init-from and init-model-from are mutually exclusive")
    if args.separate_effect_path and args.unimol_query_tokens < 1:
        raise ValueError("unimol-query-tokens must be positive")
    if args.init_from is not None and not args.separate_effect_path:
        raise ValueError("init-from is reserved for the separate V3 effect path")
    if args.freeze_base_for_effect and not args.separate_effect_path:
        raise ValueError("freeze-base-for-effect requires separate-effect-path")
    if args.freeze_base_for_effect and args.init_from is None and args.resume is None:
        raise ValueError("freeze-base-for-effect requires init-from or resume")
    if args.train_conditioning_only and args.separate_effect_path:
        raise ValueError("train-conditioning-only is for the V2 conditioning path")
    if not args.train_conditioning_only and args.conditioning_adapter_scope != "all":
        raise ValueError(
            "conditioning-adapter-scope requires train-conditioning-only"
        )
    if (
        args.train_conditioning_only
        and args.init_model_from is None
        and args.resume is None
    ):
        raise ValueError("train-conditioning-only requires init-model-from or resume")

    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if world > 1:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group(args.ddp_backend)
        device = torch.device("cuda", local)
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    lead = rank == 0
    torch.random.default_generator.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed + rank)

    token_summary_path = args.token_root / "tokens_summary.json"
    token_summary = json.loads(token_summary_path.read_text())
    if token_summary.get("canonical_view") != "full":
        raise RuntimeError("DLM requires canonical measured-full tokens")
    tokenizer_checkpoint = args.tokenizer_root / "checkpoint.pt"
    if file_sha256(tokenizer_checkpoint) != token_summary["tokenizer_checkpoint_sha256"]:
        raise RuntimeError("token dump is not bound to the requested tokenizer")
    tokenizer, _, tokenizer_run = load_tokenizer(args.tokenizer_root, torch.device("cpu"))
    if tokenizer_run.get("reference", {}).get("mode") != "eb":
        raise RuntimeError("DLM requires an adaptive-EB tokenizer")
    if hasattr(tokenizer, "panel_embed"):
        raise RuntimeError("DLM refuses a tokenizer containing a panel embedding")
    if not isinstance(tokenizer.genes.identity, nn.Embedding):
        raise RuntimeError("tokenizer gene identity is not a reusable embedding")
    identity_weight = tokenizer.genes.identity.weight.detach().cpu()
    levels = list(tokenizer.quantizer.levels)
    if int(tokenizer.n_slots) != 128 or levels != [8, 8, 8, 6, 5]:
        raise RuntimeError("tokenizer does not match the fixed 128-token FSQ contract")
    scales = tokenizer_run.get("panel_scaling", {}).get("factors", {})
    for parameter in tokenizer.parameters():
        parameter.requires_grad_(False)
    tokenizer = tokenizer.to(device).eval()
    decoder_teacher = None
    if args.decoder_adaptation != "none":
        decoder_teacher = copy.deepcopy(tokenizer).eval()
        decoder_names = enable_decoder_adaptation(tokenizer, args.decoder_adaptation)
        print("decoder_adaptation", json.dumps({"scope": args.decoder_adaptation,
              "trainable_names": decoder_names, "preservation": "original decoder on genuine TRAIN codes"}), flush=True)

    names = [name.strip() for name in args.datasets.split(",") if name.strip()]
    panels = [
        FullTokenPanel(
            name,
            "train",
            token_root=args.token_root,
            token_summary=token_summary,
            prepared_root=args.prepared_root,
            handoff_root=args.handoff_root,
            reference_root=args.reference_root,
            feature_root=args.feature_root,
            tokenizer_scale=float(scales[PANEL_OF[name]]),
            control_code_root=args.control_code_root,
        )
        for name in names
    ]
    validation = [
        FullTokenPanel(
            name,
            "val",
            token_root=args.token_root,
            token_summary=token_summary,
            prepared_root=args.prepared_root,
            handoff_root=args.handoff_root,
            reference_root=args.reference_root,
            feature_root=args.feature_root,
            tokenizer_scale=float(scales[PANEL_OF[name]]),
            control_code_root=args.control_code_root,
        )
        for name in names
    ]
    train_rows = np.asarray([len(panel.rows) for panel in panels], dtype=np.float64)
    sampling_weights = dataset_sampling_weights(train_rows, args.dataset_sampling)
    schedule_rng = np.random.default_rng(args.seed + 40_000)
    schedule_panels = schedule_rng.choice(
        len(panels), size=args.steps, replace=True, p=sampling_weights
    )
    rng = np.random.default_rng(args.seed + 50_000 + rank)

    morgan_table = torch.from_numpy(
        np.load(args.feature_root / "morgan_table.npy").astype(np.float32)
    ).to(device)
    unimol = (
        FrozenUniMolTables(args.unimol_feature_root, args.feature_root, device)
        if args.separate_effect_path or getattr(args, "unimol_fusion", False)
        else None
    )
    core = AdaptiveControlMaskedDLM(
        identity_weight=identity_weight,
        levels=levels,
        slots=128,
        morgan_bits=int(morgan_table.shape[1]),
        scalar_features=int(panels[0].scalars.shape[1]),
        dim=args.dim,
        heads=args.heads,
        blocks=args.blocks,
        morgan_tokens=args.morgan_tokens,
        compound_bottleneck=args.compound_bottleneck,
        reference_tokens=args.reference_tokens,
        reference_blocks=args.reference_blocks,
        digit_head=args.digit_head,
        separate_effect_path=args.separate_effect_path,
        unimol_dim=512 if unimol is None else unimol.dim,
        unimol_query_tokens=args.unimol_query_tokens,
        control_slots=args.control_slots,
        control_dz=(
            int(panels[0].control_group_code.shape[2])
            if panels[0].control_group_code is not None else 8
        ),
        guidance_scope=args.guidance_scope,
        reference_gain=args.reference_gain,
        reference_gain_mode=args.reference_gain_mode,
    ).to(device)
    upstream = {
        "tokenizer_checkpoint_sha256": file_sha256(tokenizer_checkpoint),
        "tokens_summary_sha256": file_sha256(token_summary_path),
        "delta_contract": GROUP_DELTA_CONTRACT,
        "handoff_split_sha256": {
            name: file_sha256(args.handoff_root / "splits" / f"{name}.csv.gz")
            for name in names
        },
    }
    if unimol is not None:
        upstream["unimol_manifest_sha256"] = unimol.manifest_sha256
    warm_start = None
    if args.init_from is not None:
        warm_start = warm_start_effect_path(core, args.init_from, upstream, args)
    model_initialization = None
    if args.init_model_from is not None:
        model_initialization = warm_start_same_model(
            core, args.init_model_from, upstream, args
        )
        initial_state = torch.load(args.init_model_from, map_location="cpu", weights_only=False)
        if "decoder_state_dict" in initial_state:
            if args.decoder_adaptation == "none":
                raise ValueError("cannot silently discard a source checkpoint's adapted decoder")
            load_decoder_adaptation(tokenizer, initial_state["decoder_state_dict"],
                                    initial_state["arguments"]["decoder_adaptation"])
        del initial_state
    kernel_initialization = None
    if args.molecular_kernel_power:
        anchor_ids = training_compound_ids(panels)
        anchors = morgan_table[torch.tensor(anchor_ids, device=device)]
        core.dlm.compound = TanimotoResidualConditioner(
            core.dlm.compound, anchors, args.dim * args.morgan_tokens,
            args.molecular_kernel_power,
        )
        kernel_initialization = {
            "mode": "zero_initialized_condition_token_correction",
            "anchor_source": "unique_compounds_from_train_rows_only",
            "anchor_compound_ids": anchor_ids,
            "anchor_count": len(anchor_ids),
            "power": args.molecular_kernel_power,
            "expression_or_outcome_table": False,
        }
        upstream["molecular_kernel"] = kernel_initialization
    effect_freeze = (
        freeze_base_for_effect(core) if args.freeze_base_for_effect else None
    )
    conditioning_freeze = (
        freeze_for_conditioning_adapter(core, args.conditioning_adapter_scope)
        if args.train_conditioning_only
        else None
    )
    if args.molecular_kernel_power:
        core.dlm.compound.base.requires_grad_(False)
        conditioning_freeze["kernel_base_frozen"] = True
        conditioning_freeze["trainable_names"] = [
            name for name, parameter in core.named_parameters() if parameter.requires_grad
        ]
        conditioning_freeze["trainable_tensors"] = len(conditioning_freeze["trainable_names"])
        conditioning_freeze["frozen_tensors"] = sum(
            not parameter.requires_grad for parameter in core.parameters()
        )
    model: nn.Module = core
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            core, device_ids=[device.index]
        )
    optimizer_groups = [{"params": [parameter for parameter in model.parameters() if parameter.requires_grad]}]
    if decoder_teacher is not None:
        optimizer_groups.append({"params": [parameter for parameter in tokenizer.parameters() if parameter.requires_grad],
                                 "lr": args.decoder_lr})
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    updates = args.steps // args.accumulate
    warmup = max(1, int(updates * args.warmup_fraction))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / warmup, 1.0)
        * 0.5
        * (
            1
            + math.cos(
                math.pi
                * max(step - warmup, 0)
                / max(updates - warmup, 1)
            )
        ),
    )

    occupied = args.output_root.exists() and any(args.output_root.iterdir())
    if occupied and args.resume is None:
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output_root}")
    if lead:
        args.output_root.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    start_step = 0
    trace: list[dict] = []
    validation_trace: list[dict] = []
    running_loss = 0.0
    running_mask = 0.0
    running_batches = 0
    resume_from = None
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state.get("upstream") != upstream:
            raise RuntimeError("resume upstream tokenizer/token dump changed")
        saved_arguments = dict(state["arguments"])
        saved_arguments.setdefault("compound_bottleneck", 0)
        saved_arguments.setdefault("morgan_bit_dropout", 0.0)
        saved_arguments.setdefault("freeze_base_for_effect", False)
        saved_arguments.setdefault("train_conditioning_only", False)
        saved_arguments.setdefault("conditioning_adapter_scope", "all")
        saved_arguments.setdefault("dataset_sampling", "sqrt_train_rows")
        assert_resume_arguments(
            saved_arguments,
            vars(args),
            (
                "tokenizer_root", "token_root", "datasets", "dataset_sampling",
                "prepared_root",
                "handoff_root",
                "reference_root", "feature_root", "steps", "batch_size",
                "separate_effect_path", "unimol_feature_root",
                "freeze_base_for_effect",
                "train_conditioning_only",
                "conditioning_adapter_scope",
                "unimol_query_tokens",
                "accumulate", "dim", "heads", "blocks", "morgan_tokens",
                "compound_bottleneck", "morgan_bit_dropout",
                "reference_tokens", "reference_blocks", "digit_head",
                "guidance_dropout", "guidance_scope", "reference_gain",
                "reference_gain_mode",
                "mask_schedule", "delta_weight",
                "delta_batch_size", "delta_sampling", "delta_set_size",
                "delta_mode", "delta_temperature",
                "drug_contrast_weight", "drug_contrast_temperature",
                "drug_difference_weight",
                "molecule_swap_weight", "molecule_swap_margin",
                "molecule_swap_difference_weight",
                "validate_delta_batches", "lr",
                "weight_decay", "warmup_fraction", "seed", "ddp_backend",
            ),
        )
        core.load_state_dict(state["state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng_state(
            state["rng_states"], rng, device, world=world, rank=rank
        )
        start_step = int(state["step"])
        if start_step >= args.steps:
            raise RuntimeError("resume checkpoint already reached requested steps")
        trace = list(state.get("trace", []))
        validation_trace = list(state.get("validation_trace", []))
        resume_from = str(args.resume)

    started = time.time()
    running_total = 0.0
    running_delta = 0.0
    running_delta_objective = 0.0
    running_drug_contrast = 0.0
    running_drug_difference = 0.0
    running_drug_margin = 0.0
    running_molecule_swap = 0.0
    running_molecule_swap_difference = 0.0
    running_molecule_swap_gap = 0.0
    running_molecule_swap_valid_fraction = 0.0
    running_molecule_swapped_full = 0.0
    running_molecule_swapped_hvg = 0.0
    running_full_delta = 0.0
    running_hvg_delta = 0.0
    running_decoder_preservation = 0.0
    optimizer.zero_grad(set_to_none=True)
    for step in range(start_step, args.steps):
        panel = panels[int(schedule_panels[step])]
        drawn = panel.draw(
            args.batch_size,
            rng,
            delta_batch_size=args.delta_batch_size,
            delta_sampling=args.delta_sampling,
        )
        batch = to_device(drawn, morgan_table, device)
        control_kwargs = control_code_to_device(drawn, device)
        molecular = molecular_to_device(drawn, morgan_table, unimol, device)
        delta_batch = delta_to_device(drawn, morgan_table, device, unimol)
        if args.morgan_bit_dropout:
            batch = list(batch)
            batch[1] = drop_morgan_bits(batch[1], args.morgan_bit_dropout)
            batch = tuple(batch)
            delta_batch["morgan"] = drop_morgan_bits(
                delta_batch["morgan"],
                args.morgan_bit_dropout,
                group_index=delta_batch["group_index"],
            )
        sync = (step + 1) % args.accumulate == 0
        # Backpropagate CE before constructing any decoder graph.  Keeping the
        # CE graph alive while decoding all condition groups was the source of
        # rare, data-dependent OOMs.  DDP synchronizes only on the final delta
        # group at an optimizer boundary, so the summed gradient is unchanged.
        with contextlib.nullcontext() if world == 1 else model.no_sync():
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                ce_loss, metrics = adaptive_masked_diffusion_loss(
                    model,
                    *batch,
                    **molecular,
                    **control_kwargs,
                    guidance_dropout=args.guidance_dropout,
                    mask_schedule=args.mask_schedule,
                )
            ce_value = float(ce_loss.detach())
            (ce_loss / args.accumulate).backward()
        del ce_loss

        delta_metric_sum = {
            "delta_loss": 0.0,
            "delta_objective": 0.0,
            "drug_contrast_loss": 0.0,
            "drug_difference_loss": 0.0,
            "drug_match_margin": 0.0,
            "molecule_swap_loss": 0.0,
            "molecule_swap_difference_loss": 0.0,
            "molecule_swap_gap": 0.0,
            "molecule_swap_valid_fraction": 0.0,
            "molecule_swapped_full_pearson": 0.0,
            "molecule_swapped_hvg_pearson": 0.0,
            "full_delta_pearson": 0.0,
            "hvg_delta_pearson": 0.0,
        }
        delta_groups = int(delta_batch["target_delta"].shape[0])
        delta_sets = delta_groups // args.delta_set_size
        swap_set_iterator = None
        if args.molecule_swap_weight or args.molecule_swap_difference_weight:
            swap_source = (
                canonicalize_group_molecular_inputs(delta_batch)
                if core.dlm.separate_effect_path or hasattr(core.dlm, "unimol_fusion")
                else delta_batch
            )
            swapped_delta_batch, _, _ = swap_group_molecular_inputs(swap_source)
            swap_set_iterator = iter_delta_condition_sets(
                swapped_delta_batch, args.delta_set_size
            )
        for set_number, group_batch in enumerate(
            iter_delta_condition_sets(delta_batch, args.delta_set_size)
        ):
            swap_group_batch = (
                next(swap_set_iterator) if swap_set_iterator is not None else None
            )
            group_sync = sync and set_number + 1 == delta_sets
            with (
                contextlib.nullcontext()
                if world == 1 or group_sync
                else model.no_sync()
            ):
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    group_delta_loss, group_delta_metrics = decoded_delta_objective(
                        model,
                        tokenizer,
                        group_batch,
                        scale=panel.tokenizer_scale,
                        mode=args.delta_mode,
                        temperature=args.delta_temperature,
                        drug_contrast_weight=args.drug_contrast_weight,
                        drug_contrast_temperature=args.drug_contrast_temperature,
                        drug_difference_weight=args.drug_difference_weight,
                        molecule_swap_weight=args.molecule_swap_weight,
                        molecule_swap_margin=args.molecule_swap_margin,
                        molecule_swap_difference_weight=(
                            args.molecule_swap_difference_weight
                        ),
                        molecule_swap_batch=swap_group_batch,
                    )
                (
                    args.delta_weight
                    * group_delta_loss
                    / (args.accumulate * delta_sets)
                ).backward()
            for key in delta_metric_sum:
                delta_metric_sum[key] += group_delta_metrics[key]
            del group_delta_loss, group_batch, swap_group_batch
        delta_metrics = {
            key: value / delta_sets for key, value in delta_metric_sum.items()
        }
        decoder_preservation = 0.0
        if decoder_teacher is not None:
            # `batch` is the CE tensor tuple from TRAIN rows, not validation.
            anchor_codes = tokenizer.quantizer.from_indices(batch[0][:2]).float()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                with torch.no_grad():
                    anchor_teacher = decoder_teacher.decode(anchor_codes, delta_batch["full_gene_ids"])
                anchor_prediction = tokenizer.decode(anchor_codes, delta_batch["full_gene_ids"])
                anchor_loss = preservation_loss(anchor_prediction, anchor_teacher)
            decoder_preservation = float(anchor_loss.detach())
            (args.decoder_preservation_weight * anchor_loss / args.accumulate).backward()
            del anchor_codes, anchor_teacher, anchor_prediction, anchor_loss
        total_loss_value = (
            ce_value + args.delta_weight * delta_metrics["delta_objective"]
            + args.decoder_preservation_weight * decoder_preservation
        )
        if sync:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if decoder_teacher is not None:
                torch.nn.utils.clip_grad_norm_([p for p in tokenizer.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        running_loss += metrics["loss"]
        running_total += total_loss_value
        running_delta += delta_metrics["delta_loss"]
        running_delta_objective += delta_metrics["delta_objective"]
        running_drug_contrast += delta_metrics["drug_contrast_loss"]
        running_drug_difference += delta_metrics["drug_difference_loss"]
        running_drug_margin += delta_metrics["drug_match_margin"]
        running_molecule_swap += delta_metrics["molecule_swap_loss"]
        running_molecule_swap_difference += delta_metrics[
            "molecule_swap_difference_loss"
        ]
        running_molecule_swap_gap += delta_metrics["molecule_swap_gap"]
        running_molecule_swap_valid_fraction += delta_metrics[
            "molecule_swap_valid_fraction"
        ]
        running_molecule_swapped_full += delta_metrics[
            "molecule_swapped_full_pearson"
        ]
        running_molecule_swapped_hvg += delta_metrics[
            "molecule_swapped_hvg_pearson"
        ]
        running_full_delta += delta_metrics["full_delta_pearson"]
        running_hvg_delta += delta_metrics["hvg_delta_pearson"]
        running_decoder_preservation += decoder_preservation
        running_mask += metrics["masked_fraction"]
        running_batches += 1
        if lead and (step + 1) % args.log_every == 0:
            row = {
                "step": step + 1,
                "loss": running_total / running_batches,
                "ce_loss": running_loss / running_batches,
                "delta_loss": running_delta / running_batches,
                "delta_objective": running_delta_objective / running_batches,
                "decoder_preservation_loss": running_decoder_preservation / running_batches,
                "drug_contrast_loss": running_drug_contrast / running_batches,
                "drug_difference_loss": running_drug_difference / running_batches,
                "drug_match_margin": running_drug_margin / running_batches,
                "molecule_swap_loss": running_molecule_swap / running_batches,
                "molecule_swap_difference_loss": (
                    running_molecule_swap_difference / running_batches
                ),
                "molecule_swap_gap": running_molecule_swap_gap / running_batches,
                "molecule_swap_valid_fraction": (
                    running_molecule_swap_valid_fraction / running_batches
                ),
                "molecule_swapped_full_pearson": (
                    running_molecule_swapped_full / running_batches
                ),
                "molecule_swapped_hvg_pearson": (
                    running_molecule_swapped_hvg / running_batches
                ),
                "full_delta_pearson": running_full_delta / running_batches,
                "hvg_delta_pearson": running_hvg_delta / running_batches,
                "masked_fraction": running_mask / running_batches,
                "dataset": panel.dataset,
            }
            trace.append(row)
            print(json.dumps(row), flush=True)
            running_loss = running_mask = running_total = running_delta = 0.0
            running_decoder_preservation = 0.0
            running_delta_objective = running_drug_contrast = 0.0
            running_drug_difference = running_drug_margin = 0.0
            running_molecule_swap = running_molecule_swap_difference = 0.0
            running_molecule_swap_gap = 0.0
            running_molecule_swap_valid_fraction = 0.0
            running_molecule_swapped_full = running_molecule_swapped_hvg = 0.0
            running_full_delta = running_hvg_delta = 0.0
            running_batches = 0

        if (step + 1) % args.validate_every == 0 or step + 1 == args.steps:
            model.eval()
            scores = {}
            delta_scores = {}
            with torch.no_grad():
                for index, panel in enumerate(validation):
                    val_rng = np.random.default_rng(
                        args.seed + 60_000 + index
                    )
                    losses = []
                    deltas = []
                    delta_objectives = []
                    drug_contrasts = []
                    drug_differences = []
                    drug_margins = []
                    molecule_swaps = []
                    molecule_swap_differences = []
                    molecule_swap_gaps = []
                    molecule_swap_valid_fractions = []
                    molecule_swapped_full = []
                    molecule_swapped_hvg = []
                    full_delta = []
                    hvg_delta = []
                    for batch_index in range(args.validate_batches):
                        value_draw = panel.draw(
                            args.batch_size,
                            val_rng,
                            delta_batch_size=(
                                args.delta_batch_size
                                if batch_index < args.validate_delta_batches
                                else 0
                            ),
                            delta_sampling=args.delta_sampling,
                        )
                        value = to_device(value_draw, morgan_table, device)
                        value_molecular = molecular_to_device(
                            value_draw, morgan_table, unimol, device
                        )
                        with torch.autocast(
                            device_type=device.type,
                            dtype=torch.bfloat16,
                            enabled=device.type == "cuda",
                        ):
                            _, metric = adaptive_masked_diffusion_loss(
                                model,
                                *value,
                                **value_molecular,
                                **control_code_to_device(value_draw, device),
                                guidance_dropout=0.0,
                                mask_schedule=args.mask_schedule,
                            )
                            if batch_index < args.validate_delta_batches:
                                value_delta = delta_to_device(
                                    value_draw, morgan_table, device, unimol
                                )
                                swap_source = (
                                    canonicalize_group_molecular_inputs(value_delta)
                                    if core.dlm.separate_effect_path or hasattr(core.dlm, "unimol_fusion")
                                    else value_delta
                                )
                                swapped_value_delta, _, _ = (
                                    swap_group_molecular_inputs(swap_source)
                                )
                                swap_value_sets = iter_delta_condition_sets(
                                    swapped_value_delta, args.delta_set_size
                                )
                                group_delta_metrics = []
                                for group_value in iter_delta_condition_sets(
                                    value_delta, args.delta_set_size
                                ):
                                    swap_group_value = next(swap_value_sets)
                                    _, group_delta_metric = decoded_delta_objective(
                                        model,
                                        tokenizer,
                                        group_value,
                                        scale=panel.tokenizer_scale,
                                        mode=args.delta_mode,
                                        temperature=args.delta_temperature,
                                        drug_contrast_weight=args.drug_contrast_weight,
                                        drug_contrast_temperature=args.drug_contrast_temperature,
                                        drug_difference_weight=args.drug_difference_weight,
                                        molecule_swap_weight=args.molecule_swap_weight,
                                        molecule_swap_margin=args.molecule_swap_margin,
                                        molecule_swap_difference_weight=(
                                            args.molecule_swap_difference_weight
                                        ),
                                        compute_molecule_swap_metrics=(
                                            args.delta_set_size > 1
                                        ),
                                        molecule_swap_batch=swap_group_value,
                                    )
                                    group_delta_metrics.append(group_delta_metric)
                                delta_metric = {
                                    key: float(
                                        np.mean(
                                            [metric[key] for metric in group_delta_metrics]
                                        )
                                    )
                                    for key in group_delta_metrics[0]
                                }
                        losses.append(metric["loss"])
                        if batch_index < args.validate_delta_batches:
                            deltas.append(delta_metric["delta_loss"])
                            delta_objectives.append(delta_metric["delta_objective"])
                            drug_contrasts.append(delta_metric["drug_contrast_loss"])
                            drug_differences.append(delta_metric["drug_difference_loss"])
                            drug_margins.append(delta_metric["drug_match_margin"])
                            molecule_swaps.append(delta_metric["molecule_swap_loss"])
                            molecule_swap_differences.append(
                                delta_metric["molecule_swap_difference_loss"]
                            )
                            molecule_swap_gaps.append(delta_metric["molecule_swap_gap"])
                            molecule_swap_valid_fractions.append(
                                delta_metric["molecule_swap_valid_fraction"]
                            )
                            molecule_swapped_full.append(
                                delta_metric["molecule_swapped_full_pearson"]
                            )
                            molecule_swapped_hvg.append(
                                delta_metric["molecule_swapped_hvg_pearson"]
                            )
                            full_delta.append(delta_metric["full_delta_pearson"])
                            hvg_delta.append(delta_metric["hvg_delta_pearson"])
                    scores[panel.dataset] = float(np.mean(losses))
                    delta_scores[panel.dataset] = {
                        "loss": float(np.mean(deltas)),
                        "objective": float(np.mean(delta_objectives)),
                        "drug_contrast_loss": float(np.mean(drug_contrasts)),
                        "drug_difference_loss": float(np.mean(drug_differences)),
                        "drug_match_margin": float(np.mean(drug_margins)),
                        "molecule_swap_loss": float(np.mean(molecule_swaps)),
                        "molecule_swap_difference_loss": float(
                            np.mean(molecule_swap_differences)
                        ),
                        "molecule_swap_gap": float(np.mean(molecule_swap_gaps)),
                        "molecule_swap_valid_fraction": float(
                            np.mean(molecule_swap_valid_fractions)
                        ),
                        "molecule_swapped_full_pearson": float(
                            np.mean(molecule_swapped_full)
                        ),
                        "molecule_swapped_hvg_pearson": float(
                            np.mean(molecule_swapped_hvg)
                        ),
                        "full_pearson": float(np.mean(full_delta)),
                        "hvg_pearson": float(np.mean(hvg_delta)),
                    }
            model.train()
            if lead:
                validation_trace.append(
                    {
                        "step": step + 1,
                        "datasets": scores,
                        "delta": delta_scores,
                    }
                )
                print(
                    "validation",
                    json.dumps({"ce": scores, "delta": delta_scores}),
                    flush=True,
                )

        save = args.checkpoint_every and (step + 1) % args.checkpoint_every == 0
        if save or step + 1 == args.steps:
            rng_states = collect_rng_states(
                rng, device, world=world, rank=rank
            )
            if lead:
                state = {
                    "training_state_version": 2,
                    "state_dict": core.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng_states": rng_states,
                    "step": step + 1,
                    "arguments": vars(args),
                    "levels": levels,
                    "upstream": upstream,
                    "reference_mode": "eb",
                    "token_view": "full",
                    "sampling": args.dataset_sampling,
                    "sampling_weights": {
                        panel.dataset: float(weight)
                        for panel, weight in zip(panels, sampling_weights)
                    },
                    "delta_backward": (
                        "sequential_complete_condition_groups"
                        if args.delta_set_size == 1
                        else f"sequential_matched_drug_sets_of_{args.delta_set_size}"
                    ),
                    "trace": trace,
                    "validation_trace": validation_trace,
                }
                if decoder_teacher is not None:
                    state["decoder_state_dict"] = decoder_adaptation_state(tokenizer, args.decoder_adaptation)
                    state["decoder_contract"] = "same_discrete_vocabulary_adapted_boundary_with_train_reconstruction_preservation"
                if save and step + 1 != args.steps:
                    torch.save(
                        state,
                        args.output_root / f"checkpoint_{step + 1:06d}.pt",
                    )
                if step + 1 == args.steps:
                    torch.save(state, args.output_root / "checkpoint.pt")

    if lead:
        report = {
            "system": (
                "adaptive_eb_separate_effect_unimol_chained_dlm_condition_group_delta"
                if args.separate_effect_path
                else (
                    "adaptive_eb_full_token_chained_dlm_condition_group_st_delta"
                    if args.delta_mode == "paired_st_gumbel"
                    else "adaptive_eb_full_token_chained_dlm_condition_group_delta"
                )
            ),
            "reference": {"mode": "eb", "tokens": args.reference_tokens},
            "token_view": "full",
            "expression_tokens": 128,
            "panel_or_dataset_token": False,
            "levels": levels,
            "datasets": names,
            "handoff_root": str(args.handoff_root),
            "train_rows": {panel.dataset: len(panel.rows) for panel in panels},
            "train_condition_groups": {
                panel.dataset: len(panel.delta_groups) for panel in panels
            },
            "delta_control_eligibility": {
                panel.dataset: {
                    "eligible_rows": panel.delta_eligible_rows,
                    "invalid_rows": panel.delta_invalid_rows,
                    "eligible_complete_groups": len(panel.delta_groups),
                    "excluded_incomplete_groups": panel.delta_excluded_groups,
                    "policy": "exclude_entire_group_if_any_replicate_lacks_exact_control",
                }
                for panel in panels
            },
            "sampling": args.dataset_sampling,
            "mask_schedule": args.mask_schedule,
            "objective": {
                "token_ce": "uniform_mask_ratio_per_sample_masked_token_mean",
                "delta": "full_mask_exact_plate_control_then_condition_group_pearson",
                "delta_contract": GROUP_DELTA_CONTRACT,
                "delta_mode": args.delta_mode,
                "delta_temperature": args.delta_temperature,
                "perturb_control_noise": (
                    "legacy_mode_name_independent_st_gumbel_no_model_control"
                    if args.delta_mode == "paired_st_gumbel"
                    else "not_applicable_soft_expectation"
                ),
                "delta_weight": args.delta_weight,
                "delta_condition_groups_per_rank": args.delta_batch_size,
                "delta_sampling": args.delta_sampling,
                "delta_set_size": args.delta_set_size,
                "drug_contrast_weight": args.drug_contrast_weight,
                "drug_contrast_temperature": args.drug_contrast_temperature,
                "drug_difference_weight": args.drug_difference_weight,
                "legacy_cross_group_drug_objectives": "disabled_side_channel_unsafe",
                "molecule_swap_weight": args.molecule_swap_weight,
                "molecule_swap_margin": args.molecule_swap_margin,
                "molecule_swap_difference_weight": (
                    args.molecule_swap_difference_weight
                ),
                "molecule_swap_contract": (
                    "hold_reference_control_context_dose_time_and_replicates_fixed;"
                    "exchange_only_morgan_and_optional_unimol_features"
                ),
                "molecular_group_canonicalization": (
                    "first_deterministically_ordered_representation_per_benchmark_"
                    "condition;chemistry_fields_only"
                ),
                "morgan_bit_dropout": args.morgan_bit_dropout,
                "validation_delta_sampling": (
                    "fixed_seed_same_condition_groups_at_every_checkpoint"
                ),
                "gene_space_mix": {"full": 0.5, "hvg": 0.5},
                "control_match": "exact_train_context_plate_time_no_fallback",
                "grouping": "dataset_context_benchmark_condition_time",
                "truth_delta": "mean_over_replicates(real_perturbation_minus_exact_train_plate_control)",
                "predicted_delta": "mean_over_replicates(model_perturbation_minus_same_exact_train_plate_control)",
                "group_weighting": "equal_condition_groups",
                "backward_microbatch": (
                    "one_complete_condition_group"
                    if args.delta_set_size == 1
                    else f"matched_drug_set_of_{args.delta_set_size}"
                ),
            },
            "sampling_weights": {
                panel.dataset: float(weight)
                for panel, weight in zip(panels, sampling_weights)
            },
            "parameters": sum(parameter.numel() for parameter in core.parameters()),
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in core.parameters()
                if parameter.requires_grad
            ),
            "trainable_decoder_parameters": sum(
                parameter.numel() for parameter in tokenizer.parameters() if parameter.requires_grad
            ),
            "decoder_adaptation": {
                "scope": args.decoder_adaptation,
                "preservation_weight": args.decoder_preservation_weight if decoder_teacher is not None else 0,
                "preservation_source": "genuine TRAIN token rows; original shared decoder teacher",
                "encoder_gene_embeddings_quantizer": "frozen",
            },
            "molecular_kernel": kernel_initialization,
            "world_size": world,
            "optimizer_updates": updates,
            "start_step": start_step,
            "resume_from": resume_from,
            "warm_start": warm_start,
            "model_initialization": model_initialization,
            "effect_freeze": effect_freeze,
            "conditioning_freeze": conditioning_freeze,
            "architecture": {
                "separate_effect_path": args.separate_effect_path,
                "base_training": (
                    "frozen_for_effect"
                    if args.freeze_base_for_effect
                    else (
                        "conditioning_adapter_only"
                        if args.train_conditioning_only
                        else "jointly_trained"
                    )
                ),
                "compound_bottleneck": args.compound_bottleneck,
                "base": "adaptive_control_reference_plus_vehicle_plus_time",
                "effect": (
                    "morgan_plus_frozen_unimol_query_pooling_per_block_gated_residual"
                    if args.separate_effect_path
                    else "joint_condition_memory"
                ),
                "unimol_query_tokens": args.unimol_query_tokens,
                "dose_time_modulation": (
                    "film" if args.separate_effect_path else "joint_scalar_token"
                ),
                "cfg_dropout": (
                    "effect_only" if args.separate_effect_path else (
                        "perturbation_only_keep_reference"
                        if args.guidance_scope == "perturbation" else "all_condition"
                    )
                ),
            },
            "upstream": upstream,
            "trace": trace,
            "validation_trace": validation_trace,
            "wall_seconds": round(time.time() - started, 2),
            "arguments": {key: str(value) for key, value in vars(args).items()},
        }
        (args.output_root / "run.json").write_text(json.dumps(report, indent=2))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
