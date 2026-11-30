"""Canonical plate-control -> combine-replicates -> score evaluation.

For every evaluated replicate, compute a baseline from TRAIN controls matched
exactly on (context, plate, perturbation time).  Subtract that same baseline
from its real and predicted profiles.  Next combine the resulting deltas across
plates/replicates that share one biological (context, condition, time) unit.
Finally compute Pearson correlation across genes per unit and macro-average
units with equal weight.

Plate is deliberately a control-matching nuisance variable, not a final
scoring-group key.  Missing exact controls invalidate a biological unit; this
canonical scorer never falls back to pooled controls.  A separate diagnostic
script is required for single-plate/profile scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Hashable, Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from bison.evaluation.eval_artifact_integrity import (
    official_local_queries, require_official_query, source_hashes,
    verified_checkpoint_hashes,
)

PANEL_OF = {
    "op3": "op3",
    "sciplex": "sciplex",
    "tahoe": "tahoe",
    "novartis_batch_2500": "novartis",
    "vcpi_0001": "vcpi_0001",
    "vcpi_0002": "vcpi_0002",
    "l1000_phase1": "l1000_phase1",
    "l1000_phase2": "l1000_phase2",
}

MATCH_LEVELS = ("context_plate_time", "invalid")


def pearson(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denominator) if denominator > 0 else float("nan")


def row_mean(array, rows: np.ndarray, *, chunk_size: int = 512) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) == 0:
        raise ValueError("cannot average zero rows")
    total = np.zeros(array.shape[1], dtype=np.float64)
    for start in range(0, len(rows), chunk_size):
        block = np.asarray(array[rows[start : start + chunk_size]], dtype=np.float32)
        total += block.sum(axis=0, dtype=np.float64)
    return total / len(rows)


def normalized(value: object) -> Hashable:
    if pd.isna(value):
        return "__missing__"
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


@dataclass(frozen=True)
class Match:
    level: str
    key: tuple[Hashable, ...] | None


class ControlMatcher:
    def __init__(
        self,
        values,
        control_rows: np.ndarray,
        context: np.ndarray,
        plate: np.ndarray,
        time: np.ndarray,
    ) -> None:
        self.values = values
        exact: dict[tuple[Hashable, ...], list[int]] = defaultdict(list)
        for row in np.asarray(control_rows, dtype=np.int64):
            ctx = normalized(context[row])
            plt = normalized(plate[row])
            when = normalized(time[row])
            exact[(ctx, plt, when)].append(int(row))
        self.rows = {"context_plate_time": exact}
        self.cache: dict[tuple[str, tuple[Hashable, ...]], np.ndarray] = {}

    def match(self, context: object, plate: object, time: object) -> Match:
        ctx = normalized(context)
        plt = normalized(plate)
        when = normalized(time)
        key = (ctx, plt, when)
        if key in self.rows["context_plate_time"]:
            return Match("context_plate_time", key)
        return Match("invalid", None)

    def mean(self, match: Match) -> np.ndarray:
        if match.level == "invalid" or match.key is None:
            raise ValueError("invalid matches have no control mean")
        cache_key = (match.level, match.key)
        if cache_key not in self.cache:
            rows = np.asarray(self.rows[match.level][match.key], dtype=np.int64)
            self.cache[cache_key] = row_mean(self.values, rows)
        return self.cache[cache_key]


def parse_models(values: Iterable[str]) -> dict[str, Path]:
    models: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--model must be LABEL=PATH, received {value!r}")
        label, raw_path = value.split("=", 1)
        label = label.strip()
        if not label or label in models:
            raise ValueError(f"invalid or duplicate model label {label!r}")
        models[label] = Path(raw_path)
    if not models:
        raise ValueError("at least one --model is required")
    return models


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--handoff-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--datasets", default=",".join(PANEL_OF))
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    return parser.parse_args()


def prediction_artifacts(
    model_root: Path, dataset: str, space: str
) -> tuple[np.ndarray, object, np.ndarray]:
    root = model_root / dataset / space
    rows = np.load(root / f"{dataset}_rows.npy")
    predictions = np.load(root / f"{dataset}_predictions.npy", mmap_mode="r")
    query_local = np.load(root / f"{dataset}_query_local.npy")
    for name, indices in (("rows", rows), ("query_local", query_local)):
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise RuntimeError(f"{root}: {name} must be a one-dimensional integer array")
    if predictions.shape != (len(rows), len(query_local)):
        raise RuntimeError(
            f"{model_root}/{dataset}/{space}: prediction shape {predictions.shape} "
            f"does not match rows/query {(len(rows), len(query_local))}"
        )
    return rows, predictions, query_local


def require_complete_split_rows(rows, split_label, is_control, split_name, dataset):
    expected = np.flatnonzero((split_label == split_name) & ~is_control)
    if len(expected) == 0:
        raise RuntimeError(f"{dataset}: empty expected non-control {split_name} split")
    if rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer):
        raise RuntimeError(f"{dataset}: prediction rows must be one-dimensional integers")
    if len(np.unique(rows)) != len(rows):
        raise RuntimeError(f"{dataset}: duplicate prediction rows are forbidden")
    if not np.array_equal(np.sort(rows), expected):
        missing = np.setdiff1d(expected, rows)
        unexpected = np.setdiff1d(rows, expected)
        raise RuntimeError(
            f"{dataset}: predictions must cover the complete non-control {split_name} split; "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )
    return expected


def require_finite_primary_mean(scores, *, description):
    scores = np.asarray(scores, dtype=np.float64)
    if not scores.size or not np.isfinite(scores).all():
        raise RuntimeError(f"{description}: undefined/nonfinite primary group correlation; refusing to drop groups")
    return float(scores.mean())


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_provenance(output_root, dataset, split_name, expected_rows, model_roots,
                     prepared_root, handoff_root):
    project_root = Path(__file__).resolve().parents[2]
    payload = {
        "dataset": dataset, "split": split_name,
        "row_policy": "unique_complete_noncontrol_split",
        "undefined_primary_correlation_policy": "hard_fail",
        "expected_rows": int(len(expected_rows)),
        "expected_rows_sorted_int64_le_sha256": hashlib.sha256(
            np.asarray(expected_rows, dtype="<i8").tobytes()
        ).hexdigest(),
        "scorer_sha256": file_sha256(Path(__file__)),
        "contract_sha256": file_sha256(project_root / "EVALUATION_CONTRACT.md"),
        "integrity_helper_sha256": file_sha256(project_root / "bison/evaluation/eval_artifact_integrity.py"),
        "source_artifact_sha256": source_hashes(
            prepared_root, handoff_root, dataset, PANEL_OF[dataset], file_sha256,
        ),
        "query_policy": "exact_ordered_official_full_and_benchmark_hvg_panels",
        "models": {},
    }
    for label, model_root in model_roots.items():
        files = {}
        for space in ("full", "hvg"):
            for suffix in ("rows", "predictions", "query_local"):
                path = model_root / dataset / space / f"{dataset}_{suffix}.npy"
                files[str(path)] = file_sha256(path)
            path = output_root / "groups" / label / f"{dataset}_{space}.groups.csv.gz"
            files[str(path)] = file_sha256(path)
        manifest = model_root / dataset / "run.json"
        info = {"artifact_sha256": files}
        if manifest.exists():
            metadata = json.loads(manifest.read_text())
            files[str(manifest)] = file_sha256(manifest)
            info["checkpoint_path_reported_by_sampler"] = metadata.get("dlm_checkpoint")
            info["checkpoint_sha256_reported_by_sampler"] = metadata.get("dlm_checkpoint_sha256")
            info["tokenizer_sha256_reported_by_sampler"] = metadata.get("tokenizer_checkpoint_sha256")
            info["independently_verified_checkpoints"] = verified_checkpoint_hashes(
                metadata, project_root, file_sha256,
            )
        payload["models"][label] = info
    target = output_root / "provenance"
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{dataset}.json").write_text(json.dumps(payload, indent=2) + "\n")


def group_positions(
    context: np.ndarray, condition: np.ndarray, time: np.ndarray
) -> list[np.ndarray]:
    keys = pd.MultiIndex.from_arrays(
        [context.astype(str), condition.astype(str), time.astype(str)]
    )
    codes, _ = pd.factorize(keys, sort=True)
    order = np.argsort(codes, kind="stable")
    starts = np.flatnonzero(np.r_[True, codes[order][1:] != codes[order][:-1]])
    stops = np.r_[starts[1:], len(order)]
    return [order[start:stop] for start, stop in zip(starts, stops, strict=True)]


def dataset_metadata(
    prepared_root: Path, handoff_root: Path, dataset: str
) -> tuple[object, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    panel = PANEL_OF[dataset]
    directory = prepared_root / panel
    values = np.load(directory / "values.npy", mmap_mode="r")
    obs = pd.read_parquet(
        directory / "obs.parquet",
        columns=["cell_type", "plate", "pert_time_h"],
    )
    is_control = np.load(directory / "is_control.npy").astype(bool)
    split = pd.read_csv(
        handoff_root / "splits" / f"{dataset}.csv.gz",
        usecols=[
            "prepared_index",
            "benchmark_context",
            "benchmark_condition",
            "benchmark_split",
            "is_control",
        ],
    )
    positions = obs.index.astype(str).get_indexer(split["prepared_index"].astype(str))
    if (positions < 0).any() or len(np.unique(positions)) != len(positions):
        raise RuntimeError(f"{dataset}: handoff rows do not map one-to-one to prepared rows")
    if not np.array_equal(is_control[positions], split["is_control"].astype(bool)):
        raise RuntimeError(f"{dataset}: handoff/prepared control labels disagree")
    observed_context = obs["cell_type"].astype(str).to_numpy()[positions]
    benchmark_context = split["benchmark_context"].astype(str).to_numpy()
    if not np.array_equal(observed_context, benchmark_context):
        raise RuntimeError(f"{dataset}: benchmark and prepared contexts disagree")

    n_rows = len(obs)
    split_label = np.full(n_rows, "excluded", dtype=object)
    condition = np.full(n_rows, "", dtype=object)
    context = obs["cell_type"].astype(str).to_numpy()
    split_label[positions] = split["benchmark_split"].astype(str).to_numpy()
    condition[positions] = split["benchmark_condition"].astype(str).to_numpy()
    train_controls = positions[
        (split["benchmark_split"].astype(str).to_numpy() == "train")
        & split["is_control"].astype(bool).to_numpy()
    ]
    return (
        values,
        obs,
        split_label,
        condition,
        context,
        train_controls.astype(np.int64),
        is_control,
    )


def evaluate_dataset(
    *,
    dataset: str,
    model_roots: dict[str, Path],
    prepared_root: Path,
    handoff_root: Path,
    output_root: Path,
    split_name: str,
) -> list[dict]:
    values, obs, split_label, condition, context, train_controls, is_control = (
        dataset_metadata(prepared_root, handoff_root, dataset)
    )
    plate = obs["plate"].to_numpy()
    time = obs["pert_time_h"].to_numpy()
    matcher = ControlMatcher(values, train_controls, context, plate, time)
    official_queries = official_local_queries(
        prepared_root, dataset, PANEL_OF[dataset], values.shape[1],
    )

    canonical_rows: np.ndarray | None = None
    artifacts: dict[tuple[str, str], tuple[object, np.ndarray]] = {}
    canonical_local: dict[str, np.ndarray] = {}
    for label, model_root in model_roots.items():
        for space in ("full", "hvg"):
            rows, predictions, query_local = prediction_artifacts(
                model_root, dataset, space
            )
            if (len(query_local) < 2 or len(np.unique(query_local)) != len(query_local)
                    or np.any(query_local < 0) or np.any(query_local >= values.shape[1])):
                raise RuntimeError(f"{dataset}/{label}/{space}: invalid or duplicate query genes")
            require_official_query(query_local, official_queries[space], f"{dataset}/{label}/{space}")
            if canonical_rows is None:
                canonical_rows = rows
            elif not np.array_equal(rows, canonical_rows):
                raise RuntimeError(f"{dataset}: prediction row alignment differs for {label}")
            if space in canonical_local and not np.array_equal(
                query_local, canonical_local[space]
            ):
                raise RuntimeError(f"{dataset}/{space}: query genes differ for {label}")
            canonical_local.setdefault(space, query_local)
            artifacts[(label, space)] = (predictions, query_local)

    assert canonical_rows is not None
    rows = canonical_rows
    expected_rows = require_complete_split_rows(rows, split_label, is_control, split_name, dataset)
    if np.any(condition[rows] == ""):
        raise RuntimeError(f"{dataset}: a predicted row has no benchmark condition")

    matches = [matcher.match(context[row], plate[row], time[row]) for row in rows]
    row_coverage = {level: sum(match.level == level for match in matches) for level in MATCH_LEVELS}
    if row_coverage["invalid"]:
        raise RuntimeError(
            f"{dataset}: {row_coverage['invalid']} evaluated replicates lack an exact "
            "(context, plate, time) TRAIN-control baseline"
        )
    groups = group_positions(context[rows], condition[rows], time[rows])
    group_shared: list[dict] = []
    for positions in groups:
        prepared_rows = rows[positions]
        counts = {
            level: sum(matches[position].level == level for position in positions)
            for level in MATCH_LEVELS
        }
        valid = counts["invalid"] == 0
        baseline = None
        if valid:
            baseline = np.stack(
                [matcher.mean(matches[position]) for position in positions], axis=0
            ).mean(axis=0)
        group_shared.append(
            {
                "positions": positions,
                "prepared_rows": prepared_rows,
                "context": str(context[prepared_rows[0]]),
                "condition": str(condition[prepared_rows[0]]),
                "time": str(normalized(time[prepared_rows[0]])),
                "replicates": int(len(positions)),
                "plates": int(len({normalized(plate[row]) for row in prepared_rows})),
                "valid_baseline": bool(valid),
                "baseline": baseline,
                **{f"match_rows_{level}": int(counts[level]) for level in MATCH_LEVELS},
            }
        )

    per_arm: dict[tuple[str, str], list[dict]] = {
        (label, space): [] for label in model_roots for space in ("full", "hvg")
    }
    for shared in group_shared:
        positions = shared["positions"]
        prepared_rows = shared["prepared_rows"]
        common = {
            key: value
            for key, value in shared.items()
            if key not in {"positions", "prepared_rows", "baseline"}
        }
        real_full = (
            row_mean(values, prepared_rows) if shared["valid_baseline"] else None
        )
        for space in ("full", "hvg"):
            local = canonical_local[space]
            real = real_full[local] if real_full is not None else None
            baseline = (
                shared["baseline"][local] if shared["baseline"] is not None else None
            )
            for label in model_roots:
                result = dict(common)
                if real is None or baseline is None:
                    result.update(pearson_delta=np.nan, profile_pearson=np.nan)
                else:
                    predictions, _ = artifacts[(label, space)]
                    predicted = row_mean(predictions, positions)
                    result.update(
                        pearson_delta=pearson(real - baseline, predicted - baseline),
                        profile_pearson=pearson(real, predicted),
                    )
                per_arm[(label, space)].append(result)

    records: list[dict] = []
    for label in model_roots:
        for space in ("full", "hvg"):
            frame = pd.DataFrame(per_arm[(label, space)])
            primary_mean = require_finite_primary_mean(
                frame["pearson_delta"], description=f"{dataset}/{label}/{space}"
            )
            target = output_root / "groups" / label
            target.mkdir(parents=True, exist_ok=True)
            frame.to_csv(
                target / f"{dataset}_{space}.groups.csv.gz",
                index=False,
                compression="gzip",
            )
            valid_baseline = frame["valid_baseline"].astype(bool)
            valid_pearson = valid_baseline & frame["pearson_delta"].notna()
            records.append(
                {
                    "model": label,
                    "dataset": dataset,
                    "space": space,
                    "split": split_name,
                    "rows": int(len(rows)),
                    "groups": int(len(frame)),
                    "valid_baseline_groups": int(valid_baseline.sum()),
                    "valid_pearson_groups": int(valid_pearson.sum()),
                    "pearson_delta": primary_mean,
                    "profile_pearson": float(frame.loc[valid_baseline, "profile_pearson"].mean()),
                    **{f"match_rows_{level}": int(row_coverage[level]) for level in MATCH_LEVELS},
                }
            )
    write_provenance(output_root, dataset, split_name, expected_rows, model_roots,
                     prepared_root, handoff_root)
    return records


def main() -> None:
    args = parse()
    models = parse_models(args.model)
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.output_root}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    unknown = set(datasets) - set(PANEL_OF)
    if unknown:
        raise ValueError(f"unknown datasets: {sorted(unknown)}")

    records: list[dict] = []
    for dataset in datasets:
        dataset_records = evaluate_dataset(
            dataset=dataset,
            model_roots=models,
            prepared_root=args.prepared_root,
            handoff_root=args.handoff_root,
            output_root=args.output_root,
            split_name=args.split,
        )
        records.extend(dataset_records)
        print(json.dumps({"dataset": dataset, "records": dataset_records}), flush=True)

    frame = pd.DataFrame(records)
    frame.to_csv(args.output_root / "plate_matched_control_eval.csv", index=False)
    macro = (
        frame.groupby(["model", "space"], sort=False)[
            ["pearson_delta", "profile_pearson"]
        ]
        .mean()
        .reset_index()
    )
    group_weighted = (
        frame.assign(
            pearson_sum=frame["pearson_delta"] * frame["valid_pearson_groups"],
            profile_sum=frame["profile_pearson"] * frame["valid_baseline_groups"],
        )
        .groupby(["model", "space"], sort=False)
        .agg(
            pearson_sum=("pearson_sum", "sum"),
            pearson_groups=("valid_pearson_groups", "sum"),
            profile_sum=("profile_sum", "sum"),
            profile_groups=("valid_baseline_groups", "sum"),
        )
        .reset_index()
    )
    group_weighted["pearson_delta"] = (
        group_weighted["pearson_sum"] / group_weighted["pearson_groups"]
    )
    group_weighted["profile_pearson"] = (
        group_weighted["profile_sum"] / group_weighted["profile_groups"]
    )
    payload = {
        "system": "canonical_plate_control_combine_replicates_score_v1",
        "split": args.split,
        "grouping": "benchmark_context + benchmark_condition + perturbation_time",
        "control_source": "training controls only",
        "control_match": "exact context + plate + perturbation_time",
        "fallback_order": [],
        "invalid_policy": "invalidate a biological group if any replicate lacks an exact train plate-control",
        "prediction_row_policy": "require_unique_complete_noncontrol_split",
        "undefined_primary_correlation_policy": "hard_fail_without_dropping_groups",
        "truth_delta": "mean_over_replicates(real_profile - exact_train_plate_control_mean)",
        "prediction_delta": "mean_over_replicates(predicted_profile - same_exact_train_plate_control_mean)",
        "aggregation": "equal-weight macro mean of within-group across-gene Pearson",
        "models": {label: str(path) for label, path in models.items()},
        "dataset_macro": macro.to_dict(orient="records"),
        "group_weighted_macro": group_weighted[
            ["model", "space", "pearson_delta", "profile_pearson", "pearson_groups", "profile_groups"]
        ].to_dict(orient="records"),
    }
    (args.output_root / "plate_matched_control_eval.json").write_text(
        json.dumps(payload, indent=2)
    )
    final_artifacts = [args.output_root / name for name in (
        "plate_matched_control_eval.csv", "plate_matched_control_eval.json",
    )]
    final_artifacts.extend(args.output_root / "provenance" / f"{name}.json" for name in datasets)
    (args.output_root / "artifact_integrity.json").write_text(json.dumps({
        "scope": "final_summary_and_dataset_provenance_bytes",
        "artifact_sha256": {str(path): file_sha256(path) for path in final_artifacts},
    }, indent=2) + "\n")
    print(json.dumps(payload["dataset_macro"], indent=2), flush=True)


if __name__ == "__main__":
    main()
