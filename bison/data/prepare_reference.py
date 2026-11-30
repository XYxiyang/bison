"""Build V2 gene-wise EB references from canonical train controls."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "multi_ae"
if str(OLD) not in sys.path:
    sys.path.insert(0, str(OLD))

from plate_reference import load_plate_reference  # noqa: E402
from prepare_v3 import PREPARED_ROOT, PROJECT_ROOT  # noqa: E402
from splits import PANEL_OF  # noqa: E402

from bison.data.reference import make_assets, save_assets  # noqa: E402


DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts" / "tokenizer_dlm_v2" / "reference"


def group_context(row_group: np.ndarray, context: np.ndarray, groups: int) -> np.ndarray:
    output = np.full(groups, -1, dtype=np.int64)
    matched = row_group >= 0
    output[row_group[matched]] = context[matched]
    if (output < 0).any():
        raise RuntimeError("plate reference contains a group with no prepared rows")
    # A plate key is context-qualified; assert that instead of trusting the cache.
    for group in range(groups):
        if np.unique(context[row_group == group]).size != 1:
            raise RuntimeError(f"reference group {group} spans multiple contexts")
    return output


def within_group_variance(
    values: np.ndarray,
    control_rows: np.ndarray,
    row_group: np.ndarray,
    plate_mean: np.ndarray,
    control_count: np.ndarray,
    *,
    block: int = 256,
) -> np.ndarray:
    total = np.zeros_like(plate_mean, dtype=np.float64)
    observed = np.zeros(len(plate_mean), dtype=np.int64)
    for start in range(0, len(control_rows), block):
        rows = control_rows[start : start + block]
        groups = row_group[rows]
        if np.any(groups < 0):
            raise RuntimeError("train control without a plate reference group")
        batch = np.asarray(values[rows], dtype=np.float32)
        difference = batch - plate_mean[groups]
        np.add.at(total, groups, np.square(difference, dtype=np.float64))
        np.add.at(observed, groups, 1)
    if not np.array_equal(observed, control_count):
        raise RuntimeError("control counts drifted from canonical plate cache")
    return (total / np.maximum(control_count[:, None] - 1, 1)).astype(np.float32)


def loo_diagnostic(
    values: np.ndarray,
    rows: np.ndarray,
    context: np.ndarray,
    is_control: np.ndarray,
    context_count: np.ndarray,
    assets,
    *,
    block: int = 128,
) -> dict:
    sums = {"context": 0.0, "plate": 0.0, "eb": 0.0}
    absolute = {"context": 0.0, "plate": 0.0, "eb": 0.0}
    entries = 0
    for start in range(0, len(rows), block):
        take = rows[start : start + block]
        x = np.asarray(values[take], dtype=np.float32)
        references = {
            mode: assets.rows_training_reference(
                values,
                take,
                context,
                is_control,
                context_control_count=context_count,
                mode=mode,
            )
            for mode in ("context", "plate", "eb")
        }
        for name, reference in references.items():
            residual = x - reference
            sums[name] += float(np.square(residual, dtype=np.float64).sum())
            absolute[name] += float(np.abs(residual, dtype=np.float64).sum())
        entries += int(x.size)
    return {
        name: {"mse": sums[name] / entries, "mae": absolute[name] / entries}
        for name in sums
    }


def build_panel(prepared: Path, output: Path, *, block: int = 256) -> dict:
    started = time.time()
    values = np.load(prepared / "values.npy", mmap_mode="r")
    context = np.load(prepared / "context.npy")
    is_control = np.load(prepared / "is_control.npy")
    partition = np.load(prepared / "partition.npy", allow_pickle=True)
    legacy = load_plate_reference(prepared, verify=True)
    row_group = legacy.row_index.astype(np.int64)
    plate_mean = legacy.baseline.astype(np.float32)
    context_mean = legacy.context_baseline.astype(np.float32)
    plate_count = legacy.control_count.astype(np.int64)
    context_count = legacy.context_control_count.astype(np.int64)

    if not (len(values) == len(context) == len(is_control) == len(partition) == len(row_group)):
        raise RuntimeError(f"{prepared}: row arrays disagree")
    controls = np.flatnonzero((partition == "train") & is_control)
    if np.any(is_control & (partition != "train")):
        raise RuntimeError(f"{prepared}: held-out control would leak into reference")
    groups = len(plate_mean)
    mapping = group_context(row_group, context, groups)
    variance = within_group_variance(
        values, controls, row_group, plate_mean, plate_count, block=block
    )
    assets = make_assets(
        row_group=row_group,
        group_context=mapping,
        plate_mean=plate_mean,
        context_mean=context_mean,
        within_variance=variance,
        control_count=plate_count,
        source=str(prepared),
    )
    save_assets(assets, output)
    diagnostic = loo_diagnostic(
        values,
        controls,
        context,
        is_control,
        context_count,
        assets,
        block=max(16, block // 2),
    )
    report = {
        **assets.manifest,
        "train_controls": int(len(controls)),
        "min_controls": int(plate_count.min()),
        "median_controls": float(np.median(plate_count)),
        "max_controls": int(plate_count.max()),
        "weight": {
            "mean": float(np.mean(assets.weight)),
            "p10": float(np.quantile(assets.weight, 0.1)),
            "median": float(np.median(assets.weight)),
            "p90": float(np.quantile(assets.weight, 0.9)),
        },
        "control_loo": diagnostic,
        "wall_seconds": round(time.time() - started, 2),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-root", type=Path, default=PREPARED_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--panels", default=",".join(sorted(set(PANEL_OF.values())))
    )
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    panels = [name.strip() for name in args.panels.split(",") if name.strip()]
    report = {"method": "gene_wise_empirical_bayes_v1", "panels": {}}
    for panel in panels:
        value = build_panel(
            args.prepared_root / panel, args.output_root / panel, block=args.block
        )
        report["panels"][panel] = value
        print(panel, json.dumps(value), flush=True)
    target = args.report or args.output_root / "summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
