"""Align the canonical8_seed2027 split files to our prepared row order.

The handoff (`results/split_handoff/`) supplies one `splits/<dataset>.csv.gz` per
dataset, joined on `prepared_index`. Verified against our sources: every
`prepared_index` in every file exists in the matching panel's `obs` index, for
all six count panels.

Five panels are only partially covered — novartis 46,748 of 53,012 rows,
vcpi_0001 27,517 of 27,577, vcpi_0002 18,139 of 18,197, l1000_phase1 692,787 of
699,276, l1000_phase2 333,263 of 333,680. Every excluded row is a
treated compound row and no control is excluded; the campaign manifests attribute
this to chemical-coverage filtering. Rows absent from a split file are labelled
`excluded` here and must not be trained on, validated on, or scored.

Per the handoff contract:
  * train only on `benchmark_split == "train"`;
  * `val` is for model selection only;
  * `test` stays held out until final scoring;
  * controls are in the split files and are assigned to training.

Every count in the handoff's task table is asserted, so a changed file fails loudly
rather than silently retraining on a different partition.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_v3 import PREPARED_ROOT, PROJECT_ROOT  # noqa: E402

HANDOFF = PROJECT_ROOT / "results" / "split_handoff"
# Dataset name in the handoff -> directory name in the prepared root.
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
# The handoff README's task table, asserted verbatim.
EXPECTED = {
    "op3": (1_486, 115, 212),
    "sciplex": (4_088, 287, 599),
    "tahoe": (47_723, 6_478, 12_817),
    "novartis_batch_2500": (16_200, 15_275, 15_273),
    "vcpi_0001": (14_239, 6_700, 6_578),
    "vcpi_0002": (9_333, 4_445, 4_361),
    "l1000_phase1": (539_804, 51_028, 101_955),
    "l1000_phase2": (247_102, 27_691, 58_470),
}
LABELS = ("train", "val", "test")


def align(dataset: str, panel: str) -> dict:
    frame = pd.read_csv(HANDOFF / "splits" / f"{dataset}.csv.gz")
    obs = pd.read_parquet(PREPARED_ROOT / panel / "obs.parquet")
    index = obs.index.astype(str).to_numpy()

    assignment = dict(
        zip(frame["prepared_index"].astype(str), frame["benchmark_split"].astype(str))
    )
    unknown = set(assignment) - set(index)
    if unknown:
        raise RuntimeError(f"{dataset}: {len(unknown)} split rows absent from the panel")

    partition = np.array([assignment.get(row, "excluded") for row in index], dtype=object)
    counts = {label: int((partition == label).sum()) for label in LABELS}
    counts["excluded"] = int((partition == "excluded").sum())

    expected = EXPECTED[dataset]
    actual = tuple(counts[label] for label in LABELS)
    if actual != expected:
        raise RuntimeError(f"{dataset}: split counts {actual} != handoff table {expected}")

    control = np.load(PREPARED_ROOT / panel / "is_control.npy")
    if counts["excluded"] and control[partition == "excluded"].any():
        raise RuntimeError(f"{dataset}: a control row was excluded from the split")
    if control[partition == "test"].any() or control[partition == "val"].any():
        raise RuntimeError(f"{dataset}: controls must be assigned to training")

    np.save(PREPARED_ROOT / panel / "partition.npy", partition.astype(str))
    return {
        "dataset": dataset,
        "panel": panel,
        "rows": int(len(index)),
        **counts,
        "control_rows_in_train": int(control[partition == "train"].sum()),
        "task": str(frame["benchmark_task"].iloc[0]),
    }


def main() -> None:
    report = {"source": str(HANDOFF), "seed": 2027, "datasets": {}}
    print(f"{'dataset':22} {'rows':>7} {'train':>7} {'val':>7} {'test':>7} {'excluded':>8}  task")
    for dataset, panel in PANEL_OF.items():
        entry = align(dataset, panel)
        report["datasets"][dataset] = entry
        print(
            f"{dataset:22} {entry['rows']:7,} {entry['train']:7,} {entry['val']:7,} "
            f"{entry['test']:7,} {entry['excluded']:8,}  {entry['task']}"
        )
    (PREPARED_ROOT / "splits.json").write_text(json.dumps(report, indent=2))
    print(f"\nwritten: {PREPARED_ROOT}/*/partition.npy and splits.json")


if __name__ == "__main__":
    main()
