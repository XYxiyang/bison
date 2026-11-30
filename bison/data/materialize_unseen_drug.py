"""Materialize the audited global unseen-drug split without touching old data.

The imported handoff contains row assignments and symbol-level HVG lists, while
the tokenizer/DLM consume the existing measured-full prepared matrices.  This
adapter creates a lightweight prepared overlay: immutable matrices are symlinked,
and only partition, HVG-axis and DLM-feature metadata are rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OLD = PROJECT_ROOT / "bison" / "data" / "preparation"
if str(OLD) not in sys.path:
    sys.path.insert(0, str(OLD))

from prepare_v3 import (  # noqa: E402
    ALL_PANELS,
    DATASET_ALIAS,
    PREPARED_ROOT,
    panel_symbol_map,
)
from splits import PANEL_OF  # noqa: E402


IMPORT_ROOT = (
    PROJECT_ROOT
    / "results/imported/final_split_all_data_hvg_seed2027_20260827"
    / "final_split_all_data_hvg_seed2027"
)
DEFINITION_ROOT = IMPORT_ROOT / "data/final_global_split_all_data_hvg_seed2027"
OUTPUT_PREPARED = (
    PROJECT_ROOT / "artifacts/unseen_drug_seed2027_all_data_hvg/prepared"
)
OUTPUT_HANDOFF = (
    PROJECT_ROOT / "results/split_handoff_unseen_drug_seed2027_all_data_hvg"
)
OUTPUT_FEATURES = (
    PROJECT_ROOT / "artifacts/dlm_features_unseen_drug_seed2027_all_data_hvg"
)
SOURCE_FEATURES = PROJECT_ROOT / "artifacts/dlm_features"
ARCHIVE = PROJECT_ROOT / "results/final_split_all_data_hvg_seed2027_20260827.zip"


def file_sha256(path: Path, block: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def require_empty(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {path}")
    path.mkdir(parents=True, exist_ok=True)


def link(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.symlink_to(source.resolve())


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--definition-root", type=Path, default=DEFINITION_ROOT)
    parser.add_argument("--base-prepared", type=Path, default=PREPARED_ROOT)
    parser.add_argument("--source-features", type=Path, default=SOURCE_FEATURES)
    parser.add_argument("--output-prepared", type=Path, default=OUTPUT_PREPARED)
    parser.add_argument("--output-handoff", type=Path, default=OUTPUT_HANDOFF)
    parser.add_argument("--output-features", type=Path, default=OUTPUT_FEATURES)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    return parser.parse_args()


def main() -> None:
    args = parse()
    audit = json.loads((args.definition_root / "audit.json").read_text())
    if audit.get("status") not in {"valid", "complete"}:
        raise RuntimeError("imported split audit is not valid")
    if audit["hvg"].get("selection_includes_validation_and_test") is not True:
        raise RuntimeError("expected the explicitly transductive all-data HVG handoff")

    require_empty(args.output_prepared)
    require_empty(args.output_handoff)
    require_empty(args.output_features)
    (args.output_handoff / "splits").mkdir()

    imported_vocab = np.load(
        args.definition_root.parents[1] / "gene_list_v3_updated_ensembl.npy"
    ).astype(str)
    base_vocab = np.load(args.base_prepared / "vocab_ensembl.npy").astype(str)
    if not np.array_equal(imported_vocab, base_vocab):
        raise RuntimeError("imported and local measured-full vocabularies differ")
    vocab_position = {gene: index for index, gene in enumerate(base_vocab)}

    # Root-level immutable assets are shared. Benchmark arrays and splits are
    # deliberately regenerated below for this exact task.
    replaced_prefixes = tuple(f"{dataset}_benchmark_" for dataset in PANEL_OF)
    for source in args.base_prepared.iterdir():
        if not source.is_file() or source.name in {"splits.json"}:
            continue
        if source.name.startswith(replaced_prefixes):
            continue
        link(source, args.output_prepared / source.name)

    units = pd.read_csv(
        args.definition_root / "tasks/unseen_drug/units.csv.gz", dtype=str
    )
    if not units["global_drug_id"].is_unique:
        raise RuntimeError("global unseen-drug unit table is not unique")
    unit_map = dict(zip(units["global_drug_id"], units["benchmark_split"]))
    split_drugs = {
        label: set(units.loc[units["benchmark_split"] == label, "global_drug_id"])
        for label in ("train", "val", "test")
    }
    if any(
        split_drugs[a] & split_drugs[b]
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise RuntimeError("global unseen-drug folds overlap")

    report = {
        "schema_version": 1,
        "task": "unseen_drug",
        "seed": 2027,
        "archive": str(args.archive),
        "archive_sha256": file_sha256(args.archive),
        "global_drugs": int(len(units)),
        "drug_split_counts": {key: len(value) for key, value in split_drugs.items()},
        "hvg_selection": "all_chemically_eligible_rows_transductive",
        "hvg_includes_validation_and_test": True,
        "datasets": {},
    }
    partitions: dict[str, np.ndarray] = {}
    all_observed_units = []

    for dataset, panel in PANEL_OF.items():
        source_directory = args.base_prepared / panel
        target_directory = args.output_prepared / panel
        target_directory.mkdir()
        for source in source_directory.iterdir():
            if source.name != "partition.npy":
                link(source, target_directory / source.name)

        assignment_path = (
            args.definition_root
            / "tasks/unseen_drug/assignments"
            / f"{dataset}.csv.gz"
        )
        frame = pd.read_csv(assignment_path)
        obs = pd.read_parquet(source_directory / "obs.parquet", columns=[])
        obs_index = obs.index.astype(str).to_numpy()
        source_index = frame["benchmark_source_index"].astype(str)
        if not source_index.is_unique:
            raise RuntimeError(f"{dataset}: assignment row ids are not unique")
        unknown = set(source_index) - set(obs_index)
        if unknown:
            raise RuntimeError(f"{dataset}: {len(unknown)} assignment rows are unknown")
        assignment = dict(zip(source_index, frame["benchmark_split"].astype(str)))
        partition = np.asarray(
            [assignment.get(index, "excluded") for index in obs_index], dtype=str
        )
        control = np.load(source_directory / "is_control.npy").astype(bool)
        if np.any(control & (partition != "train")):
            raise RuntimeError(f"{dataset}: every control must remain in train")
        treated = frame.loc[~frame["is_control"].astype(bool)]
        expected = treated["global_drug_id"].map(unit_map)
        if expected.isna().any() or not np.array_equal(
            expected.astype(str).to_numpy(), treated["benchmark_split"].astype(str).to_numpy()
        ):
            raise RuntimeError(f"{dataset}: row split disagrees with global drug units")
        partitions[dataset] = partition
        np.save(target_directory / "partition.npy", partition)

        # Adapt the new schema to the evaluator's historical join contract while
        # preserving all new global identifiers as additional columns.
        adapted = frame.copy()
        adapted.insert(0, "prepared_index", source_index)
        adapted["benchmark_perturbation"] = adapted["global_drug_id"]
        adapted["benchmark_condition"] = adapted["global_condition_id"]
        adapted["benchmark_chemical_eligible"] = True
        adapted.to_csv(
            args.output_handoff / "splits" / f"{dataset}.csv.gz",
            index=False,
            compression="gzip",
        )

        hvg_path = args.definition_root / "hvg/unseen_drug" / f"{dataset}.npy"
        hvg_manifest_path = hvg_path.with_suffix(".manifest.json")
        hvg_manifest = json.loads(hvg_manifest_path.read_text())
        if file_sha256(hvg_path) != hvg_manifest["file_sha256"]:
            raise RuntimeError(f"{dataset}: HVG file hash mismatch")
        symbols = np.load(hvg_path).astype(str)
        source_key = DATASET_ALIAS.get(dataset, dataset)
        symbol_map, _ = panel_symbol_map(ALL_PANELS[source_key])
        missing = [symbol for symbol in symbols if symbol not in symbol_map]
        ambiguous = [
            symbol for symbol in symbols if len(symbol_map.get(symbol, ())) != 1
        ]
        if missing or ambiguous:
            raise RuntimeError(
                f"{dataset}: HVG mapping missing={len(missing)} ambiguous={len(ambiguous)}"
            )
        ensembl = np.asarray([next(iter(symbol_map[symbol])) for symbol in symbols])
        if len(set(ensembl)) != len(ensembl):
            raise RuntimeError(f"{dataset}: mapped HVG Ensembl ids are not unique")
        absent = [gene for gene in ensembl if gene not in vocab_position]
        if absent:
            raise RuntimeError(f"{dataset}: {len(absent)} HVGs absent from full vocabulary")
        benchmark = np.asarray([vocab_position[gene] for gene in ensembl], dtype=np.int64)
        observed = set(np.load(source_directory / "vocab_index.npy").astype(int))
        if any(int(index) not in observed for index in benchmark):
            raise RuntimeError(f"{dataset}: an HVG is not measured by its dataset")
        np.save(args.output_prepared / f"{dataset}_benchmark_symbol.npy", symbols)
        np.save(args.output_prepared / f"{dataset}_benchmark_ensembl.npy", ensembl)
        np.save(
            args.output_prepared / f"{dataset}_benchmark_vocab_index.npy", benchmark
        )

        counts = {
            label: int(np.sum(partition == label))
            for label in ("train", "val", "test", "excluded")
        }
        expected_counts = audit["unseen_drug"]["dataset_split_counts"][dataset]
        if any(counts[label] != int(expected_counts[label]) for label in expected_counts):
            raise RuntimeError(f"{dataset}: split counts differ from imported audit")
        all_observed_units.append(
            treated[["global_drug_id", "benchmark_split"]].drop_duplicates()
        )
        report["datasets"][dataset] = {
            "panel": panel,
            "rows": int(len(partition)),
            "split_counts": counts,
            "controls_train": int(control.sum()),
            "hvg_genes": int(len(benchmark)),
            "assignment_sha256": file_sha256(assignment_path),
            "hvg_file_sha256": file_sha256(hvg_path),
        }

    observed_units = pd.concat(all_observed_units, ignore_index=True).drop_duplicates()
    if set(observed_units["global_drug_id"]) != set(units["global_drug_id"]):
        raise RuntimeError("dataset assignments do not cover the global drug unit table")
    if observed_units.groupby("global_drug_id")["benchmark_split"].nunique().max() != 1:
        raise RuntimeError("a global drug has mixed assignments across datasets")

    # DLM molecular/reference arrays are unchanged because the eligible row set
    # and every control row are unchanged. Only the partition field is replaced.
    for name in ("morgan_table.npy", "context_mean.npy", "context_std.npy"):
        link(args.source_features / name, args.output_features / name)
    source_feature_summary = json.loads(
        (args.source_features / "features_summary.json").read_text()
    )
    feature_summary = {
        **source_feature_summary,
        "split": "global_unseen_drug_seed2027",
        "source_features": str(args.source_features),
        "datasets": {},
    }
    for dataset in PANEL_OF:
        source = np.load(args.source_features / f"{dataset}.npz", allow_pickle=True)
        if len(source["partition"]) != len(partitions[dataset]):
            raise RuntimeError(f"{dataset}: source feature rows do not align")
        payload = {key: source[key] for key in source.files}
        payload["partition"] = partitions[dataset]
        target = args.output_features / f"{dataset}.npz"
        np.savez(target, **payload)
        feature_summary["datasets"][dataset] = {
            **source_feature_summary["datasets"][dataset],
            "split_counts": report["datasets"][dataset]["split_counts"],
            "artifact_sha256": file_sha256(target),
        }
    (args.output_features / "features_summary.json").write_text(
        json.dumps(feature_summary, indent=2)
    )

    (args.output_prepared / "splits.json").write_text(json.dumps(report, indent=2))
    (args.output_handoff / "manifest.json").write_text(json.dumps(report, indent=2))
    (args.output_handoff / "README.md").write_text(
        "# Global unseen-drug split, seed 2027\n\n"
        "Generated by `bison/data/materialize_unseen_drug.py`. "
        "Drug identities are globally disjoint across train/val/test. The supplied "
        "HVGs are transductive all-eligible-row selections and include val/test.\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
