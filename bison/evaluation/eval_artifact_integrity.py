"""Primary evaluation panel and checkpoint provenance checks; no metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def official_local_queries(prepared_root: Path, dataset: str, panel: str, genes: int):
    vocabulary = np.load(prepared_root / panel / "vocab_index.npy")
    benchmark = np.load(prepared_root / f"{dataset}_benchmark_vocab_index.npy")
    for name, value in (("vocabulary", vocabulary), ("benchmark", benchmark)):
        if (value.ndim != 1 or not np.issubdtype(value.dtype, np.integer)
                or len(np.unique(value)) != len(value)):
            raise RuntimeError(f"{dataset}: invalid official {name} gene panel")
    if len(vocabulary) != genes:
        raise RuntimeError(f"{dataset}: gene vocabulary does not match measured expression columns")
    lookup = {int(gene): index for index, gene in enumerate(vocabulary)}
    if any(int(gene) not in lookup for gene in benchmark):
        raise RuntimeError(f"{dataset}: benchmark genes absent from measured panel")
    return {"full": np.arange(genes, dtype=np.int64),
            "hvg": np.array([lookup[int(gene)] for gene in benchmark], dtype=np.int64)}


def require_official_query(actual, expected, description):
    if not np.array_equal(actual, expected):
        raise RuntimeError(f"{description}: query genes must match the exact ordered official panel")


def source_hashes(prepared_root, handoff_root, dataset, panel, sha256):
    paths = [prepared_root / panel / name for name in (
        "values.npy", "obs.parquet", "vocab_index.npy", "is_control.npy", "partition.npy",
    )]
    paths.extend([prepared_root / f"{dataset}_benchmark_vocab_index.npy",
                  handoff_root / "splits" / f"{dataset}.csv.gz"])
    return {str(path): sha256(path) for path in paths}


def verified_checkpoint_hashes(metadata, project_root, sha256):
    result = {}
    dlm_path = metadata.get("dlm_checkpoint")
    tokenizer_root = metadata.get("arguments", {}).get("tokenizer_root")
    declared = [("dlm", dlm_path, metadata.get("dlm_checkpoint_sha256"))]
    if tokenizer_root and metadata.get("tokenizer_checkpoint_sha256"):
        declared.append(("tokenizer", str(Path(tokenizer_root) / "checkpoint.pt"),
                         metadata["tokenizer_checkpoint_sha256"]))
    for kind, raw_path, reported in declared:
        if raw_path is None:
            continue
        path = Path(raw_path)
        if not path.is_absolute():
            path = project_root / path
        actual = sha256(path)
        if not reported or actual != reported:
            raise RuntimeError(f"{kind}: checkpoint bytes differ from prediction manifest: {path}")
        result[kind] = {"path": str(path), "sha256": actual, "verified_against_prediction_manifest": True}
    return result
