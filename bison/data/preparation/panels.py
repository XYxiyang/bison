"""Multi-panel preparation for the cross-dataset slot tokenizer.

The shared gene space is the OP3 cross-context benchmark's own 2,000-gene panel,
reproduced from `bison_tokenizer.op3_cross_context_oracle.training_variance_panel`
(training-row variance, symbol tie-break). Every training panel is represented by
whichever subset of those 2,000 genes it actually measured; the tokenizer is
gene-token on both sides, so a missing gene is simply an absent vocabulary index,
not a shape change.

Two things this deliberately does *not* do:

  * L1000 is excluded. It is quantile-normalized inferred log2 expression bounded
    to [0, 15] with no zeros, while every other panel (and OP3) is raw UMI counts
    (DATA_AUDIT.md Finding 6). They are not the same random variable, and it only
    covers 212 of the 2,000 OP3 genes anyway.
  * No OP3 expression value ever enters training. The 2,000-gene panel definition
    is part of the benchmark protocol -- all seven published baselines are scored
    in exactly this space -- but the OP3 matrix is only read at export time.

Normalization is `log1p(counts * 10000 / psbulk_counts)`, identical to
`op3_oracle_cell_eval.depth_normlog`, so real and reconstructed OP3 profiles land
on the axis cell-eval expects.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SOURCE_ROOT = PROJECT_ROOT / "chem-perturbridge"
PREPARED_ROOT = PROJECT_ROOT / "artifacts" / "multi_panel_op3_heldout" / "prepared"

NORMALIZATION_DEPTH = 10_000.0
OP3_PANEL_GENES = 2_000
OP3_CONTROL_LABEL = "Dimethyl Sulfoxide_24h"

# Every panel that is raw UMI counts and shares OP3's gene space. L1000 is not
# here on purpose (see the module docstring).
TRAINING_PANELS = {
    "tahoe": "tahoe/tahoe_processed.h5ad",
    "sciplex": "sciplex/srivatsan20_sciplex3_processed.h5ad",
    "novartis": "novartis_batch_2500/novartis_standardized_processed.h5ad",
    "vcpi_0001": "vcpi_0001",
    "vcpi_0002": "vcpi_0002",
}
OP3_PATH = "op3/op3_standardized_processed.h5ad"


def _resolve(rel: str) -> Path:
    path = SOURCE_ROOT / rel
    if path.is_dir():
        files = sorted(f for f in os.listdir(path) if f.endswith(".h5ad"))
        if len(files) != 1:
            raise RuntimeError(f"expected exactly one h5ad in {path}, found {files}")
        path = path / files[0]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def canonical(gene: str) -> str:
    """Strip an Ensembl version suffix. Matches `data.vocabulary.canonical_ensembl_id`."""
    gene = str(gene)
    return gene.split(".", 1)[0] if gene.startswith("ENSG") else gene


def _read_obs(path: Path) -> pd.DataFrame:
    import anndata as ad

    handle = ad.read_h5ad(path, backed="r")
    try:
        return handle.obs.copy()
    finally:
        handle.file.close()


def _read_var_names(path: Path) -> np.ndarray:
    import anndata as ad

    handle = ad.read_h5ad(path, backed="r")
    try:
        return np.asarray(handle.var_names).astype(str)
    finally:
        handle.file.close()


def op3_panel() -> tuple[np.ndarray, np.ndarray]:
    """The benchmark's 2,000-gene panel: canonical ids and HGNC symbols, in order."""
    import anndata as ad
    import sys

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from bison_tokenizer.op3_cross_context_oracle import (
        structure_matched_cross_context_split,
        training_variance_panel,
    )

    handle = ad.read_h5ad(_resolve(OP3_PATH))
    obs = handle.obs.copy()
    partition, _ = structure_matched_cross_context_split(obs, seed=2025)
    matrix = handle.X
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    depth = obs["psbulk_counts"].to_numpy(dtype=np.float64)
    columns, _ = training_variance_panel(
        matrix,
        depth,
        np.flatnonzero(partition == "train"),
        handle.var["symbol"].to_numpy(),
        n_genes=OP3_PANEL_GENES,
    )
    ids = np.array([canonical(g) for g in np.asarray(handle.var_names)[columns]])
    symbols = handle.var["symbol"].to_numpy().astype(str)[columns]
    if len(np.unique(ids)) != len(ids) or len(np.unique(symbols)) != len(symbols):
        raise RuntimeError("OP3 panel ids/symbols are not unique")
    return ids, symbols


def _extract_columns(path: Path, columns: np.ndarray, chunk_rows: int = 2048) -> np.ndarray:
    """Read `columns` out of a sparse h5ad X without materialising the full matrix.

    Tahoe alone is 1.5e9 non-zeros; densifying it would need ~16 GB. CSR is read
    in row blocks off the indptr, CSC by pulling only the requested columns.
    """
    with h5py.File(path, "r") as handle:
        group = handle["X"]
        encoding = group.attrs["encoding-type"]
        shape = tuple(int(v) for v in group.attrs["shape"])
        indptr = group["indptr"][:]
        data_set, index_set = group["data"], group["indices"]

        if encoding == "csr_matrix":
            out = np.zeros((shape[0], len(columns)), dtype=np.float32)
            keep = np.full(shape[1], -1, dtype=np.int64)
            keep[columns] = np.arange(len(columns))
            for start in range(0, shape[0], chunk_rows):
                stop = min(start + chunk_rows, shape[0])
                lo, hi = int(indptr[start]), int(indptr[stop])
                if hi == lo:
                    continue
                values = np.asarray(data_set[lo:hi], dtype=np.float32)
                indices = np.asarray(index_set[lo:hi])
                mapped = keep[indices]
                selected = mapped >= 0
                if not selected.any():
                    continue
                rows = np.repeat(
                    np.arange(start, stop), np.diff(indptr[start : stop + 1]).astype(np.int64)
                )
                out[rows[selected], mapped[selected]] = values[selected]
            return out

        if encoding == "csc_matrix":
            out = np.zeros((shape[0], len(columns)), dtype=np.float32)
            for position, column in enumerate(columns):
                lo, hi = int(indptr[column]), int(indptr[column + 1])
                if hi == lo:
                    continue
                out[np.asarray(index_set[lo:hi]), position] = np.asarray(
                    data_set[lo:hi], dtype=np.float32
                )
            return out

        raise RuntimeError(f"unsupported X encoding {encoding!r} in {path}")


def normalized(counts: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """log1p(counts * 1e4 / depth), float64 intermediate.

    Byte-for-byte the transform in `op3_oracle_cell_eval.depth_normlog`, which is
    what the published OP3 baselines were scored against.
    """
    counts = np.maximum(np.asarray(counts, dtype=np.float64), 0.0)
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 1 or depth.size != counts.shape[0]:
        raise ValueError("depth must contain one value per profile")
    return np.log1p(counts * (NORMALIZATION_DEPTH / depth)[:, None]).astype(np.float32)


@dataclass
class Panel:
    name: str
    values: np.ndarray  # (rows, observed) normalized expression
    vocab_index: np.ndarray  # (observed,) position in the shared 2,000-gene vocabulary
    context: np.ndarray  # (rows,) integer context id, local to the panel
    context_names: list[str]
    is_control: np.ndarray  # (rows,) bool
    baseline: np.ndarray  # (contexts, observed) mean control profile per context

    @property
    def n_rows(self) -> int:
        return self.values.shape[0]


def prepare_panel(name: str, relative: str, vocab: np.ndarray) -> Panel:
    path = _resolve(relative)
    obs = _read_obs(path)
    genes = np.array([canonical(g) for g in _read_var_names(path)])

    position = {gene: index for index, gene in enumerate(genes)}
    vocab_index, columns = [], []
    for index, gene in enumerate(vocab):
        column = position.get(gene)
        if column is not None:
            vocab_index.append(index)
            columns.append(column)
    vocab_index = np.asarray(vocab_index, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    if len(columns) == 0:
        raise RuntimeError(f"panel {name} shares no genes with the OP3 panel")

    counts = _extract_columns(path, columns)
    depth = obs["psbulk_counts"].to_numpy(dtype=np.float64)
    if not np.all(depth > 0):
        raise RuntimeError(f"panel {name} has non-positive psbulk_counts")
    values = normalized(counts, depth)

    context_labels = obs["cell_type"].astype(str).to_numpy()
    context_names = sorted(set(context_labels))
    lookup = {label: index for index, label in enumerate(context_names)}
    context = np.array([lookup[label] for label in context_labels], dtype=np.int64)
    is_control = obs["is_control"].astype(str).str.lower().eq("true").to_numpy()

    baseline = np.zeros((len(context_names), values.shape[1]), dtype=np.float32)
    for index in range(len(context_names)):
        mask = (context == index) & is_control
        if not mask.any():
            raise RuntimeError(f"panel {name} context {context_names[index]} has no control")
        baseline[index] = values[mask].mean(axis=0)

    return Panel(
        name=name,
        values=values,
        vocab_index=vocab_index,
        context=context,
        context_names=context_names,
        is_control=is_control,
        baseline=baseline,
    )


def save_panel(panel: Panel, root: Path) -> dict:
    directory = root / panel.name
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "values.npy", panel.values)
    np.save(directory / "vocab_index.npy", panel.vocab_index)
    np.save(directory / "context.npy", panel.context)
    np.save(directory / "is_control.npy", panel.is_control)
    np.save(directory / "baseline.npy", panel.baseline)
    summary = {
        "name": panel.name,
        "rows": int(panel.n_rows),
        "observed_genes": int(len(panel.vocab_index)),
        "coverage_of_op3_panel": float(len(panel.vocab_index) / OP3_PANEL_GENES),
        "contexts": len(panel.context_names),
        "context_names": panel.context_names,
        "control_rows": int(panel.is_control.sum()),
        "treated_rows": int((~panel.is_control).sum()),
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_panel(name: str, root: Path = PREPARED_ROOT) -> Panel:
    directory = root / name
    summary = json.loads((directory / "summary.json").read_text())
    return Panel(
        name=name,
        values=np.load(directory / "values.npy"),
        vocab_index=np.load(directory / "vocab_index.npy"),
        context=np.load(directory / "context.npy"),
        context_names=summary["context_names"],
        is_control=np.load(directory / "is_control.npy"),
        baseline=np.load(directory / "baseline.npy"),
    )


def prepare_op3(vocab: np.ndarray, root: Path) -> dict:
    """OP3 in the shared space, with the benchmark's seed-2025 split attached.

    Kept in its own directory and never returned by `load_training_panels`, so a
    training run cannot pick it up by accident.
    """
    import sys

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from bison_tokenizer.op3_cross_context_oracle import structure_matched_cross_context_split

    path = _resolve(OP3_PATH)
    obs = _read_obs(path)
    partition, report = structure_matched_cross_context_split(obs, seed=2025)
    panel = prepare_panel("op3", OP3_PATH, vocab)
    if len(panel.vocab_index) != OP3_PANEL_GENES:
        raise RuntimeError(
            f"OP3 must observe its own panel in full, got {len(panel.vocab_index)}"
        )

    directory = root / "op3"
    summary = save_panel(panel, root)
    np.save(directory / "partition.npy", partition.astype(str))
    (directory / "split_report.json").write_text(
        json.dumps(
            {
                "algorithm": report["algorithm"],
                "seed": report["seed"],
                "partitions": report["partitions"],
            },
            indent=2,
        )
    )
    obs.to_parquet(directory / "obs.parquet")
    summary["partitions"] = report["partitions"]
    return summary


def load_training_panels(root: Path = PREPARED_ROOT, names: list[str] | None = None) -> list[Panel]:
    selected = names if names is not None else sorted(TRAINING_PANELS)
    if "op3" in selected:
        raise RuntimeError("op3 is the held-out panel and cannot be a training panel")
    return [load_panel(name, root) for name in selected]


def main() -> None:
    PREPARED_ROOT.mkdir(parents=True, exist_ok=True)
    ids, symbols = op3_panel()
    np.save(PREPARED_ROOT / "vocab_ensembl.npy", ids)
    np.save(PREPARED_ROOT / "vocab_symbol.npy", symbols)
    print(f"shared vocabulary: {len(ids)} genes (OP3 benchmark panel)")

    summaries = {}
    for name, relative in sorted(TRAINING_PANELS.items()):
        panel = prepare_panel(name, relative, ids)
        summaries[name] = save_panel(panel, PREPARED_ROOT)
        print(
            f"{name:10} rows={summaries[name]['rows']:7d} "
            f"genes={summaries[name]['observed_genes']:5d}/{OP3_PANEL_GENES} "
            f"contexts={summaries[name]['contexts']:3d} "
            f"controls={summaries[name]['control_rows']:6d}"
        )
    summaries["op3"] = prepare_op3(ids, PREPARED_ROOT)
    print(f"op3 (held out) rows={summaries['op3']['rows']} {summaries['op3']['partitions']}")

    (PREPARED_ROOT / "summary.json").write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
