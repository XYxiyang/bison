"""Union-vocabulary preparation: every panel is a partial observation of one gene table.

The shared vocabulary is

    GENCODE v50 protein_coding  UNION  each panel's top-2,000 variance genes

restricted to genes at least one panel measures. OP3's contribution is computed
on its train partition only -- the same rows the benchmark uses to pick its own
2,000-gene panel -- so nothing about the held-out split enters the vocabulary.

Why not protein_coding alone. Measured share of each panel's top-2,000 variance
that is *not* protein_coding: novartis 14.1%, sciplex 11.1%, tahoe 9.4%, vcpi
7.1-8.4%, op3 7.0%. In blood cell types the immunoglobulin and TCR constant
regions rank 2nd, 7th and 9th by variance, so a protein-coding-only table would
drop three of the ten most variable genes in the benchmark panel.

Why not the previous 20,237-gene table. It was `protein_coding UNION OP3's own
177 non-coding genes` -- verified: its non-coding entries are exactly OP3's, to
the gene. That rule is asymmetric, and it showed: OP3 kept 100% of its top-2,000
variance while novartis kept 87.4% and tahoe 91.2%. Under a "one gene table,
panels are partial observations" framing, a lncRNA cannot be a vocabulary member
when OP3 measures it and non-existent when Tahoe does.

The honest justification for the symmetric rule is consistency, not recovered
signal: what the training panels lose splits into real lncRNA (tahoe, sciplex:
EPIC1, NIHCOLE, LINC00511, DLEU1) and ribosomal/mitochondrial processed
pseudogenes (novartis, vcpi: RPS2P46, MTND2P28), which are largely multi-mapping
artefacts. The second group inflates the apparent loss.

A panel simply lacks a vocabulary index for a gene it never measured: no input
token, no decoder query, no loss term. OP3 measures ~5,288 of the table, which is
what makes it a genuine partial observation rather than a relabelling.

Values are stored float16. The table is ~14 GB in float32 and eight concurrent
training arms would not fit; residual magnitudes are ~0.15, where float16 spacing
is ~1e-4, far below the bfloat16 the training loop already uses.
"""

from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panels import (  # noqa: E402
    NORMALIZATION_DEPTH,
    OP3_PANEL_GENES,
    OP3_PATH,
    PROJECT_ROOT,
    TRAINING_PANELS,
    _extract_columns,
    _read_obs,
    _read_var_names,
    _resolve,
    canonical,
    op3_panel,
)

PREPARED_ROOT = PROJECT_ROOT / "artifacts" / "multi_panel_union_v2" / "prepared"
GENCODE_GTF = PROJECT_ROOT / "resources" / "gencode.v50.annotation.gtf.gz"
NORMALIZATION_CHUNK = 4096
HVG_PER_PANEL = 2_000

GTF_ATTRIBUTE = re.compile(r'(\w+) "([^"]+)"')


def gencode_biotypes() -> dict[str, str]:
    """gene id -> biotype, straight from the GENCODE v50 GTF (78,733 entries)."""
    table: dict[str, str] = {}
    with gzip.open(GENCODE_GTF, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attributes = dict(GTF_ATTRIBUTE.findall(fields[8]))
            table[canonical(attributes["gene_id"])] = attributes.get("gene_type", "unknown")
    return table


def panel_variance(name: str, relative: str, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene variance of log1p(counts * 1e4 / depth), streamed off the sparse buffers.

    A zero count contributes exactly zero to the transform, so the sums over
    stored non-zeros are the full sums.
    """
    path = _resolve(relative)
    obs = _read_obs(path)
    genes = np.array([canonical(g) for g in _read_var_names(path)])
    depth = obs["psbulk_counts"].to_numpy(dtype=np.float64)
    with h5py.File(path, "r") as handle:
        group = handle["X"]
        encoding = group.attrs["encoding-type"]
        shape = tuple(int(v) for v in group.attrs["shape"])
        indptr = group["indptr"][:]
        data_set, index_set = group["data"], group["indices"]
        scale = NORMALIZATION_DEPTH / depth
        keep_row = np.ones(shape[0], dtype=bool)
        if rows is not None:
            keep_row[:] = False
            keep_row[rows] = True
        total = np.zeros(shape[1], dtype=np.float64)
        total_square = np.zeros(shape[1], dtype=np.float64)
        if encoding == "csr_matrix":
            for start in range(0, shape[0], NORMALIZATION_CHUNK):
                stop = min(start + NORMALIZATION_CHUNK, shape[0])
                lo, hi = int(indptr[start]), int(indptr[stop])
                if hi == lo:
                    continue
                counts = np.asarray(data_set[lo:hi], dtype=np.float64)
                indices = np.asarray(index_set[lo:hi])
                row_of = np.repeat(
                    np.arange(start, stop),
                    np.diff(indptr[start : stop + 1]).astype(np.int64),
                )
                selected = keep_row[row_of]
                if not selected.any():
                    continue
                values = np.log1p(counts[selected] * scale[row_of[selected]])
                np.add.at(total, indices[selected], values)
                np.add.at(total_square, indices[selected], values * values)
        elif encoding == "csc_matrix":
            for column in range(shape[1]):
                lo, hi = int(indptr[column]), int(indptr[column + 1])
                if hi == lo:
                    continue
                row_of = np.asarray(index_set[lo:hi])
                selected = keep_row[row_of]
                if not selected.any():
                    continue
                values = np.log1p(
                    np.asarray(data_set[lo:hi], dtype=np.float64)[selected]
                    * scale[row_of[selected]]
                )
                total[column] = values.sum()
                total_square[column] = (values * values).sum()
        else:
            raise RuntimeError(f"unsupported encoding {encoding!r}")
    n = int(keep_row.sum())
    mean = total / n
    return genes, np.maximum(total_square / n - mean * mean, 0.0)


def normalized_chunked(counts: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """log1p(counts * 1e4 / depth) with a float64 intermediate, in row blocks.

    Same transform as `panels.normalized`; chunked because a single float64
    intermediate over Tahoe's 67,018 x 20,004 block is 10.7 GB.
    """
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 1 or depth.size != counts.shape[0]:
        raise ValueError("depth must contain one value per profile")
    out = np.empty(counts.shape, dtype=np.float32)
    scale = NORMALIZATION_DEPTH / depth
    for start in range(0, counts.shape[0], NORMALIZATION_CHUNK):
        stop = min(start + NORMALIZATION_CHUNK, counts.shape[0])
        block = np.maximum(counts[start:stop].astype(np.float64), 0.0)
        out[start:stop] = np.log1p(block * scale[start:stop, None]).astype(np.float32)
    return out


@dataclass
class UnionPanel:
    name: str
    values: np.ndarray  # (rows, observed) float16, normalized expression
    vocab_index: np.ndarray  # (observed,) position in the shared vocabulary
    context: np.ndarray
    context_names: list[str]
    is_control: np.ndarray
    baseline: np.ndarray  # (contexts, observed) float32 mean control profile

    @property
    def n_rows(self) -> int:
        return self.values.shape[0]

    @property
    def n_genes(self) -> int:
        return self.values.shape[1]


def prepare_panel(name: str, relative: str, vocab: np.ndarray) -> UnionPanel:
    path = _resolve(relative)
    obs = _read_obs(path)
    genes = np.array([canonical(g) for g in _read_var_names(path)])

    position = {gene: index for index, gene in enumerate(genes)}
    pairs = [(index, position[gene]) for index, gene in enumerate(vocab) if gene in position]
    if not pairs:
        raise RuntimeError(f"panel {name} shares no genes with the union vocabulary")
    vocab_index = np.array([p[0] for p in pairs], dtype=np.int64)
    columns = np.array([p[1] for p in pairs], dtype=np.int64)

    counts = _extract_columns(path, columns)
    depth = obs["psbulk_counts"].to_numpy(dtype=np.float64)
    if not np.all(depth > 0):
        raise RuntimeError(f"panel {name} has non-positive psbulk_counts")
    values = normalized_chunked(counts, depth)
    del counts

    labels = obs["cell_type"].astype(str).to_numpy()
    context_names = sorted(set(labels))
    lookup = {label: index for index, label in enumerate(context_names)}
    context = np.array([lookup[label] for label in labels], dtype=np.int64)
    is_control = obs["is_control"].astype(str).str.lower().eq("true").to_numpy()

    baseline = np.zeros((len(context_names), values.shape[1]), dtype=np.float32)
    for index in range(len(context_names)):
        mask = (context == index) & is_control
        if not mask.any():
            raise RuntimeError(f"panel {name} context {context_names[index]} has no control")
        baseline[index] = values[mask].mean(axis=0)

    return UnionPanel(
        name=name,
        values=values.astype(np.float16),
        vocab_index=vocab_index,
        context=context,
        context_names=context_names,
        is_control=is_control,
        baseline=baseline,
    )


def save_panel(panel: UnionPanel, root: Path) -> dict:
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
        "observed_genes": int(panel.n_genes),
        "contexts": len(panel.context_names),
        "context_names": panel.context_names,
        "control_rows": int(panel.is_control.sum()),
        "treated_rows": int((~panel.is_control).sum()),
    }
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_panel(name: str, root: Path = PREPARED_ROOT) -> UnionPanel:
    directory = root / name
    summary = json.loads((directory / "summary.json").read_text())
    return UnionPanel(
        name=name,
        values=np.load(directory / "values.npy"),
        vocab_index=np.load(directory / "vocab_index.npy"),
        context=np.load(directory / "context.npy"),
        context_names=summary["context_names"],
        is_control=np.load(directory / "is_control.npy"),
        baseline=np.load(directory / "baseline.npy"),
    )


def load_training_panels(root: Path = PREPARED_ROOT, names: list[str] | None = None):
    selected = names if names is not None else sorted(TRAINING_PANELS)
    if "op3" in selected:
        raise RuntimeError("op3 is the held-out panel and cannot be a training panel")
    return [load_panel(name, root) for name in selected]


def build_vocabulary() -> tuple[np.ndarray, np.ndarray, dict]:
    """protein_coding UNION per-panel top-2,000 variance, over observed genes only."""
    import sys as _sys

    _sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from bison_tokenizer.op3_cross_context_oracle import (
        structure_matched_cross_context_split,
    )

    biotype = gencode_biotypes()
    coding = {gene for gene, kind in biotype.items() if kind == "protein_coding"}
    print(f"GENCODE v50: {len(biotype)} genes, {len(coding)} protein_coding", flush=True)

    observed: set[str] = set()
    hvg: set[str] = set()
    detail = {}
    for name, relative in sorted(list(TRAINING_PANELS.items()) + [("op3", OP3_PATH)]):
        rows = None
        if name == "op3":
            partition, _ = structure_matched_cross_context_split(
                _read_obs(_resolve(OP3_PATH)), seed=2025
            )
            rows = np.flatnonzero(partition == "train")
        genes, variance = panel_variance(name, relative, rows)
        observed |= set(genes)
        top = set(genes[np.argsort(-variance)[:HVG_PER_PANEL]])
        hvg |= top
        detail[name] = {
            "genes": int(len(genes)),
            "rows_used_for_variance": int(len(rows)) if rows is not None else "all",
            "top_hvg_non_coding": int(sum(1 for g in top if g not in coding)),
        }
        print(
            f"  {name:10} {len(genes):6d} genes, top-{HVG_PER_PANEL} has "
            f"{detail[name]['top_hvg_non_coding']:4d} non-coding",
            flush=True,
        )

    vocab = sorted((coding | hvg) & observed)
    kinds = np.array([biotype.get(g, "unknown") for g in vocab])
    summary = {
        "rule": "gencode_v50_protein_coding UNION per_panel_top{}_variance, observed only".format(
            HVG_PER_PANEL
        ),
        "genes": len(vocab),
        "protein_coding": int((kinds == "protein_coding").sum()),
        "non_coding": int((kinds != "protein_coding").sum()),
        "panels": detail,
    }
    return np.array(vocab), kinds, summary


def main() -> None:
    PREPARED_ROOT.mkdir(parents=True, exist_ok=True)
    vocab, kinds, vocabulary_summary = build_vocabulary()
    np.save(PREPARED_ROOT / "vocab_ensembl.npy", vocab)
    np.save(PREPARED_ROOT / "vocab_biotype.npy", kinds)
    print(
        f"vocabulary: {len(vocab)} genes "
        f"({vocabulary_summary['protein_coding']} protein_coding, "
        f"{vocabulary_summary['non_coding']} other)",
        flush=True,
    )

    benchmark_ids, benchmark_symbols = op3_panel()
    lookup = {gene: index for index, gene in enumerate(vocab)}
    missing = [g for g in benchmark_ids if g not in lookup]
    if missing:
        raise RuntimeError(f"{len(missing)} benchmark genes absent from the vocabulary")
    np.save(
        PREPARED_ROOT / "op3_benchmark_vocab_index.npy",
        np.array([lookup[g] for g in benchmark_ids], dtype=np.int64),
    )
    np.save(PREPARED_ROOT / "op3_benchmark_ensembl.npy", benchmark_ids)
    np.save(PREPARED_ROOT / "op3_benchmark_symbol.npy", benchmark_symbols)
    print(f"OP3 benchmark panel: {len(benchmark_ids)} genes, all present", flush=True)

    summaries = {}
    for name, relative in sorted(TRAINING_PANELS.items()):
        panel = prepare_panel(name, relative, vocab)
        summaries[name] = save_panel(panel, PREPARED_ROOT)
        print(
            f"{name:10} rows={summaries[name]['rows']:7d} "
            f"genes={summaries[name]['observed_genes']:6d}/{len(vocab)} "
            f"contexts={summaries[name]['contexts']:3d} "
            f"controls={summaries[name]['control_rows']:6d}",
            flush=True,
        )
        del panel

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from bison_tokenizer.op3_cross_context_oracle import (
        structure_matched_cross_context_split,
    )

    op3 = prepare_panel("op3", OP3_PATH, vocab)
    summaries["op3"] = save_panel(op3, PREPARED_ROOT)
    obs = _read_obs(_resolve(OP3_PATH))
    partition, report = structure_matched_cross_context_split(obs, seed=2025)
    np.save(PREPARED_ROOT / "op3" / "partition.npy", partition.astype(str))
    obs.to_parquet(PREPARED_ROOT / "op3" / "obs.parquet")
    (PREPARED_ROOT / "op3" / "split_report.json").write_text(
        json.dumps(
            {"algorithm": report["algorithm"], "seed": report["seed"],
             "partitions": report["partitions"]},
            indent=2,
        )
    )
    # Where the 2,000 scored genes sit inside OP3's own 5,288 observed columns.
    op3_position = {int(v): i for i, v in enumerate(op3.vocab_index)}
    benchmark_vocab = np.load(PREPARED_ROOT / "op3_benchmark_vocab_index.npy")
    local = np.array([op3_position[int(v)] for v in benchmark_vocab], dtype=np.int64)
    np.save(PREPARED_ROOT / "op3" / "benchmark_local_index.npy", local)
    print(
        f"op3        rows={summaries['op3']['rows']:7d} "
        f"genes={summaries['op3']['observed_genes']:6d}/{len(vocab)} (held out) "
        f"{report['partitions']['test']['treated_rows']} test rows",
        flush=True,
    )
    summaries["op3"]["partitions"] = report["partitions"]
    summaries["vocabulary"] = vocabulary_summary
    (PREPARED_ROOT / "summary.json").write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
