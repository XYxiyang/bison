"""Prepare the shared gene table from the benchmark campaign's own evaluated panels.

Vocabulary rule:

    GENCODE v50 protein_coding
      UNION  the evaluated gene panel of every dataset in
             `results/all_datasets_evaluated_genes.tsv`
      AND    restricted to genes at least one panel measures

This replaces the previous rule (`protein_coding UNION per-panel top-2000
variance`, 20,701 genes). The panels are no longer recomputed here: they are the
lists the benchmark campaign scores on, delivered as gene symbols, resolved to
Ensembl through each dataset's own `var["symbol"]` column -- the same mapping the
campaign indexes by. All 13,956 symbol rows resolve; none fall back to a GENCODE
name lookup.

Deliberately split-free. Nothing here reads or reconstructs a train/test
assignment; splits arrive separately. The per-context control baseline is
computed from every control row in the panel, which equals the train-control
baseline under both benchmark protocols in use (all measured controls are
training-only there) -- if a future split says otherwise, recompute it from the
stored `context` / `is_control` arrays.

L1000 is prepared too, with its own value transform. It is quantile-normalised
inferred log2 expression bounded to [0, 15] with no zeros and no counts at all
(`psbulk_counts` is the sentinel -666), so the log1p-CP10k transform does not
apply and the matrix is used verbatim. That is sound here because the model only
ever sees `x - control_baseline(context)`, never the absolute scale, and
`--standardize` rescales each panel by its own control-residual sd. Measured
treated/control sd ratio after control subtraction: 1.07 and 1.44 for the two
L1000 panels against 1.15-1.24 for the counts panels.
"""

from __future__ import annotations

import collections
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panels import (  # noqa: E402
    OP3_PATH,
    PROJECT_ROOT,
    TRAINING_PANELS,
    _extract_columns,
    _read_obs,
    _read_var_names,
    _resolve,
    canonical,
)
from union_panels import normalized_chunked  # noqa: E402

PREPARED_ROOT = PROJECT_ROOT / "artifacts" / "multi_panel_union_v3" / "prepared"
GENCODE_GTF = PROJECT_ROOT / "resources" / "gencode.v50.annotation.gtf.gz"
EVALUATED = PROJECT_ROOT / "results" / "all_datasets_evaluated_genes.tsv"
GTF_ATTRIBUTE = re.compile(r'(\w+) "([^"]+)"')

# The TSV names novartis by its batch; the repository directory does not.
DATASET_ALIAS = {"novartis_batch_2500": "novartis"}
# Every dataset whose evaluated panel joins the vocabulary, mapped to its source.
ALL_PANELS = {
    **TRAINING_PANELS,
    "op3": OP3_PATH,
    "l1000_phase1": "l1000_phase1",
    "l1000_phase2": "l1000_phase2",
}
# Panels whose expression is prepared for training, and the value transform each
# one needs.
#
#   counts  -- raw UMI counts; log1p(counts * 1e4 / psbulk_counts)
#   level3  -- L1000 Level-3: quantile-normalised inferred log2 expression, already
#              in a log space bounded to [0, 15] with no zeros, and with no counts
#              at all (`psbulk_counts` is the sentinel -666). Used verbatim.
#
# The model only ever sees `x - control_baseline(context)` and never the absolute
# scale, and `--standardize` rescales each panel by its own control-residual sd,
# so the two transforms land in a commensurate space. Measured: after control
# subtraction the treated/control sd ratio is 1.07 (l1000_phase1) and 1.44
# (l1000_phase2) against 1.15-1.24 for the counts panels.
COUNT_PANELS = {**TRAINING_PANELS, "op3": OP3_PATH}
LEVEL3_PANELS = {"l1000_phase1": "l1000_phase1", "l1000_phase2": "l1000_phase2"}
PREPARED_PANELS = {**COUNT_PANELS, **LEVEL3_PANELS}


def gencode() -> tuple[dict[str, str], set[str]]:
    biotype: dict[str, str] = {}
    with gzip.open(GENCODE_GTF, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attributes = dict(GTF_ATTRIBUTE.findall(fields[8]))
            biotype[canonical(attributes["gene_id"])] = attributes.get("gene_type", "unknown")
    return biotype, {g for g, t in biotype.items() if t == "protein_coding"}


def panel_symbol_map(relative: str) -> tuple[dict[str, set[str]], np.ndarray]:
    """symbol -> {ensembl}, using the panel's own var table."""
    import anndata as ad

    handle = ad.read_h5ad(_resolve(relative), backed="r")
    try:
        ensembl = np.array([canonical(g) for g in handle.var_names])
        symbols = handle.var["symbol"].astype(str).to_numpy()
    finally:
        handle.file.close()
    mapping: dict[str, set[str]] = collections.defaultdict(set)
    for gene, symbol in zip(ensembl, symbols):
        if symbol and symbol != "nan":
            mapping[symbol].add(gene)
    return mapping, ensembl


def build(only: set[str] | None = None) -> dict:
    """`only` restricts which panels get their expression extracted.

    The vocabulary and the benchmark index files are always rebuilt -- they are
    cheap and must stay consistent -- and are asserted unchanged when a previous
    build exists, so adding a panel cannot silently move the gene table under
    models that were trained against it.
    """
    PREPARED_ROOT.mkdir(parents=True, exist_ok=True)
    previous = None
    if (PREPARED_ROOT / "vocab_ensembl.npy").is_file():
        previous = np.load(PREPARED_ROOT / "vocab_ensembl.npy", allow_pickle=True)
    biotype, coding = gencode()
    print(f"GENCODE v50: {len(biotype):,} genes, {len(coding):,} protein_coding", flush=True)

    maps, observed = {}, set()
    for name, relative in ALL_PANELS.items():
        maps[name], ensembl = panel_symbol_map(relative)
        observed |= set(ensembl)

    frame = pd.read_csv(EVALUATED, sep="\t")
    evaluated: set[str] = set()
    benchmark_symbols: dict[str, list[str]] = {}
    unresolved: dict[str, list[str]] = {}
    for dataset, block in frame.groupby("dataset"):
        key = DATASET_ALIAS.get(dataset, dataset)
        ordered = block.sort_values("feature_index_0based")["gene"].astype(str).tolist()
        benchmark_symbols[dataset] = ordered
        missing = [s for s in ordered if s not in maps[key]]
        if missing:
            unresolved[dataset] = missing
        for symbol in ordered:
            evaluated |= maps[key].get(symbol, set())
    if unresolved:
        raise RuntimeError(f"unresolved evaluated symbols: {unresolved}")

    vocabulary = np.array(sorted((coding | evaluated) & observed))
    if previous is not None and not np.array_equal(previous, vocabulary):
        raise RuntimeError(
            f"vocabulary changed: {len(previous)} -> {len(vocabulary)} genes. Existing "
            "prepared panels and every model trained on them index into the old table."
        )
    kinds = np.array([biotype.get(g, "unknown") for g in vocabulary])
    np.save(PREPARED_ROOT / "vocab_ensembl.npy", vocabulary)
    np.save(PREPARED_ROOT / "vocab_biotype.npy", kinds)
    lookup = {gene: index for index, gene in enumerate(vocabulary)}
    print(
        f"vocabulary: {len(vocabulary):,} "
        f"({int((kinds == 'protein_coding').sum()):,} protein_coding, "
        f"{int((kinds != 'protein_coding').sum()):,} other)",
        flush=True,
    )

    panel_summary = {}
    for dataset, ordered in benchmark_symbols.items():
        key = DATASET_ALIAS.get(dataset, dataset)
        # One symbol can resolve to several ids; keep benchmark order and drop
        # only what the vocabulary does not contain.
        ids, symbols = [], []
        for symbol in ordered:
            for gene in sorted(maps[key][symbol]):
                if gene in lookup:
                    ids.append(lookup[gene])
                    symbols.append(symbol)
        np.save(PREPARED_ROOT / f"{dataset}_benchmark_vocab_index.npy", np.array(ids, dtype=np.int64))
        np.save(PREPARED_ROOT / f"{dataset}_benchmark_symbol.npy", np.array(symbols))
        np.save(
            PREPARED_ROOT / f"{dataset}_benchmark_ensembl.npy",
            vocabulary[np.array(ids, dtype=np.int64)],
        )
        panel_summary[dataset] = {"symbols": len(ordered), "vocabulary_indices": len(ids)}
        print(f"  benchmark panel {dataset:22} {len(ordered):5d} symbols -> {len(ids):5d} indices", flush=True)

    summary = {
        "rule": (
            "gencode_v50_protein_coding UNION evaluated_gene_panels"
            "(results/all_datasets_evaluated_genes.tsv), observed only"
        ),
        "vocabulary_genes": int(len(vocabulary)),
        "protein_coding": int((kinds == "protein_coding").sum()),
        "other_biotype": int((kinds != "protein_coding").sum()),
        "evaluated_union": int(len(evaluated)),
        "benchmark_panels": panel_summary,
        "non_coding_biotypes": dict(
            collections.Counter(kinds[kinds != "protein_coding"]).most_common()
        ),
        "split": "not prepared here; splits are supplied separately",
        "value_transforms": {
            "counts_panels": sorted(COUNT_PANELS),
            "level3_panels": sorted(LEVEL3_PANELS),
        },
    }

    for name, relative in sorted(PREPARED_PANELS.items()):
        if only is not None and name not in only:
            existing = PREPARED_ROOT / name / "summary.json"
            if existing.is_file():
                summary.setdefault("panels", {})[name] = json.loads(existing.read_text())
            continue
        path = _resolve(relative)
        obs = _read_obs(path)
        genes = np.array([canonical(g) for g in _read_var_names(path)])
        position = {gene: index for index, gene in enumerate(genes)}
        pairs = [(lookup[g], position[g]) for g in vocabulary if g in position]
        vocab_index = np.array([p[0] for p in pairs], dtype=np.int64)
        columns = np.array([p[1] for p in pairs], dtype=np.int64)

        raw = _extract_columns(path, columns)
        if name in LEVEL3_PANELS:
            # Already log-space; no depth exists to normalise by.
            if not np.all(obs["psbulk_counts"].to_numpy(dtype=np.float64) < 0):
                raise RuntimeError(f"panel {name} has real psbulk_counts; is it really Level-3?")
            values = raw
        else:
            depth = obs["psbulk_counts"].to_numpy(dtype=np.float64)
            if not np.all(depth > 0):
                raise RuntimeError(f"panel {name} has non-positive psbulk_counts")
            values = normalized_chunked(raw, depth)
            del raw

        labels = obs["cell_type"].astype(str).to_numpy()
        context_names = sorted(set(labels))
        index_of = {label: i for i, label in enumerate(context_names)}
        context = np.array([index_of[label] for label in labels], dtype=np.int64)
        is_control = obs["is_control"].astype(str).str.lower().eq("true").to_numpy()

        baseline = np.zeros((len(context_names), values.shape[1]), dtype=np.float32)
        for i in range(len(context_names)):
            mask = (context == i) & is_control
            if not mask.any():
                raise RuntimeError(f"panel {name} context {context_names[i]} has no control")
            baseline[i] = values[mask].mean(axis=0)

        directory = PREPARED_ROOT / name
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "values.npy", values.astype(np.float16))
        np.save(directory / "vocab_index.npy", vocab_index)
        np.save(directory / "context.npy", context)
        np.save(directory / "is_control.npy", is_control)
        np.save(directory / "baseline.npy", baseline)
        obs.to_parquet(directory / "obs.parquet")
        entry = {
            "name": name,
            "transform": "level3_identity" if name in LEVEL3_PANELS else "log1p_cp10k",
            "rows": int(values.shape[0]),
            "observed_genes": int(values.shape[1]),
            "contexts": len(context_names),
            "context_names": context_names,
            "control_rows": int(is_control.sum()),
            "treated_rows": int((~is_control).sum()),
        }
        (directory / "summary.json").write_text(json.dumps(entry, indent=2))
        summary.setdefault("panels", {})[name] = entry
        print(
            f"{name:10} rows={entry['rows']:7,} genes={entry['observed_genes']:6,}/{len(vocabulary):,} "
            f"contexts={entry['contexts']:3d} controls={entry['control_rows']:6,}",
            flush=True,
        )
        del values

    (PREPARED_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--panels",
        default=None,
        help="comma-separated panels to extract; others keep their existing files",
    )
    arguments = parser.parse_args()
    build({p for p in arguments.panels.split(",") if p.strip()} if arguments.panels else None)
