"""Export the adaptive-EB tokenizer's HVG and measured-full token languages.

The tokenizer is trained with both views, but the downstream DLM has one
canonical target: the 128-token measured-full code.  This exporter keeps both
views explicit and binds every array to its ordered gene axis, EB reference and
tokenizer checkpoint.  No panel/dataset id is emitted as a model input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.multi_ae.prepare_v3 import PREPARED_ROOT  # noqa: E402
from scripts.multi_ae.splits import PANEL_OF  # noqa: E402
from scripts.multi_ae.tokenize_v3 import load_tokenizer  # noqa: E402
from bison.data.reference import load_assets  # noqa: E402


DEFAULT_REFERENCE_ROOT = PROJECT_ROOT / "artifacts/tokenizer_dlm_v2/reference"
VIEWS = ("hvg", "full")


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def file_sha256(path: Path, block: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_seed(seed: int, dataset: str, purpose: str) -> int:
    payload = f"adaptive_eb_discrete|{seed}|{dataset}|{purpose}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def deterministic_reference_local(
    genes: int, count: int, *, seed: int, dataset: str
) -> np.ndarray:
    take = min(int(count), int(genes))
    if take < 1:
        raise ValueError("reference view must contain at least one gene")
    if take == genes:
        return np.arange(genes, dtype=np.int64)
    rng = np.random.default_rng(dataset_seed(seed, dataset, "reference_view"))
    return np.sort(rng.choice(genes, size=take, replace=False)).astype(np.int64)


def entropy_bits(counts: np.ndarray) -> float:
    values = np.asarray(counts, dtype=np.float64)
    total = float(values.sum())
    if total <= 0:
        return 0.0
    probability = values[values > 0] / total
    return float(-(probability * np.log2(probability)).sum())


class Verification:
    def __init__(self) -> None:
        self.elements = 0
        self.squared_error = 0.0
        self.real_sum = 0.0
        self.real_square = 0.0
        self.predicted_sum = 0.0
        self.predicted_square = 0.0
        self.correlations: list[float] = []

    def update(self, truth: np.ndarray, predicted: np.ndarray) -> None:
        real = np.asarray(truth, dtype=np.float64)
        fake = np.asarray(predicted, dtype=np.float64)
        self.elements += int(real.size)
        self.squared_error += float(np.square(fake - real).sum())
        self.real_sum += float(real.sum())
        self.real_square += float(np.square(real).sum())
        self.predicted_sum += float(fake.sum())
        self.predicted_square += float(np.square(fake).sum())
        centered_real = real - real.mean(axis=1, keepdims=True)
        centered_fake = fake - fake.mean(axis=1, keepdims=True)
        denominator = np.linalg.norm(centered_real, axis=1) * np.linalg.norm(
            centered_fake, axis=1
        )
        valid = denominator > 0
        if valid.any():
            correlation = np.sum(centered_real * centered_fake, axis=1)[valid] / denominator[valid]
            self.correlations.extend(correlation.tolist())

    def summary(self) -> dict[str, float | int]:
        if not self.elements:
            return {"rows": 0, "mse": float("nan"), "pearson_delta": float("nan")}
        real_variance = self.real_square / self.elements - (
            self.real_sum / self.elements
        ) ** 2
        predicted_variance = self.predicted_square / self.elements - (
            self.predicted_sum / self.elements
        ) ** 2
        return {
            "elements": self.elements,
            "mse": self.squared_error / self.elements,
            "pearson_delta": float(np.mean(self.correlations)),
            "delta_shrinkage": float(
                np.sqrt(max(predicted_variance, 0.0) / max(real_variance, 1e-12))
            ),
        }


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--datasets", default=",".join(PANEL_OF))
    parser.add_argument("--views", default="hvg,full")
    parser.add_argument("--canonical-view", choices=VIEWS, default="full")
    parser.add_argument("--prepared-root", type=Path, default=PREPARED_ROOT)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--reference-genes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--batch-cap", type=int, default=64)
    parser.add_argument("--token-budget", type=int, default=420_000)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse()
    views = tuple(name.strip() for name in args.views.split(",") if name.strip())
    if not views or any(name not in VIEWS for name in views) or len(set(views)) != len(views):
        raise ValueError(f"views must be a unique subset of {VIEWS}, got {views}")
    if args.canonical_view not in views:
        raise ValueError("canonical view must be one of the exported views")
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output_root}")
    args.output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, _, run = load_tokenizer(args.run_root, device)
    if run.get("reference", {}).get("mode") != "eb":
        raise RuntimeError("adaptive exporter requires an EB-reference tokenizer")
    if isinstance(model, torch.nn.Module) and hasattr(model, "panel_embed"):
        raise RuntimeError("adaptive exporter refuses a tokenizer with a panel embedding")
    if int(model.n_slots) != 128:
        raise RuntimeError(f"expected 128 tokenizer slots, found {model.n_slots}")
    levels = list(model.quantizer.levels) if model.quantizer is not None else None
    if levels != [8, 8, 8, 6, 5]:
        raise RuntimeError(f"expected production FSQ levels, found {levels}")

    checkpoint = args.run_root / "checkpoint.pt"
    summary = {
        "version": 1,
        "system": "adaptive_eb_discrete_dual_view_tokens",
        "run": str(args.run_root),
        "tokenizer_checkpoint_sha256": file_sha256(checkpoint),
        "reference_root": str(args.reference_root),
        "canonical_view": args.canonical_view,
        "views": list(views),
        "slots": int(model.n_slots),
        "levels": levels,
        "seed": args.seed,
        "datasets": {},
    }
    started = time.time()
    for dataset in [name.strip() for name in args.datasets.split(",") if name.strip()]:
        panel = PANEL_OF[dataset]
        directory = args.prepared_root / panel
        values = np.load(directory / "values.npy", mmap_mode="r")
        gene_ids = np.load(directory / "vocab_index.npy").astype(np.int64)
        context = np.load(directory / "context.npy").astype(np.int64)
        partition = np.load(directory / "partition.npy", allow_pickle=True)
        is_control = np.load(directory / "is_control.npy").astype(bool)
        assets = load_assets(args.reference_root / panel)
        expected_reference = run["reference"]["panels"][panel]["reference_sha256"]
        if assets.manifest["reference_sha256"] != expected_reference:
            raise RuntimeError(f"{dataset}: tokenizer and exporter EB references differ")
        if values.shape != (len(partition), len(gene_ids)) or assets.genes != len(gene_ids):
            raise RuntimeError(f"{dataset}: values/gene/reference axes do not align")
        context_count = np.bincount(
            context[(partition == "train") & is_control],
            minlength=len(assets.context_mean),
        ).astype(np.int64)
        scale = float(run["panel_scaling"]["factors"][panel])

        benchmark = np.load(args.prepared_root / f"{dataset}_benchmark_vocab_index.npy")
        position = {int(gene): index for index, gene in enumerate(gene_ids)}
        missing = [int(gene) for gene in benchmark if int(gene) not in position]
        if missing:
            raise RuntimeError(f"{dataset}: {len(missing)} benchmark genes are unobserved")
        local_by_view = {
            "hvg": np.asarray([position[int(gene)] for gene in benchmark], dtype=np.int64),
            "full": np.arange(len(gene_ids), dtype=np.int64),
        }
        reference_local = deterministic_reference_local(
            len(gene_ids), args.reference_genes, seed=args.seed, dataset=dataset
        )
        reference_path = args.output_root / f"{dataset}_reference_local.npy"
        np.save(reference_path, reference_local)
        dataset_summary = {
            "panel": panel,
            "rows": int(len(values)),
            "split": {
                name: int(np.sum(partition == name)) for name in ("train", "val", "test")
            },
            "controls": int(is_control.sum()),
            "reference_sha256": assets.manifest["reference_sha256"],
            "reference_local": str(reference_path),
            "reference_local_sha256": array_sha256(reference_local),
            "views": {},
        }
        for view in views:
            local = local_by_view[view]
            selected_gene_ids = gene_ids[local]
            tokens_path = args.output_root / f"{dataset}_{view}_tokens.npy"
            gene_ids_path = args.output_root / f"{dataset}_{view}_gene_ids.npy"
            local_path = args.output_root / f"{dataset}_{view}_local.npy"
            np.save(gene_ids_path, selected_gene_ids)
            np.save(local_path, local)
            tokens = np.lib.format.open_memmap(
                tokens_path,
                mode="w+",
                dtype=np.int32,
                shape=(len(values), int(model.n_slots)),
            )
            codebook = int(model.quantizer.codebook_size)
            marginal = np.zeros(codebook, dtype=np.int64)
            per_slot = np.zeros((int(model.n_slots), codebook), dtype=np.int64)
            verification = Verification()
            block = max(1, min(args.batch_cap, args.token_budget // max(len(local), 1)))
            gene_tensor = torch.from_numpy(selected_gene_ids).to(device)
            for start in range(0, len(values), block):
                rows = np.arange(start, min(start + block, len(values)), dtype=np.int64)
                reference = assets.rows_training_reference(
                    values,
                    rows,
                    context,
                    is_control,
                    columns=local,
                    context_control_count=context_count,
                    mode="eb",
                )
                truth = np.asarray(values[rows][:, local], dtype=np.float32)
                residual = (truth - reference) * scale
                residual_tensor = torch.from_numpy(residual).to(device)
                with torch.no_grad(), torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    code = model.encode(gene_tensor, residual_tensor)
                token_ids = model.quantizer.indices(code.float())
                ids = token_ids.cpu().numpy().astype(np.int32, copy=False)
                tokens[rows] = ids
                marginal += np.bincount(ids.reshape(-1), minlength=codebook)
                for slot in range(int(model.n_slots)):
                    per_slot[slot] += np.bincount(ids[:, slot], minlength=codebook)

                verify = (partition[rows] == args.verify_split) & (~is_control[rows])
                if args.verify and verify.any():
                    verify_tensor = torch.from_numpy(verify).to(device)
                    with torch.no_grad(), torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=device.type == "cuda",
                    ):
                        decoded = model.decode(
                            model.quantizer.from_indices(token_ids[verify_tensor]).float(),
                            gene_tensor,
                        )
                    verification.update(
                        truth[verify] - reference[verify],
                        decoded.float().cpu().numpy() / scale,
                    )
            tokens.flush()
            per_slot_entropy = np.asarray([entropy_bits(row) for row in per_slot])
            entry = {
                "tokens": str(tokens_path),
                "gene_ids": str(gene_ids_path),
                "local": str(local_path),
                "genes": int(len(local)),
                "gene_axis_sha256": array_sha256(selected_gene_ids),
                "codes_used": int(np.count_nonzero(marginal)),
                "marginal_entropy_bits": entropy_bits(marginal),
                "per_slot_entropy_bits_mean": float(per_slot_entropy.mean()),
                "per_slot_entropy_bits_min": float(per_slot_entropy.min()),
                "block": int(block),
            }
            if args.verify:
                entry["verify"] = {
                    "split": args.verify_split,
                    **verification.summary(),
                }
            dataset_summary["views"][view] = entry
            del tokens
            print(f"{dataset:22} {view:4} {json.dumps(entry)}", flush=True)
        summary["datasets"][dataset] = dataset_summary
        del values

    summary["wall_seconds"] = round(time.time() - started, 2)
    (args.output_root / "tokens_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"written: {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
