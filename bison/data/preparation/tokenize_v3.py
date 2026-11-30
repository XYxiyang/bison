"""Emit discrete tokens from a trained v3 tokenizer, and decode them back.

This is the interface a downstream sequence model trains on. One expression
profile becomes `--slots` integer token ids drawn from a mixed-radix FSQ
codebook; `x50_nope_std` uses 128 slots over levels [8,8,8,6,5], so the codebook
is 15,360 and a profile costs 128 * log2(15360) / 8 = 222.5 bytes.

Two contracts the caller cannot opt out of, because the tokenizer was trained
under them:

  * **Tokens describe a residual, not a profile.** What is encoded is
    `(values - control_baseline(context)) * panel_scale`. Reconstructing an
    absolute profile therefore needs the context's control baseline back, which
    lives in `baseline.npy` alongside the panel. The model never sees absolute
    expression and cannot produce it alone.
  * **Same gene list in and out.** The gene ids handed to `encode` are the gene
    ids handed to `decode`. Encoding a full profile and slicing the
    reconstruction down to a scored panel measurably degrades it, so a token
    sequence is only meaningful together with the gene list it was made from.

`--panel-scale` defaults to the factor recorded in the run's `run.json`, so
tokens emitted here match the ones the model saw during training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from multipanel import PanelConditionedTokenizer  # noqa: E402
from plate_reference import (  # noqa: E402
    PlateReferenceAssets,
    load_plate_reference,
    references_from_plate,
    residual_from_reference,
    side_from_reference,
)
from prepare_v3 import PREPARED_ROOT  # noqa: E402
from bison.tokenizers.slotfsq import ProgressiveResidualTokenizer, SlotTokenizer  # noqa: E402
from splits import PANEL_OF  # noqa: E402

PANEL_TO_DATASET = {panel: dataset for dataset, panel in PANEL_OF.items()}


def load_tokenizer(run_root: Path, device):
    """Rebuild the model from its checkpoint. Returns (model, arguments, run)."""
    state = torch.load(run_root / "checkpoint.pt", map_location="cpu", weights_only=False)
    args = state["arguments"]
    run = json.loads((run_root / "run.json").read_text())

    def value(key, cast):
        raw = args[key]
        return cast(raw) if not isinstance(raw, str) else cast(raw)

    raw_levels = run.get("levels", args.get("levels"))
    if isinstance(raw_levels, str):
        levels = None if raw_levels.lower() in {"none", ""} else [
            int(part) for part in raw_levels.split(",") if part.strip()
        ]
    else:
        levels = raw_levels
    kwargs = dict(
        n_vocab=int(run["vocabulary_genes"]),
        levels=levels,
        dim=value("dim", int),
        heads=value("heads", int) if "heads" in args else 6,
        encoder_blocks=value("encoder_blocks", int),
        encoder_self_blocks=value("encoder_self_blocks", int),
        decoder_blocks=value("decoder_blocks", int),
        round_codes=not (str(args["no_round"]).lower() == "true"),
        dz=None if str(args["dz"]) in {"None", "none"} else value("dz", int),
    )
    # Recorded by the trainer, so a conditioned checkpoint rebuilds with its side
    # projections instead of failing on unexpected state-dict keys.
    side_channels = int(run.get("reference", {}).get("side_channels", 0) or 0)
    architecture = str(args.get("architecture", "flat"))
    if architecture == "progressive":
        if side_channels:
            raise RuntimeError("progressive tokenizers have no side channel")
        model = ProgressiveResidualTokenizer(
            n_stages=value("stages", int),
            slots_per_stage=value("slots_per_stage", int),
            **kwargs,
        )
    elif str(args.get("panel_embedding", False)).lower() == "true":
        kwargs["n_slots"] = value("slots", int)
        model = PanelConditionedTokenizer(
            n_panels=len(run["panels"]), side_channels=side_channels, **kwargs
        )
    else:
        kwargs["n_slots"] = value("slots", int)
        model = SlotTokenizer(side_channels=side_channels, **kwargs)
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval(), args, run


class PanelView:
    """One dataset's benchmark panel, expressed the way the tokenizer sees it."""

    def __init__(self, panel: str, run: dict, prepared_root: Path):
        self.panel = panel
        self.dataset = PANEL_TO_DATASET[panel]
        directory = prepared_root / panel
        vocab_index = np.load(directory / "vocab_index.npy")
        benchmark = np.load(prepared_root / f"{self.dataset}_benchmark_vocab_index.npy")
        position = {int(v): i for i, v in enumerate(vocab_index)}
        self.local = np.array(
            [position[int(v)] for v in benchmark if int(v) in position], dtype=np.int64
        )
        self.gene_ids = torch.tensor(vocab_index[self.local], dtype=torch.long)
        self.context = np.load(directory / "context.npy")
        self.baseline = np.load(directory / "baseline.npy")[:, self.local]
        self.partition = np.load(directory / "partition.npy", allow_pickle=True)
        self.is_control = np.load(directory / "is_control.npy")
        self.scale = float(run["panel_scaling"]["factors"][panel])
        self.reference_mode = run.get("reference", {}).get("mode", "context")
        expected = run.get("reference", {}).get("panels", {}).get(panel, {}).get(
            "reference_sha256"
        )
        self.plate_reference = (
            load_plate_reference(directory, expected_sha256=expected)
            if self.reference_mode in {"plate", "plate_conditioned"} else None
        )
        self.directory = directory

    def narrowed_reference(self) -> PlateReferenceAssets:
        """The plate reference restricted to this view's benchmark genes."""
        return PlateReferenceAssets(
            row_index=self.plate_reference.row_index,
            baseline=self.plate_reference.baseline[:, self.local],
            control_count=self.plate_reference.control_count,
            context_control_count=self.plate_reference.context_control_count,
            context_baseline=self.plate_reference.context_baseline[:, self.local],
            shrinkage=self.plate_reference.shrinkage,
            manifest=self.plate_reference.manifest,
        )

    def side(self) -> np.ndarray | None:
        """Per-row side channels, or None outside `plate_conditioned` mode.

        Returned for every row of the panel, in prepared row order, so the caller
        can index it exactly like the residual.
        """
        if self.reference_mode != "plate_conditioned":
            return None
        values = np.load(self.directory / "values.npy").astype(np.float32)[:, self.local]
        cache = side_from_reference(
            values, np.arange(len(values)), self.context, self.is_control,
            self.narrowed_reference(), scale=self.scale,
        )
        return cache.gather(np.arange(len(values)))

    def residual(self) -> tuple[np.ndarray, np.ndarray]:
        """(residual, absolute reference) over the benchmark genes, all rows."""
        values = np.load(self.directory / "values.npy").astype(np.float32)[:, self.local]
        if self.reference_mode != "plate":
            # 'plate_conditioned' shares the context residual with the historical
            # arm; its plate information travels through `side()` instead.
            reference = self.baseline[self.context]
            residual = values - reference
        else:
            narrowed = self.narrowed_reference()
            rows = np.arange(len(values))
            residual = residual_from_reference(
                values,
                rows,
                self.context,
                self.is_control,
                self.baseline,
                narrowed,
            )
            reference = references_from_plate(
                values,
                rows,
                self.context,
                self.is_control,
                self.baseline,
                narrowed,
            )
        return residual * self.scale, reference


def panel_kwargs(model, view: PanelView, run: dict) -> dict[str, int]:
    """Resolve the trained panel id, or the reserved UNKNOWN id for a new panel."""

    if not isinstance(model, PanelConditionedTokenizer):
        return {}
    try:
        panel_id = run["panels"].index(view.panel)
    except ValueError:
        panel_id = model.unknown_panel
    return {"panel_id": int(panel_id)}


def require_side(run: dict, side, where: str) -> None:
    """Fail closed when a conditioned run is driven without its side channel.

    Decoding a `plate_conditioned` checkpoint with no side input silently returns
    the uncorrected reconstruction: every shape is valid and every number is
    finite, it is just measured against the wrong reference. That is the same
    failure `assert_reference_consistency` exists to prevent, and the same one
    `dlm_specificity.py` shipped with until 2026-08-24.
    """
    mode = run.get("reference", {}).get("mode", "context")
    if mode == "plate_conditioned" and side is None:
        raise RuntimeError(
            f"{where}: this run is {mode!r} but no side channel was supplied; "
            "build it with PanelView.side()"
        )


@torch.no_grad()
def encode(
    model,
    view: PanelView,
    residual: np.ndarray,
    device,
    block: int,
    model_kwargs: dict[str, int] | None = None,
    side: np.ndarray | None = None,
) -> np.ndarray:
    gene_ids = view.gene_ids.to(device)
    model_kwargs = model_kwargs or {}
    slots = model.n_slots if hasattr(model, "n_slots") else model.slots.shape[0]
    out = np.empty((len(residual), slots), dtype=np.int32)
    for start in range(0, len(residual), block):
        chunk = torch.from_numpy(residual[start : start + block]).to(device).float()
        step = dict(model_kwargs)
        if side is not None:
            step["side"] = torch.from_numpy(side[start : start + block]).to(device).float()
        with torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            code = model.encode(gene_ids, chunk, **step)
        if isinstance(model, ProgressiveResidualTokenizer):
            ids = model.token_indices(code.float(), flatten=True)
        else:
            ids = model.quantizer.indices(code.float())
        out[start : start + block] = ids.cpu().numpy()
    return out


@torch.no_grad()
def decode(
    model,
    view: PanelView,
    tokens: np.ndarray,
    reference: np.ndarray,
    device,
    block: int,
    model_kwargs: dict[str, int] | None = None,
    side: np.ndarray | None = None,
):
    gene_ids = view.gene_ids.to(device)
    model_kwargs = model_kwargs or {}
    out = np.empty((len(tokens), len(view.local)), dtype=np.float32)
    for start in range(0, len(tokens), block):
        ids = torch.from_numpy(tokens[start : start + block].astype(np.int64)).to(device)
        code = (
            model.codes_from_token_ids(ids)
            if isinstance(model, ProgressiveResidualTokenizer)
            else model.quantizer.from_indices(ids)
        )
        step = dict(model_kwargs)
        if side is not None:
            step["side"] = torch.from_numpy(side[start : start + block]).to(device).float()
        with torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            decoded = model.decode(code.float(), gene_ids, **step)
        out[start : start + block] = decoded.float().cpu().numpy()
    return np.clip(out / view.scale + reference, 0.0, None).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--panels", default=",".join(PANEL_OF.values()))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared-root", type=Path, default=PREPARED_ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--verify", action="store_true", help="decode back and report fidelity")
    parser.add_argument("--verify-split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--save-reconstructions",
        action="store_true",
        help="save decoded benchmark-panel predictions for Cell-Eval replay",
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, _, run = load_tokenizer(args.run_root, device)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"run": str(args.run_root), "system": run["system"], "panels": {}}

    for panel in [p for p in args.panels.split(",") if p.strip()]:
        view = PanelView(panel, run, args.prepared_root)
        residual, reference = view.residual()
        side = view.side()
        require_side(run, side, f"tokenize {panel}")
        extra = panel_kwargs(model, view, run)
        tokens = encode(model, view, residual, device, args.block, extra, side=side)
        np.save(args.output / f"{view.dataset}_tokens.npy", tokens)
        np.save(args.output / f"{view.dataset}_gene_ids.npy", view.gene_ids.numpy())

        entry = {
            "rows": int(len(tokens)),
            "slots": int(tokens.shape[1]),
            "genes": int(len(view.local)),
            "codes_used": int(np.unique(tokens).size),
            "unique_sequences": int(np.unique(tokens, axis=0).shape[0]),
            "scale": view.scale,
            "split": {
                label: int((view.partition == label).sum()) for label in ("train", "val", "test")
            },
            "controls": int(view.is_control.sum()),
        }
        if args.verify or args.save_reconstructions:
            rebuilt = decode(
                model, view, tokens, reference, device, args.block, extra, side=side
            )
            if args.save_reconstructions:
                np.save(args.output / f"{view.dataset}_predictions.npy", rebuilt)
                np.save(args.output / f"{view.dataset}_benchmark_local.npy", view.local)
        if args.verify:
            truth = residual / view.scale + reference
            selected = (view.partition == args.verify_split) & (~view.is_control)
            delta_hat = rebuilt[selected] - reference[selected]
            delta = truth[selected] - reference[selected]
            entry["verify"] = {
                "split": args.verify_split,
                "rows": int(selected.sum()),
                "mse": float(((rebuilt[selected] - truth[selected]) ** 2).mean()),
                "delta_shrinkage": float(delta_hat.std() / delta.std()),
                "pearson_delta": float(
                    np.mean([
                        np.corrcoef(a, b)[0, 1]
                        for a, b in zip(delta_hat, delta)
                        if a.std() > 0 and b.std() > 0
                    ])
                ),
            }
        summary["panels"][view.dataset] = entry
        print(f"{view.dataset:22} {json.dumps(entry)}", flush=True)
        del residual, reference

    (args.output / "tokens_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwritten: {args.output}")


if __name__ == "__main__":
    main()
