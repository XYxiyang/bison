"""Sample the direct full-token DLM and emit full/HVG scorer artifacts."""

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
from bison.models.models import (  # noqa: E402
    AdaptiveControlMaskedDLM,
    sample_confidence_first,
)
from bison.training.train_full_dlm import (  # noqa: E402
    DEFAULT_FEATURE_ROOT,
    DEFAULT_REFERENCE_ROOT,
    FrozenUniMolTables,
    FullTokenPanel,
    file_sha256,
)


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-root", type=Path, required=True)
    parser.add_argument("--token-root", type=Path, required=True)
    parser.add_argument("--dlm-root", type=Path, required=True)
    parser.add_argument("--checkpoint", default="checkpoint.pt")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--datasets", default=",".join(PANEL_OF))
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument(
        "--max-conditionings",
        type=int,
        default=None,
        help=(
            "deterministically sample at most this many perturbation conditioning "
            "groups per dataset; intended for train-subset diagnostics"
        ),
    )
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--sample-steps", type=int, default=8)
    parser.add_argument(
        "--sampling-mode", choices=("categorical", "greedy"),
        default="categorical", help="draw categorical digits or choose learned-logit argmax digits",
    )
    parser.add_argument(
        "--categorical-rng", choices=("legacy_lcg", "torch_row"),
        default="legacy_lcg",
        help="legacy_lcg reproduces historical biased noise; torch_row uses independent seeded class noise",
    )
    parser.add_argument(
        "--sample-schedule", choices=["linear", "cosine"], default="cosine"
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.0,
        help=(
            "classifier-free guidance scale; 1.0 exactly preserves the "
            "conditional-only sampler"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--resume-perturb-groups",
        type=int,
        default=0,
        help=(
            "resume an interrupted single-dataset run from this completed "
            "perturbation-group boundary; existing prediction memmaps are "
            "opened in-place and retained"
        ),
    )
    parser.add_argument("--prepared-root", type=Path, default=PREPARED_ROOT)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--unimol-feature-root", type=Path, default=None)
    parser.add_argument(
        "--control-code-root",
        type=Path,
        default=None,
        help="frozen control codes; defaults to the root recorded in the checkpoint",
    )
    parser.add_argument(
        "--shuffle-control",
        type=int,
        default=0,
        help=(
            "diagnostic: permute control codes across rows with this seed. "
            "If scores do not move, the control pathway is not being read."
        ),
    )
    parser.add_argument(
        "--molecule-swap-seed",
        type=int,
        default=0,
        help=(
            "diagnostic: within each context/dose/time layer replace only the "
            "perturbation molecule with a different Morgan fingerprint.  "
            "Reference, plate/control state, scalars, rows, and sampling seeds "
            "are unchanged; zero disables the swap."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def _channels(value) -> tuple[int, ...]:
    """Reference-feature channels as stored in a checkpoint.

    argparse keeps this as the raw string "0,1,2,3,4", so iterating it directly
    yields characters and chokes on the commas.  Training does not currently
    pass the value through to the model at all, so this resolves to the model
    default -- but parsing it properly keeps the sampler correct if it is ever
    wired up.
    """

    if isinstance(value, str):
        return tuple(int(part) for part in value.split(",") if part.strip())
    return tuple(int(part) for part in value)


def load_system(args: argparse.Namespace, device: torch.device):
    state_path = args.dlm_root / args.checkpoint
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    saved = state["arguments"]
    if (saved.get("token_target_contract", "eb_row") != "eb_row"
            and not getattr(args, "_scratch_target_sampler", False)):
        raise ValueError("non-EB target checkpoint requires sample_scratch_tahoe_dlm.py")
    tokenizer, _, tokenizer_run = load_tokenizer(
        args.tokenizer_root, torch.device("cpu")
    )
    if file_sha256(args.tokenizer_root / "checkpoint.pt") != state["upstream"][
        "tokenizer_checkpoint_sha256"
    ]:
        raise RuntimeError("DLM and tokenizer checkpoints are not bound")
    if file_sha256(args.token_root / "tokens_summary.json") != state["upstream"][
        "tokens_summary_sha256"
    ]:
        raise RuntimeError("DLM and full-token dump are not bound")
    identity = tokenizer.genes.identity.weight.detach().cpu()
    morgan_table = torch.from_numpy(
        np.load(args.feature_root / "morgan_table.npy").astype(np.float32)
    ).to(device)
    system = AdaptiveControlMaskedDLM(
        identity_weight=identity,
        levels=list(state["levels"]),
        slots=128,
        morgan_bits=int(morgan_table.shape[1]),
        scalar_features=5,
        dim=int(saved["dim"]),
        heads=int(saved["heads"]),
        blocks=int(saved["blocks"]),
        morgan_tokens=int(saved["morgan_tokens"]),
        compound_bottleneck=int(saved.get("compound_bottleneck", 0)),
        reference_tokens=int(saved["reference_tokens"]),
        reference_blocks=int(saved["reference_blocks"]),
        digit_head=str(saved["digit_head"]),
        separate_effect_path=bool(saved.get("separate_effect_path", False)),
        unimol_dim=512,
        unimol_query_tokens=int(saved.get("unimol_query_tokens", 4)),
        # Taken from the checkpoint, never from a flag: a mismatch here would
        # either fail strict load or silently sample under a different
        # conditioning geometry than the one that was trained.
        control_slots=int(saved.get("control_slots", 0)),
        control_dz=int(saved.get("control_dz", 8)),
        guidance_scope=str(saved.get("guidance_scope", "all")),
        reference_gain=bool(saved.get("reference_gain", False)),
        reference_gain_span=float(saved.get("reference_gain_span", 1.0)),
        reference_gain_mode=str(saved.get("reference_gain_mode", "gene")),
        reference_feature_channels=_channels(
            saved.get("reference_feature_channels", (0, 1, 2, 3, 4))
        ),
    )
    if int(saved.get("molecular_kernel_power", 0)):
        from bison.models.molecular_kernel import TanimotoResidualConditioner
        system.dlm.compound = TanimotoResidualConditioner(
            system.dlm.compound, state["state_dict"]["dlm.compound.anchors"],
            int(saved["dim"]) * int(saved["morgan_tokens"]),
            int(saved["molecular_kernel_power"]),
        )
    if bool(saved.get("unimol_fusion", False)):
        from bison.models.unimol_condition_fusion import attach_unimol_fusion
        attach_unimol_fusion(system.dlm, hidden_dim=int(saved["unimol_fusion_hidden"]))
    system.load_state_dict(state["state_dict"], strict=True)
    if system.dlm.separate_effect_path or hasattr(system.dlm, "unimol_fusion"):
        root = args.unimol_feature_root
        if root is None:
            root = Path(saved["unimol_feature_root"])
        unimol = FrozenUniMolTables(root, args.feature_root, device)
        if state["upstream"].get("unimol_manifest_sha256") != (
            unimol.manifest_sha256
        ):
            raise RuntimeError("DLM and frozen Uni-Mol tables are not bound")
        system.frozen_unimol = unimol
    del tokenizer
    return (
        system.to(device).eval(),
        tokenizer_run,
        morgan_table,
        state_path,
        dict(saved),
    )


def unique_conditioning(panel: FullTokenPanel, rows: np.ndarray):
    # A row's adaptive control is defined by plate group and context.  Context is
    # included separately so unmatched rows (group=-1) never collapse together.
    key = np.column_stack(
        [
            panel.compound[rows].astype(np.float64),
            panel.scalars[rows].astype(np.float64),
            panel.context[rows].astype(np.float64),
            panel.reference.row_group[rows].astype(np.float64),
        ]
    )
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.astype(np.int64)
    groups = int(inverse.max()) + 1
    positions = [np.flatnonzero(inverse == group) for group in range(groups)]
    first = np.asarray([rows[position[0]] for position in positions], dtype=np.int64)
    return first, positions


def select_conditioning_subset(
    panel: FullTokenPanel,
    rows: np.ndarray,
    *,
    max_conditionings: int | None,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Select whole conditioning groups reproducibly without splitting replicates."""

    rows = np.asarray(rows, dtype=np.int64)
    _, positions = unique_conditioning(panel, rows)
    available = len(positions)
    if max_conditionings is None or max_conditionings >= available:
        return rows, {
            "mode": "all",
            "available_conditionings": available,
            "selected_conditionings": available,
            "selected_rows": int(len(rows)),
        }
    dataset_key = int.from_bytes(
        hashlib.sha256(panel.dataset.encode()).digest()[:8], "little"
    )
    rng = np.random.default_rng(np.uint64(seed) ^ np.uint64(dataset_key))
    selected_groups = np.sort(
        rng.choice(available, size=max_conditionings, replace=False)
    )
    selected_positions = np.sort(
        np.concatenate([positions[int(group)] for group in selected_groups])
    )
    selected_rows = rows[selected_positions]
    return selected_rows, {
        "mode": "deterministic_conditioning_group_subset",
        "seed": int(seed),
        "available_conditionings": available,
        "selected_conditionings": int(len(selected_groups)),
        "selected_rows": int(len(selected_rows)),
    }


def control_scalars(scalars: np.ndarray) -> np.ndarray:
    """Null-treatment conditioning matched to the requested treatment time.

    Training controls carry dose=0 (finite), their observed time, and the
    explicit control bit.  Construct the same five-feature contract here while
    removing every perturbation-specific scalar.
    """

    scalars = np.asarray(scalars, dtype=np.float32)
    if scalars.ndim != 2 or scalars.shape[1] != 5:
        raise ValueError("adaptive DLM control conditioning requires five scalars")
    output = np.zeros_like(scalars)
    output[:, 1] = 1.0
    output[:, 2:4] = scalars[:, 2:4]
    output[:, 4] = 1.0
    return output


def observed_training_control_compound(
    panel: FullTokenPanel,
    *,
    morgan_rows: int | None = None,
) -> int:
    """Resolve the vehicle compound exactly as it appeared during training.

    The compound table's row zero is a padding/unknown fingerprint, not a
    generic control token.  Sampling must therefore recover the compound index
    attached to observed training controls instead of assuming a table row.
    """

    training_control = (panel.partition == "train") & panel.is_control
    compound = np.unique(panel.compound[training_control])
    if len(compound) != 1:
        raise ValueError(
            "adaptive DLM sampling requires exactly one observed training "
            f"control compound, found {compound.tolist()}"
        )
    index = int(compound[0])
    if index < 0 or (morgan_rows is not None and index >= morgan_rows):
        raise ValueError(
            f"observed training control compound index {index} is outside "
            f"Morgan table with {morgan_rows} rows"
        )
    return index


def unique_control_conditioning(panel: FullTokenPanel, rows: np.ndarray):
    """Group rows that share one model-generated control prediction."""

    key = np.column_stack(
        [
            panel.scalars[rows, 2:4].astype(np.float64),
            panel.context[rows].astype(np.float64),
            panel.reference.row_group[rows].astype(np.float64),
        ]
    )
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.astype(np.int64)
    groups = int(inverse.max()) + 1
    positions = [np.flatnonzero(inverse == group) for group in range(groups)]
    first = np.asarray([rows[position[0]] for position in positions], dtype=np.int64)
    return first, positions


def paired_control_seed_keys(
    perturb_group_positions: list[np.ndarray],
    control_first: np.ndarray,
    control_group_positions: list[np.ndarray],
) -> np.ndarray:
    """Assign each perturbation group the seed key of its matched control.

    Perturbation and null-treatment sampling then see the same stateless
    Gumbel field at every confidence-first step.  Conditions may change logits
    and reveal order, but independent Monte Carlo noise is not injected into
    their difference.
    """

    rows = sum(len(value) for value in control_group_positions)
    control_group = np.full(rows, -1, dtype=np.int64)
    for group, positions in enumerate(control_group_positions):
        control_group[positions] = group
    if np.any(control_group < 0):
        raise RuntimeError("control groups do not partition all prediction rows")
    keys = []
    for positions in perturb_group_positions:
        if not len(positions):
            raise RuntimeError("empty perturbation conditioning group")
        groups = np.unique(control_group[positions])
        if len(groups) != 1:
            raise RuntimeError(
                "one perturbation conditioning spans multiple control conditions"
            )
        keys.append(int(control_first[int(groups[0])]))
    return np.asarray(keys, dtype=np.int64)


def molecule_swap_compounds(
    panel: FullTokenPanel,
    representatives: np.ndarray,
    morgan_table: torch.Tensor,
    *,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Choose a chemically distinct donor while holding the biological layer fixed."""

    representatives = np.asarray(representatives, dtype=np.int64)
    source = panel.compound[representatives].astype(np.int64, copy=False)
    fingerprints = morgan_table.detach().float().cpu().numpy()
    layer_values = np.column_stack(
        [
            panel.context[representatives].astype(np.float64),
            panel.scalars[representatives].astype(np.float64),
        ]
    )
    _, layer_index = np.unique(layer_values, axis=0, return_inverse=True)
    dataset_key = int.from_bytes(
        hashlib.sha256(panel.dataset.encode()).digest()[:8], "little"
    )
    rng = np.random.default_rng(np.uint64(seed) ^ np.uint64(dataset_key))
    donor = np.full_like(source, -1)
    per_source: dict[tuple[int, int], int] = {}
    for layer in range(int(layer_index.max()) + 1):
        positions = np.flatnonzero(layer_index == layer)
        compounds = np.unique(source[positions])
        for compound in compounds:
            candidates = np.asarray(
                [
                    int(value)
                    for value in compounds
                    if not np.array_equal(
                        fingerprints[int(compound)], fingerprints[int(value)]
                    )
                ],
                dtype=np.int64,
            )
            if not len(candidates):
                raise RuntimeError(
                    f"{panel.dataset}: molecule-swap layer {layer} has no "
                    "chemically distinct donor"
                )
            per_source[(layer, int(compound))] = int(rng.choice(candidates))
        for position in positions:
            donor[position] = per_source[(layer, int(source[position]))]
    if np.any(donor < 0):
        raise RuntimeError("molecule-swap donor assignment is incomplete")
    if any(
        np.array_equal(fingerprints[int(left)], fingerprints[int(right)])
        for left, right in zip(source, donor)
    ):
        raise RuntimeError("molecule-swap donor retained an identical fingerprint")
    return donor, {
        "mode": "fixed_nonchemical_inputs_within_context_dose_time",
        "seed": int(seed),
        "conditionings": int(len(source)),
        "layers": int(layer_index.max()) + 1,
        "source_compounds": int(len(np.unique(source))),
        "donor_compounds": int(len(np.unique(donor))),
        "same_morgan_rows": 0,
    }


def open_prediction_memmap(
    path: Path,
    *,
    shape: tuple[int, int],
    resume: bool,
) -> np.memmap:
    """Create a prediction array or safely reopen one after interruption."""

    if not resume:
        return np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float32, shape=shape
        )
    if not path.is_file():
        raise FileNotFoundError(f"resume prediction memmap is missing: {path}")
    output = np.lib.format.open_memmap(path, mode="r+")
    if output.dtype != np.dtype(np.float32) or output.shape != shape:
        raise ValueError(
            f"resume prediction memmap mismatch for {path}: "
            f"expected float32 {shape}, found {output.dtype} {output.shape}"
        )
    return output


def control_code_for(
    panel: FullTokenPanel,
    rows: np.ndarray,
    device: torch.device,
    *,
    shuffle_seed: int = 0,
) -> dict:
    """Control-code kwarg for a batch of rows; empty when the arm has none.

    ``shuffle_seed`` permutes which row's control state each row is conditioned
    on.  The lookup rule itself is untouched, so the diagnostic isolates the
    content of the code from the presence of the 64 extra memory tokens.
    """

    if panel.control_group_code is None:
        return {}
    rows = np.asarray(rows, dtype=np.int64)
    if shuffle_seed:
        total = len(panel.values)
        permutation = np.random.default_rng(shuffle_seed).permutation(total)
        rows = permutation[rows]
    return {
        "control_code": torch.from_numpy(
            np.ascontiguousarray(panel.control_code(rows))
        ).to(device)
    }


@torch.no_grad()
def sample_dataset(
    panel: FullTokenPanel,
    system: AdaptiveControlMaskedDLM,
    tokenizer,
    tokenizer_run: dict,
    morgan_table: torch.Tensor,
    args: argparse.Namespace,
    full_root: Path,
    hvg_root: Path,
) -> dict:
    rows = panel.rows[~panel.is_control[panel.rows]]
    rows, row_selection = select_conditioning_subset(
        panel,
        rows,
        max_conditionings=args.max_conditionings,
        seed=args.seed,
    )
    first, group_positions = unique_conditioning(panel, rows)
    control_first, control_group_positions = unique_control_conditioning(panel, rows)
    perturb_seed_keys = paired_control_seed_keys(
        group_positions, control_first, control_group_positions
    )
    full_local = np.arange(len(panel.gene_ids), dtype=np.int64)
    benchmark = np.load(
        args.prepared_root / f"{panel.dataset}_benchmark_vocab_index.npy"
    )
    position = {int(gene): index for index, gene in enumerate(panel.gene_ids)}
    hvg_local = np.asarray([position[int(gene)] for gene in benchmark], dtype=np.int64)
    full_gene_ids = torch.from_numpy(panel.gene_ids).to(morgan_table.device)
    reference_gene_ids = torch.from_numpy(panel.reference_gene_ids).to(
        morgan_table.device
    )
    scale = float(tokenizer_run["panel_scaling"]["factors"][panel.panel])
    control_compound = observed_training_control_compound(
        panel, morgan_rows=len(morgan_table)
    )
    swap_compound = None
    swap_report = {"mode": "disabled", "seed": 0}
    if args.molecule_swap_seed:
        swap_compound, swap_report = molecule_swap_compounds(
            panel,
            first,
            morgan_table,
            seed=args.molecule_swap_seed,
        )

    resume = args.resume_perturb_groups > 0
    full_prediction = open_prediction_memmap(
        full_root / f"{panel.dataset}_predictions.npy",
        shape=(len(rows), len(full_local)),
        resume=resume,
    )
    hvg_prediction = open_prediction_memmap(
        hvg_root / f"{panel.dataset}_predictions.npy",
        shape=(len(rows), len(hvg_local)),
        resume=resume,
    )
    full_control = open_prediction_memmap(
        full_root / f"{panel.dataset}_control_predictions.npy",
        shape=(len(rows), len(full_local)),
        resume=resume,
    )
    hvg_control = open_prediction_memmap(
        hvg_root / f"{panel.dataset}_control_predictions.npy",
        shape=(len(rows), len(hvg_local)),
        resume=resume,
    )
    resume_groups = int(args.resume_perturb_groups)
    if resume_groups > len(first):
        raise ValueError(
            f"resume boundary {resume_groups} exceeds {len(first)} groups"
        )
    if resume_groups not in (0, len(first)) and resume_groups % args.batch_size:
        raise ValueError(
            "resume-perturb-groups must be a completed batch boundary "
            f"for batch size {args.batch_size}"
        )
    started = time.time()
    for start in range(resume_groups, len(first), args.batch_size):
        stop = min(start + args.batch_size, len(first))
        representative = first[start:stop]
        features = panel.reference.rows_training_features(
            panel.values,
            representative,
            panel.context,
            panel.is_control,
            columns=panel.reference_local,
            context_control_count=panel.context_control_count,
            mode="eb",
        )
        feature_tensor = torch.from_numpy(features).to(morgan_table.device)
        reference_tokens = system.reference_tokens(
            reference_gene_ids, feature_tensor
        )
        compound_values = panel.compound[representative]
        if swap_compound is not None:
            compound_values = swap_compound[start:stop]
        compound = torch.from_numpy(
            np.ascontiguousarray(compound_values, dtype=np.int64)
        ).to(morgan_table.device)
        morgan = morgan_table[compound]
        scalars = torch.from_numpy(panel.scalars[representative]).to(
            morgan_table.device
        )
        effect_inputs = {}
        if system.dlm.guidance_scope == "perturbation":
            # Unconditional branch of guidance: the observed vehicle control.
            effect_inputs["control_morgan"] = morgan_table[
                torch.full_like(compound, control_compound)
            ]
        if system.dlm.separate_effect_path or hasattr(system.dlm, "unimol_fusion"):
            tables = system.frozen_unimol
            control_indices = torch.full_like(compound, control_compound)
            cls, atoms, atom_mask = tables.lookup(compound, morgan_table.device)
            effect_inputs = {
                "control_morgan": morgan_table[control_indices],
                "unimol_cls": cls,
                "unimol_atoms": atoms,
                "unimol_atom_mask": atom_mask,
            }
        effect_inputs.update(
            control_code_for(
                panel, representative, morgan_table.device,
                shuffle_seed=args.shuffle_control,
            )
        )
        accumulated = np.zeros((len(representative), len(full_local)), dtype=np.float64)
        for draw in range(args.samples):
            row_seeds = torch.from_numpy(
                perturb_seed_keys[start:stop]
                + np.int64(args.seed + draw * 10_000_019) * np.int64(1_000_003)
            ).to(morgan_table.device)
            token_ids = sample_confidence_first(
                system.dlm,
                morgan,
                scalars,
                reference_tokens,
                row_seeds=row_seeds,
                steps=args.sample_steps,
                schedule=args.sample_schedule,
                guidance_scale=args.guidance_scale,
                categorical_rng=args.categorical_rng,
                sampling_mode=args.sampling_mode,
                **effect_inputs,
            )
            with torch.autocast(
                device_type=morgan_table.device.type,
                dtype=torch.bfloat16,
                enabled=morgan_table.device.type == "cuda",
            ):
                decoded = tokenizer.decode(
                    tokenizer.quantizer.from_indices(token_ids).float(), full_gene_ids
                )
            accumulated += decoded.float().cpu().numpy() / scale
        mean_residual = (accumulated / args.samples).astype(np.float32)
        gain_rows = None
        if system.reference_gain is not None:
            with torch.no_grad():
                gain_rows = (
                    system.reference_gain_weights(reference_tokens, full_gene_ids)
                    .float()
                    .cpu()
                    .numpy()
                )

        for local_group, global_group in enumerate(range(start, stop)):
            output_positions = group_positions[global_group]
            prepared_rows = rows[output_positions]
            reference = panel.reference.rows_reference(
                prepared_rows,
                panel.context,
                full_local,
                mode="eb",
            )
            if gain_rows is not None:
                # Same anchor as training: plate control moved toward the EB
                # reference by the learned per-gene gain.
                plate = panel.reference.rows_reference(
                    prepared_rows, panel.context, full_local, mode="plate"
                )
                reference = plate + gain_rows[local_group][None, :] * (
                    reference - plate
                )
            absolute = np.clip(
                mean_residual[local_group][None, :] + reference, 0.0, None
            ).astype(np.float32)
            full_prediction[output_positions] = absolute
            hvg_prediction[output_positions] = absolute[:, hvg_local]
        print(
            f"{panel.dataset} groups {stop}/{len(first)} "
            f"({time.time() - started:.0f}s)",
            flush=True,
        )
    full_prediction.flush()
    hvg_prediction.flush()

    # Generate our own null-treatment profile rather than borrowing the real
    # control reference at scoring time.  A control is shared by rows with the
    # same context, adaptive-reference group and time; drug and dose are
    # intentionally absent.  The adaptive EB vector remains an input/reference
    # to both generated profiles, while the DLM supplies the learned control
    # residual that is subtracted from the learned perturbation profile.
    for start in range(0, len(control_first), args.batch_size):
        stop = min(start + args.batch_size, len(control_first))
        representative = control_first[start:stop]
        features = panel.reference.rows_training_features(
            panel.values,
            representative,
            panel.context,
            panel.is_control,
            columns=panel.reference_local,
            context_control_count=panel.context_control_count,
            mode="eb",
        )
        feature_tensor = torch.from_numpy(features).to(morgan_table.device)
        reference_tokens = system.reference_tokens(
            reference_gene_ids, feature_tensor
        )
        control_indices = torch.full(
            (len(representative),),
            control_compound,
            dtype=torch.long,
            device=morgan_table.device,
        )
        morgan = morgan_table[control_indices]
        scalars = torch.from_numpy(
            control_scalars(panel.scalars[representative])
        ).to(morgan_table.device)
        effect_inputs = {}
        if system.dlm.guidance_scope == "perturbation":
            # These rows are the controls, so they are their own vehicle.
            effect_inputs["control_morgan"] = morgan
        if system.dlm.separate_effect_path or hasattr(system.dlm, "unimol_fusion"):
            tables = system.frozen_unimol
            cls, atoms, atom_mask = tables.lookup(
                control_indices, morgan_table.device
            )
            effect_inputs = {
                "control_morgan": morgan,
                "unimol_cls": cls,
                "unimol_atoms": atoms,
                "unimol_atom_mask": atom_mask,
            }
        effect_inputs.update(
            control_code_for(
                panel, representative, morgan_table.device,
                shuffle_seed=args.shuffle_control,
            )
        )
        accumulated = np.zeros((len(representative), len(full_local)), dtype=np.float64)
        for draw in range(args.samples):
            row_seeds = torch.from_numpy(
                representative.astype(np.int64)
                + np.int64(args.seed + draw * 10_000_019)
                * np.int64(1_000_003)
            ).to(morgan_table.device)
            token_ids = sample_confidence_first(
                system.dlm,
                morgan,
                scalars,
                reference_tokens,
                row_seeds=row_seeds,
                steps=args.sample_steps,
                schedule=args.sample_schedule,
                guidance_scale=args.guidance_scale,
                categorical_rng=args.categorical_rng,
                sampling_mode=args.sampling_mode,
                **effect_inputs,
            )
            with torch.autocast(
                device_type=morgan_table.device.type,
                dtype=torch.bfloat16,
                enabled=morgan_table.device.type == "cuda",
            ):
                decoded = tokenizer.decode(
                    tokenizer.quantizer.from_indices(token_ids).float(), full_gene_ids
                )
            accumulated += decoded.float().cpu().numpy() / scale
        mean_control_residual = (accumulated / args.samples).astype(np.float32)

        for local_group, global_group in enumerate(range(start, stop)):
            output_positions = control_group_positions[global_group]
            prepared_rows = rows[output_positions]
            reference = panel.reference.rows_reference(
                prepared_rows,
                panel.context,
                full_local,
                mode="eb",
            )
            absolute = np.clip(
                mean_control_residual[local_group][None, :] + reference,
                0.0,
                None,
            ).astype(np.float32)
            full_control[output_positions] = absolute
            hvg_control[output_positions] = absolute[:, hvg_local]
        print(
            f"{panel.dataset} control groups {stop}/{len(control_first)} "
            f"({time.time() - started:.0f}s)",
            flush=True,
        )
    full_control.flush()
    hvg_control.flush()

    for root, query_local in ((full_root, full_local), (hvg_root, hvg_local)):
        np.save(root / f"{panel.dataset}_rows.npy", rows)
        np.save(root / f"{panel.dataset}_query_local.npy", query_local)
        np.save(root / f"{panel.dataset}_input_local.npy", full_local)
        np.save(
            root / f"{panel.dataset}_reference_local.npy", panel.reference_local
        )
        np.save(root / f"{panel.dataset}_benchmark_local.npy", hvg_local)
    return {
        "rows": int(len(rows)),
        "row_selection": row_selection,
        "conditionings": int(len(first)),
        "resume_perturb_groups": resume_groups,
        "control_conditionings": int(len(control_first)),
        "full_genes": int(len(full_local)),
        "hvg_genes": int(len(hvg_local)),
        "samples": args.samples,
        "sample_steps": args.sample_steps,
        "sample_schedule": args.sample_schedule,
        "categorical_rng": args.categorical_rng,
        "sampling_mode": args.sampling_mode,
        "guidance_scale": args.guidance_scale,
        "control_compound_index": control_compound,
        "control_fingerprint_bits": int(morgan_table[control_compound].sum().item()),
        "primary_metric_contract": "plate_control_then_combine_replicates_then_score_v1",
        "predicted_delta": "predicted_profile_minus_same_exact_train_plate_control",
        "truth_delta": "real_profile_minus_exact_train_plate_control",
        "model_control_delta_status": "diagnostic_only",
        "control_slots": int(system.dlm.control_slots),
        "control_code_shuffle_seed": int(args.shuffle_control),
        "molecule_swap": swap_report,
        "molecule_swap_status": "diagnostic_only",
        "molecule_swap_fixed_inputs": (
            "rows_reference_plate_control_context_dose_time_control_code_and_rng"
        ),
        "perturb_control_sampling_noise": (
            "common_random_numbers_keyed_by_control_conditioning"
        ),
        "seconds": round(time.time() - started, 2),
    }


def main() -> None:
    args = parse()
    if args.samples < 1 or args.sample_steps < 1 or args.batch_size < 1:
        raise ValueError("samples, sample-steps and batch-size must be positive")
    if not np.isfinite(args.guidance_scale) or args.guidance_scale < 0:
        raise ValueError("guidance-scale must be finite and non-negative")
    if args.max_conditionings is not None and args.max_conditionings < 1:
        raise ValueError("max-conditionings must be positive")
    if args.max_conditionings is not None and args.split != "train":
        raise ValueError("conditioning subsets are restricted to train diagnostics")
    if args.resume_perturb_groups < 0:
        raise ValueError("resume-perturb-groups must be non-negative")
    if args.molecule_swap_seed < 0:
        raise ValueError("molecule-swap-seed must be non-negative")
    if (
        args.output_root.exists()
        and any(args.output_root.iterdir())
        and args.resume_perturb_groups == 0
    ):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output_root}")
    full_root = args.output_root / "full"
    hvg_root = args.output_root / "hvg"
    full_root.mkdir(parents=True, exist_ok=True)
    hvg_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    system, tokenizer_run, morgan_table, checkpoint, training_arguments = load_system(
        args, device
    )
    tokenizer, _, _ = load_tokenizer(args.tokenizer_root, device)
    if training_arguments.get("decoder_adaptation", "none") != "none":
        from bison.training.decoder_adaptation import load_decoder_adaptation
        adapted_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        load_decoder_adaptation(tokenizer, adapted_state["decoder_state_dict"],
                                training_arguments["decoder_adaptation"])
        del adapted_state
    token_summary = json.loads((args.token_root / "tokens_summary.json").read_text())
    control_code_root = args.control_code_root
    if control_code_root is None and training_arguments.get("control_code_root"):
        control_code_root = Path(training_arguments["control_code_root"])
    if int(training_arguments.get("control_slots", 0)) and control_code_root is None:
        raise RuntimeError(
            "checkpoint was trained with control slots but no control-code root "
            "is available; pass --control-code-root"
        )
    if args.shuffle_control and not int(training_arguments.get("control_slots", 0)):
        raise ValueError("--shuffle-control needs a checkpoint trained with control slots")
    names = [name.strip() for name in args.datasets.split(",") if name.strip()]
    if args.resume_perturb_groups and len(names) != 1:
        raise ValueError("resume-perturb-groups requires exactly one dataset")
    reports = {}
    for dataset in names:
        panel = FullTokenPanel(
            dataset,
            args.split,
            token_root=args.token_root,
            token_summary=token_summary,
            prepared_root=args.prepared_root,
            reference_root=args.reference_root,
            feature_root=args.feature_root,
            tokenizer_scale=float(
                tokenizer_run["panel_scaling"]["factors"][PANEL_OF[dataset]]
            ),
            control_code_root=control_code_root,
        )
        reports[dataset] = sample_dataset(
            panel,
            system,
            tokenizer,
            tokenizer_run,
            morgan_table,
            args,
            full_root,
            hvg_root,
        )

    common = {
        "system": (
            "adaptive_eb_separate_effect_unimol_chained_dlm"
            if system.dlm.separate_effect_path
            else ("adaptive_eb_unimol_condition_fusion_chained_dlm"
                  if hasattr(system.dlm, "unimol_fusion")
                  else "adaptive_eb_full_token_chained_dlm")
        ),
        "rung": "dlm",
        "split": args.split,
        "reference": {"mode": "eb"},
        "delta_evaluation": {
            "primary_metric_contract": "plate_control_then_combine_replicates_then_score_v1",
            "control_source": "exact_context_plate_time_train_control_mean",
            "same_control_subtracted_from_both_sides": True,
            "replicate_aggregation": "combine_before_scoring; plate_excluded_from_scoring_group",
            "control_artifact": "<dataset>_control_predictions.npy (diagnostic_only)",
            "perturb_control_sampling_noise": (
                "common_random_numbers_keyed_by_control_conditioning"
            ),
            "molecule_swap_status": "diagnostic_only",
            "molecule_swap_contract": (
                "same_rows_reference_plate_control_context_dose_time_control_code_rng;"
                "different_morgan_and_optional_unimol_only"
            ),
        },
        "token_view": "full",
        "expression_tokens": 128,
        "panel_or_dataset_token": False,
        "dlm_checkpoint": str(checkpoint),
        "dlm_checkpoint_sha256": file_sha256(checkpoint),
        "training_mask_schedule": training_arguments.get("mask_schedule", "linear"),
        "categorical_rng": args.categorical_rng,
        "sampling_guidance": {
            "method": "classifier_free_per_fsq_digit",
            "scale": args.guidance_scale,
            "scope": system.dlm.guidance_scope,
            "unconditional_condition": (
                "base_control_context_with_effect_dropped"
                if system.dlm.separate_effect_path
                else (
                    "observed_vehicle_control_same_reference"
                    if system.dlm.guidance_scope == "perturbation"
                    else "learned_null_condition"
                )
            ),
        },
        "tokenizer_checkpoint_sha256": file_sha256(
            args.tokenizer_root / "checkpoint.pt"
        ),
        "decoder_adaptation": {
            "scope": training_arguments.get("decoder_adaptation", "none"),
            "weights": "decoder_state_dict inside the hash-bound DLM checkpoint"
                if training_arguments.get("decoder_adaptation", "none") != "none" else "unchanged shared tokenizer",
            "token_vocabulary": "unchanged discrete FSQ indices",
        },
        "datasets": reports,
        "arguments": {key: str(value) for key, value in vars(args).items()},
    }
    full_run = {**common, "gene_space": "full"}
    hvg_run = {**common, "gene_space": "core"}
    (full_root / "run.json").write_text(json.dumps(full_run, indent=2))
    (hvg_root / "run.json").write_text(json.dumps(hvg_run, indent=2))
    (args.output_root / "run.json").write_text(
        json.dumps({**common, "gene_space": "full+core"}, indent=2)
    )
    print(f"written: {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
