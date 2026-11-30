"""Exact rank-local RNG capture/restore for preemptible DDP training."""

from __future__ import annotations

import numpy as np
import torch
import torch.distributed as dist


def collect_rng_states(
    rng: np.random.Generator,
    device: torch.device,
    *,
    world: int,
    rank: int,
) -> list[dict] | None:
    local = {
        "numpy": rng.bit_generator.state,
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    if world == 1:
        return [local]
    gathered = [None] * world if rank == 0 else None
    dist.gather_object(local, gathered, dst=0)
    return gathered


def restore_rng_state(
    states: list[dict],
    rng: np.random.Generator,
    device: torch.device,
    *,
    world: int,
    rank: int,
) -> None:
    if len(states) != world:
        raise RuntimeError(
            f"resume world size changed: checkpoint={len(states)} current={world}"
        )
    state = states[rank]
    rng.bit_generator.state = state["numpy"]
    torch.random.set_rng_state(state["torch_cpu"].cpu())
    if device.type == "cuda":
        if state["torch_cuda"] is None:
            raise RuntimeError("CUDA run cannot resume from a CPU RNG checkpoint")
        torch.cuda.set_rng_state(state["torch_cuda"].cpu(), device)


def assert_resume_arguments(
    saved: dict,
    current: dict,
    fields: tuple[str, ...],
) -> None:
    drift = {
        field: (str(saved.get(field)), str(current.get(field)))
        for field in fields
        if str(saved.get(field)) != str(current.get(field))
    }
    if drift:
        raise RuntimeError(f"resume changes trajectory-defining arguments: {drift}")
