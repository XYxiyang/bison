"""Small learned decoder boundary updates with a fixed discrete token vocabulary."""
from __future__ import annotations

import torch


SCOPES = {
    "readout": ("readout_norm.", "readout."),
    "boundary": ("from_code.", "readout_norm.", "readout."),
}


def enable_decoder_adaptation(tokenizer, scope: str) -> list[str]:
    if scope not in SCOPES:
        raise ValueError(f"invalid decoder adaptation scope {scope}")
    names = []
    for name, parameter in tokenizer.named_parameters():
        parameter.requires_grad_(name.startswith(SCOPES[scope]))
        if parameter.requires_grad:
            names.append(name)
    if not names:
        raise ValueError("no decoder boundary parameters found")
    return names


def decoder_adaptation_state(tokenizer, scope: str) -> dict:
    return {name: tensor.detach().cpu().clone() for name, tensor in tokenizer.state_dict().items()
            if name.startswith(SCOPES[scope])}


def load_decoder_adaptation(tokenizer, state: dict, scope: str) -> None:
    if scope not in SCOPES:
        raise ValueError("unknown decoder scope")
    expected = {name for name in tokenizer.state_dict() if name.startswith(SCOPES[scope])}
    if not expected or set(state) != expected:
        raise ValueError("decoder adaptation keys do not exactly match allowed boundary modules")
    tokenizer.load_state_dict(state, strict=False)


def preservation_loss(predicted: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Relative reconstruction drift on genuine TRAIN discrete codes."""
    return (predicted.float() - teacher.float()).square().mean() / teacher.float().square().mean().clamp_min(1e-4)
