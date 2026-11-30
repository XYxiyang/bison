"""Exact virtual chemical update for canonical full-mask delta only.

Ordinary masked CE is separately backpropagated as ERM by the caller. This
module never selects data, updates optimizer state, or constructs a predictor.
"""
from collections import OrderedDict
from dataclasses import dataclass
import math

import torch


CHEMICAL_NAMES = (
    "dlm.chemical_projection.weight",
    "dlm.state_gate.0.weight", "dlm.state_gate.0.bias",
    "dlm.state_gate.2.weight", "dlm.state_gate.2.bias",
    "dlm.effect_slot_factors", "dlm.effect_feature_factors",
)


def chemical_parameters(model):
    parameters = OrderedDict(model.named_parameters())
    if not set(CHEMICAL_NAMES) <= set(parameters):
        raise ValueError("actual model lacks the exact chemical parameter whitelist")
    selected = OrderedDict((name, parameters[name]) for name in CHEMICAL_NAMES)
    if any(not p.requires_grad for p in selected.values()):
        raise ValueError("chemical parameters must all be trainable")
    return selected


def finite_scalar(value, name):
    if not isinstance(value, torch.Tensor) or value.ndim != 0 or not bool(torch.isfinite(value.detach())):
        raise ValueError(name + " must be a finite scalar tensor")
    return value


@dataclass
class DeltaEpisode:
    loss: torch.Tensor
    support_loss: torch.Tensor
    query_loss: torch.Tensor
    virtual_parameters: OrderedDict
    support_gradients: tuple


def exact_delta_episode(parameters, chemical_names, support_delta, query_delta, *, alpha):
    if isinstance(alpha, bool) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite nonnegative constant")
    names = tuple(chemical_names)
    if not names or len(set(names)) != len(names) or not set(names) <= set(parameters):
        raise ValueError("invalid chemical parameter whitelist")
    selected = tuple(parameters[name] for name in names)
    if len({id(p) for p in selected}) != len(selected) or any(not p.requires_grad for p in selected):
        raise ValueError("aliased or frozen virtual parameters")
    support = finite_scalar(support_delta(parameters), "support delta")
    gradients = torch.autograd.grad(support, selected, create_graph=alpha != 0,
                                    retain_graph=True, allow_unused=False)
    if any(not bool(torch.isfinite(g.detach()).all()) for g in gradients):
        raise ValueError("nonfinite support chemical gradients")
    virtual = OrderedDict(parameters)
    for name, p, g in zip(names, selected, gradients, strict=True):
        virtual[name] = p if alpha == 0 else p - alpha * g
    query = finite_scalar(query_delta(virtual), "query delta")
    return DeltaEpisode(0.5 * (support + query), support, query, virtual, gradients)


def fixed_alpha_from_train(parameters, gradient_samples, *, target_relative=0.001,
                           tensor_cap=0.01, rms_floor=0.001):
    """One-time initialization calibration; returned alpha is NOT differentiable.

    The caller must supply the fixed 32 TRAIN-support gradients at the same
    fresh initialization, without optimizer steps or VAL-dependent selection.
    The floor defines relative movement for initially zero bias tensors.
    """
    if (target_relative, tensor_cap, rms_floor) != (0.001, 0.01, 0.001):
        raise ValueError("only the predeclared relative-step rule is supported")
    if len(gradient_samples) != 32 or not parameters:
        raise ValueError("calibration requires exactly 32 TRAIN support gradients")
    names = tuple(parameters)
    norm = {n: float(torch.linalg.vector_norm(parameters[n].detach().double())) for n in names}
    denominator = {n: max(norm[n], rms_floor * math.sqrt(parameters[n].numel())) for n in names}
    parameter_norm = math.sqrt(sum(value * value for value in norm.values()))
    if not math.isfinite(parameter_norm) or parameter_norm <= 0:
        raise ValueError("invalid initial chemical norm")
    gradient_norms, caps, per_sample = [], [], []
    for sample in gradient_samples:
        if set(sample) != set(names):
            raise ValueError("calibration gradient names differ")
        row = {}
        for name in names:
            value = sample[name]
            if value.shape != parameters[name].shape or not bool(torch.isfinite(value).all()):
                raise ValueError("invalid calibration gradient")
            row[name] = float(torch.linalg.vector_norm(value.detach().double()))
            if row[name] > 0:
                caps.append(tensor_cap * denominator[name] / row[name])
        total = math.sqrt(sum(value * value for value in row.values()))
        if not math.isfinite(total) or total <= 0:
            raise ValueError("zero or invalid support chemical gradient")
        gradient_norms.append(total)
        per_sample.append(row)
    ordered = sorted(gradient_norms)
    median = 0.5 * (ordered[15] + ordered[16])
    target_alpha = target_relative * parameter_norm / median
    alpha = min(target_alpha, min(caps))
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("invalid calibrated fixed alpha")
    return dict(alpha=alpha, samples=32, target_alpha=target_alpha,
        tensor_cap_alpha=min(caps), initial_parameter_norm=parameter_norm,
        initial_parameter_norms=norm, relative_denominators=denominator,
        sample_gradient_norms=gradient_norms, sample_tensor_gradient_norms=per_sample,
        target_relative=target_relative, tensor_cap=tensor_cap, rms_floor=rms_floor,
        scope="TRAIN-only initialization scale calibration, not optimized on VAL")


def average_rank_gradients(rank_gradients):
    """CPU reference for averaging completed rank-local outer gradients."""
    if len(rank_gradients) != 2 or len(rank_gradients[0]) != len(rank_gradients[1]):
        raise ValueError("exactly two aligned outer-gradient sets required")
    result = []
    for a, b in zip(*rank_gradients, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("invalid rank gradients")
        result.append((a + b) * 0.5)
    return tuple(result)
