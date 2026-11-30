"""Training-only mixture of ordinary denoising and fully masked token CE.

The fully masked rows cannot obtain expression-slot context from ground truth.
Within-token digit teacher forcing remains the existing chained-head training
mechanism. Evaluation and generation are unchanged; no predictor is added.
"""
from __future__ import annotations

import torch

from bison.models.models import (
    adaptive_masked_diffusion_loss, mask_ratio_schedule, per_sample_masked_cross_entropy,
)


def condition_focused_ce(
    model, token_ids, morgan, scalars, reference_gene_ids, reference_features,
    *, full_mask_probability=0.5, guidance_dropout=0.1, mask_schedule="linear",
    generator=None, **conditioning,
):
    if not 0 <= full_mask_probability <= 1:
        raise ValueError("full-mask probability must be in [0,1]")
    if full_mask_probability == 0 or not model.training:
        return adaptive_masked_diffusion_loss(
            model, token_ids, morgan, scalars, reference_gene_ids, reference_features,
            guidance_dropout=guidance_dropout, mask_schedule=mask_schedule,
            generator=generator, **conditioning,
        )
    core = model.module if hasattr(model, "module") else model
    size, slots = token_ids.shape
    if slots != core.slots:
        raise ValueError("token slots differ from model")
    progress = torch.rand(size, device=token_ids.device, generator=generator)
    ratios = mask_ratio_schedule(progress, mask_schedule).clamp_min(1 / slots)
    full = torch.rand(size, device=token_ids.device, generator=generator) < full_mask_probability
    ratios = torch.where(full, torch.ones_like(ratios), ratios)
    masked = torch.rand(token_ids.shape, device=token_ids.device, generator=generator) < ratios[:, None]
    empty = ~masked.any(1)
    masked[empty, 0] = True
    noisy = torch.where(masked, core.mask_id, token_ids)
    drop = torch.rand(size, device=token_ids.device, generator=generator) < guidance_dropout
    prediction = model(
        noisy, ratios, morgan, scalars, reference_gene_ids, reference_features,
        drop_condition=drop, target_ids=token_ids, **conditioning,
    )
    digits = core.dlm.head.ids_to_digits(token_ids)
    loss = torch.stack([
        per_sample_masked_cross_entropy(logits, digits[..., index], masked)
        for index, logits in enumerate(prediction.logits)
    ]).mean()
    return loss, {"loss": float(loss.detach()), "masked_fraction": float(masked.float().mean()),
                  "forced_full_mask_fraction": float(full.float().mean())}
