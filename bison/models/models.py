"""Core neural modules for the Tokenizer–DLM V2 contract."""

from __future__ import annotations

import hashlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


from bison.tokenizers.slotfsq import SlotTokenizer  # noqa: E402


MASK_SCHEDULES = ("linear", "cosine")


def mask_ratio_schedule(progress: torch.Tensor, schedule: str) -> torch.Tensor:
    """Map uniformly sampled diffusion progress to a remaining-mask ratio.

    ``linear`` is the log-linear masking process used by MDLM/LLaDA.  ``cosine``
    is the MaskGIT schedule used for confidence-first parallel decoding and
    deliberately puts more training mass on highly masked examples.
    """

    if schedule == "linear":
        return 1.0 - progress
    if schedule == "cosine":
        return torch.cos(progress * (math.pi / 2.0))
    raise ValueError(f"unknown mask schedule {schedule!r}; expected {MASK_SCHEDULES}")


def scheduled_visible_tokens(
    slots: int,
    step: int,
    steps: int,
    *,
    schedule: str,
) -> int:
    """Cumulative visible-token target for a monotone parallel decoder."""

    if slots < 1 or steps < 1 or step < 1 or step > steps:
        raise ValueError("slots and steps must be positive and step must be in [1, steps]")
    if schedule not in MASK_SCHEDULES:
        raise ValueError(f"unknown mask schedule {schedule!r}; expected {MASK_SCHEDULES}")
    if step == steps:
        return slots
    progress = step / steps
    remaining_ratio = (
        1.0 - progress
        if schedule == "linear"
        else math.cos(math.pi * progress / 2.0)
    )
    remaining = math.ceil(slots * remaining_ratio)
    return slots - min(slots, max(0, remaining))


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    frequency = torch.exp(
        -math.log(10_000) * torch.arange(half, device=t.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    angle = t.float().unsqueeze(-1) * frequency.unsqueeze(0)
    embedding = torch.cat([angle.cos(), angle.sin()], dim=-1)
    if embedding.shape[-1] < dim:
        embedding = F.pad(embedding, (0, dim - embedding.shape[-1]))
    return embedding


class ReferenceSetEncoder(nn.Module):
    """Permutation-invariant variable-gene reference encoder.

    The encoder consumes gene ids plus per-gene reliability features and pools
    them into a fixed small set of condition tokens.  It never consumes a panel
    or dataset id.
    """

    def __init__(
        self,
        identity: nn.Module,
        *,
        identity_dim: int,
        feature_dim: int = 5,
        dim: int = 128,
        tokens: int = 4,
        heads: int = 4,
        blocks: int = 2,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("reference dimension must be divisible by heads")
        self.identity = identity
        self.feature_dim = feature_dim
        self.tokens = tokens
        self.gene_projection = nn.Linear(identity_dim, dim)
        self.feature_projection = nn.Sequential(
            nn.Linear(feature_dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.input_norm = nn.LayerNorm(dim)
        self.pool_queries = nn.Parameter(torch.randn(tokens, dim) / math.sqrt(dim))
        self.cross = nn.ModuleList(
            nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(blocks)
        )
        self.cross_norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(blocks))
        self.mlp_norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(blocks))
        self.mlp = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
            for _ in range(blocks)
        )
        self.output_norm = nn.LayerNorm(dim)

    def forward(
        self,
        gene_ids: torch.Tensor,
        features: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"reference features must be (batch,genes,{self.feature_dim}), got {features.shape}"
            )
        if gene_ids.ndim == 1:
            identity = self.identity(gene_ids).unsqueeze(0).expand(features.shape[0], -1, -1)
        elif gene_ids.ndim == 2:
            identity = self.identity(gene_ids)
        else:
            raise ValueError("gene_ids must be one- or two-dimensional")
        if identity.shape[:2] != features.shape[:2]:
            raise ValueError("gene ids and reference features are not aligned")
        source = self.input_norm(
            self.gene_projection(identity) + self.feature_projection(features.float())
        )
        query = self.pool_queries.unsqueeze(0).expand(features.shape[0], -1, -1)
        key_padding_mask = None if mask is None else ~mask.bool()
        for attention, norm, mlp_norm, mlp in zip(
            self.cross, self.cross_norm, self.mlp_norm, self.mlp
        ):
            normalized = norm(query)
            query = query + attention(
                normalized,
                source,
                source,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )[0]
            query = query + mlp(mlp_norm(query))
        return self.output_norm(query)


class UniversalProfileTokenizer(nn.Module):
    """Gene-query tokenizer exposing every rung of the oracle ladder."""

    def __init__(
        self,
        *,
        n_vocab: int,
        slots: int = 64,
        levels: list[int] | None = None,
        dim: int = 256,
        heads: int = 4,
        encoder_blocks: int = 2,
        decoder_blocks: int = 3,
        identity: nn.Module | None = None,
        dz: int = 5,
    ) -> None:
        super().__init__()
        self.identity = identity if identity is not None else nn.Embedding(n_vocab, dim)
        self.tokenizer = SlotTokenizer(
            n_vocab=n_vocab,
            n_slots=slots,
            levels=levels,
            dim=dim,
            heads=heads,
            encoder_blocks=encoder_blocks,
            encoder_self_blocks=0,
            decoder_blocks=decoder_blocks,
            gene_identity=self.identity,
            dz=dz,
        )

    @property
    def slots(self) -> int:
        return int(self.tokenizer.n_slots)

    @property
    def dz(self) -> int:
        return int(self.tokenizer.dz)

    @property
    def quantizer(self):
        return self.tokenizer.quantizer

    def encode(self, gene_ids: torch.Tensor, delta: torch.Tensor) -> dict[str, torch.Tensor]:
        quantized, hidden, continuous = self.tokenizer.encode(
            gene_ids, delta, return_slots=True
        )
        result = {
            "continuous": continuous,
            "quantized": quantized,
            "hidden": hidden,
        }
        if self.quantizer is not None:
            result["token_ids"] = self.quantizer.indices(quantized)
        return result

    def decode(self, slots: torch.Tensor, query_gene_ids: torch.Tensor) -> torch.Tensor:
        return self.tokenizer.decode(slots.float(), query_gene_ids)

    def decode_token_ids(self, token_ids: torch.Tensor, query_gene_ids: torch.Tensor) -> torch.Tensor:
        if self.quantizer is None:
            raise RuntimeError("continuous tokenizer has no token ids")
        return self.decode(self.quantizer.from_indices(token_ids), query_gene_ids)

    def forward(
        self,
        input_gene_ids: torch.Tensor,
        delta: torch.Tensor,
        query_gene_ids: torch.Tensor,
        *,
        paired_gene_ids: torch.Tensor | None = None,
        paired_delta: torch.Tensor | None = None,
        paired_query_gene_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        encoded = self.encode(input_gene_ids, delta)
        encoded["decoded"] = self.decode(encoded["quantized"], query_gene_ids)
        if paired_gene_ids is not None:
            if paired_delta is None or paired_query_gene_ids is None:
                raise ValueError("paired view requires values and query gene ids")
            paired = self.encode(paired_gene_ids, paired_delta)
            encoded["paired_continuous"] = paired["continuous"]
            encoded["paired_quantized"] = paired["quantized"]
            encoded["paired_decoded_query"] = self.decode(
                paired["quantized"], query_gene_ids
            )
            encoded["paired_decoded_tail"] = self.decode(
                paired["quantized"], paired_query_gene_ids
            )
        return encoded


class ContinuousSlotPredictor(nn.Module):
    """Deterministic Morgan/reference predictor used before diffusion."""

    def __init__(
        self,
        *,
        morgan_bits: int,
        scalar_features: int,
        slots: int,
        dz: int,
        reference_dim: int,
        dim: int = 256,
        heads: int = 4,
        blocks: int = 4,
        morgan_tokens: int = 4,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("predictor dimension must be divisible by heads")
        self.slots = slots
        self.dz = dz
        self.morgan_tokens = morgan_tokens
        self.compound = nn.Sequential(
            nn.Linear(morgan_bits, dim), nn.GELU(), nn.Linear(dim, dim * morgan_tokens)
        )
        self.scalars = nn.Sequential(
            nn.Linear(scalar_features, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.reference_projection = nn.Linear(reference_dim, dim)
        self.queries = nn.Parameter(torch.randn(slots, dim) / math.sqrt(dim))
        layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=4 * dim,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=blocks)
        self.output_norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, dz)

    def forward(
        self,
        morgan: torch.Tensor,
        scalars: torch.Tensor,
        reference_tokens: torch.Tensor,
    ) -> torch.Tensor:
        batch = morgan.shape[0]
        compound = self.compound(morgan.float()).view(batch, self.morgan_tokens, -1)
        scalar = self.scalars(scalars.float()).unsqueeze(1)
        reference = self.reference_projection(reference_tokens)
        memory = torch.cat([compound, scalar, reference], dim=1)
        query = self.queries.unsqueeze(0).expand(batch, -1, -1)
        return self.output(self.output_norm(self.decoder(query, memory)))


class DLMBlock(nn.Module):
    def __init__(self, dim: int, heads: int, *, effect_path: bool = False) -> None:
        super().__init__()
        self.effect_path = bool(effect_path)
        self.self_norm = nn.LayerNorm(dim)
        self.self_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        if self.effect_path:
            self.effect_norm = nn.LayerNorm(dim)
            self.effect_memory_norm = nn.LayerNorm(dim)
            self.effect_attention = nn.MultiheadAttention(
                dim, heads, batch_first=True
            )
            # The old checkpoint initially remains a pure base/control model.
            # Gradients first open this residual, then train its attention path.
            self.effect_gate = nn.Parameter(torch.zeros(dim))
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )

    def forward(
        self,
        slots: torch.Tensor,
        memory: torch.Tensor,
        effect_memory: torch.Tensor | None = None,
        effect_active: torch.Tensor | None = None,
    ) -> torch.Tensor:
        value = self.self_norm(slots)
        slots = slots + self.self_attention(value, value, value, need_weights=False)[0]
        slots = slots + self.cross_attention(
            self.cross_norm(slots), self.memory_norm(memory), self.memory_norm(memory),
            need_weights=False,
        )[0]
        if self.effect_path:
            if effect_memory is None or effect_active is None:
                raise ValueError("effect-path block requires effect memory and activity")
            effect = self.effect_attention(
                self.effect_norm(slots),
                self.effect_memory_norm(effect_memory),
                self.effect_memory_norm(effect_memory),
                need_weights=False,
            )[0]
            gate = torch.tanh(self.effect_gate).to(effect.dtype).view(1, 1, -1)
            slots = slots + gate * effect * effect_active.to(effect.dtype)
        return slots + self.mlp(self.mlp_norm(slots))


class CausalARBlock(nn.Module):
    """Pre-norm causal decoder block with condition cross-attention."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )

    def forward(self, slots: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        length = int(slots.shape[1])
        causal_mask = torch.ones(
            length, length, dtype=torch.bool, device=slots.device
        ).triu(1)
        value = self.self_norm(slots)
        slots = slots + self.self_attention(
            value,
            value,
            value,
            attn_mask=causal_mask,
            need_weights=False,
        )[0]
        normalized_memory = self.memory_norm(memory)
        slots = slots + self.cross_attention(
            self.cross_norm(slots),
            normalized_memory,
            normalized_memory,
            need_weights=False,
        )[0]
        return slots + self.mlp(self.mlp_norm(slots))


@dataclass
class DigitPrediction:
    logits: list[torch.Tensor]
    digits: torch.Tensor
    token_ids: torch.Tensor
    confidence: torch.Tensor
    expected_codes: torch.Tensor | None = None


class ChainedDigitHead(nn.Module):
    """Mixed-radix chain: later FSQ digits condition on earlier digits."""

    def __init__(self, dim: int, levels: list[int], *, chained: bool = True) -> None:
        super().__init__()
        if len(levels) < 2:
            raise ValueError("FSQ needs at least two digits")
        self.levels = list(levels)
        self.chained = bool(chained)
        self.readouts = nn.ModuleList(nn.Linear(dim, level) for level in levels)
        self.previous = nn.ModuleList(
            nn.Embedding(level, dim) for level in levels[:-1]
        ) if self.chained else nn.ModuleList()
        basis, running = [], 1
        for level in reversed(levels):
            basis.append(running)
            running *= level
        self.codebook = running
        self.register_buffer("basis", torch.tensor(list(reversed(basis)), dtype=torch.long))

    def ids_to_digits(self, token_ids: torch.Tensor) -> torch.Tensor:
        if torch.any(token_ids < 0) or torch.any(token_ids >= self.codebook):
            raise ValueError("token id outside chained-digit codebook")
        levels = torch.tensor(self.levels, device=token_ids.device)
        return (token_ids.unsqueeze(-1) // self.basis) % levels

    def digits_to_ids(self, digits: torch.Tensor) -> torch.Tensor:
        return (digits.long() * self.basis).sum(dim=-1)

    @staticmethod
    def _rowwise_sample(
        logits: torch.Tensor,
        row_seeds: torch.Tensor,
        *,
        salt: int,
        categorical_rng: str = "legacy_lcg",
    ) -> torch.Tensor:
        if categorical_rng == "torch_row":
            if row_seeds.ndim != 1 or len(row_seeds) != len(logits):
                raise ValueError("row_seeds must align to logits")
            # Independent class/slot uniforms from a standard torch generator.
            # One seed per row preserves batch-order/composition invariance.
            # Hash the row and digit/step salt to avoid overlapping substreams.
            uniforms = []
            for seed in row_seeds.detach().cpu().tolist():
                seed_bytes = hashlib.blake2b(
                    f"dlm_categorical_v1:{int(seed)}:{int(salt)}".encode(),
                    digest_size=8,
                ).digest()
                generator = torch.Generator(device=logits.device)
                generator.manual_seed(int.from_bytes(seed_bytes, "little"))
                uniforms.append(torch.rand(
                    logits.shape[1:], device=logits.device,
                    dtype=torch.float32, generator=generator,
                ))
            uniform = torch.stack(uniforms).clamp_(1e-7, 1 - 1e-7)
            gumbel = -torch.log(-torch.log(uniform))
            return (logits.float() + gumbel).argmax(dim=-1)
        if categorical_rng != "legacy_lcg":
            raise ValueError(f"unknown categorical RNG: {categorical_rng}")
        # Historical replay only: this affine construction correlates class
        # noise and does NOT sample the intended categorical distribution.
        # Keep the exact old path selectable for paired diagnosis/provenance.
        # Stateless per-(row,slot,class) Gumbel noise.  Unlike one Generator and
        # multinomial call per row, this has no host synchronization or O(batch)
        # kernel-launch loop and remains invariant to batch order/composition.
        modulus = 2_147_483_647
        batch, slots, classes = logits.shape
        row = row_seeds.long().remainder(modulus).view(batch, 1, 1)
        slot = torch.arange(slots, device=logits.device, dtype=torch.long).view(1, slots, 1)
        category = torch.arange(classes, device=logits.device, dtype=torch.long).view(1, 1, classes)
        state = (
            row
            + (slot + 1) * 73_856_093
            + (category + 1) * 19_349_663
            + (int(salt) + 1) * 83_492_791
        ).remainder(modulus)
        state = (state * 48_271 + 1).remainder(modulus)
        state = (state * 48_271 + 1).remainder(modulus)
        uniform = ((state.float() + 0.5) / modulus).clamp_(1e-7, 1 - 1e-7)
        gumbel = -torch.log(-torch.log(uniform))
        return (logits.float() + gumbel).argmax(dim=-1)

    def guided_sample(
        self,
        conditional_hidden: torch.Tensor,
        unconditional_hidden: torch.Tensor,
        *,
        guidance_scale: float,
        row_seeds: torch.Tensor,
        sample_step: int = 0,
        categorical_rng: str = "legacy_lcg",
        sampling_mode: str = "categorical",
    ) -> DigitPrediction:
        """Sample one mixed-radix token from classifier-free guided logits.

        A chained FSQ head cannot guide each digit with two independent calls:
        later logits depend on the earlier sampled digits.  This method samples
        once from the guided logits and feeds that exact digit into both the
        conditional and unconditional chain states.
        """

        if conditional_hidden.shape != unconditional_hidden.shape:
            raise ValueError("conditional and unconditional hidden states must align")
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError("guidance scale must be finite and non-negative")
        if row_seeds.ndim != 1 or len(row_seeds) != len(conditional_hidden):
            raise ValueError("row_seeds must contain one seed per hidden-state row")
        if sampling_mode not in ("categorical", "greedy"):
            raise ValueError(f"unknown sampling mode: {sampling_mode}")

        conditional_state = conditional_hidden
        unconditional_state = unconditional_hidden
        logits_out, digits_out = [], []
        confidence = torch.zeros(
            conditional_hidden.shape[:2],
            device=conditional_hidden.device,
            dtype=torch.float32,
        )
        for index, readout in enumerate(self.readouts):
            conditional_logits = readout(conditional_state)
            unconditional_logits = readout(unconditional_state)
            logits = unconditional_logits + guidance_scale * (
                conditional_logits - unconditional_logits
            )
            if sampling_mode == "greedy":
                digit = logits.argmax(dim=-1)
            else:
                digit = self._rowwise_sample(
                    logits,
                    row_seeds,
                    salt=sample_step * len(self.levels) + index,
                    categorical_rng=categorical_rng,
                )
            confidence = confidence + logits.float().log_softmax(dim=-1).gather(
                -1, digit.unsqueeze(-1)
            ).squeeze(-1)
            logits_out.append(logits)
            digits_out.append(digit)
            if self.chained and index < len(self.previous):
                previous = self.previous[index](digit)
                conditional_state = conditional_state + previous
                unconditional_state = unconditional_state + previous

        digits = torch.stack(digits_out, dim=-1)
        return DigitPrediction(
            logits_out,
            digits,
            self.digits_to_ids(digits),
            confidence,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        target_ids: torch.Tensor | None = None,
        sample: bool = False,
        soft_conditioning: bool = False,
        straight_through: bool = False,
        paired_noise_size: int | None = None,
        straight_through_temperature: float = 1.0,
        generator: torch.Generator | None = None,
        row_seeds: torch.Tensor | None = None,
        sample_step: int = 0,
        categorical_rng: str = "legacy_lcg",
    ) -> DigitPrediction:
        if soft_conditioning and (target_ids is not None or sample or straight_through):
            raise ValueError(
                "soft digit conditioning cannot use target ids or stochastic sampling"
            )
        if straight_through and (target_ids is not None or sample):
            raise ValueError(
                "straight-through digit conditioning cannot use target ids or sampling"
            )
        if straight_through_temperature <= 0:
            raise ValueError("straight-through temperature must be positive")
        if paired_noise_size is not None:
            if not straight_through:
                raise ValueError("paired noise is only defined for straight-through digits")
            if paired_noise_size < 1 or hidden.shape[0] != 2 * paired_noise_size:
                raise ValueError(
                    "paired noise requires a batch containing aligned perturb/control halves"
                )
        target = None if target_ids is None else self.ids_to_digits(target_ids)
        state = hidden
        logits_out, digits_out, confidence = [], [], torch.zeros(
            hidden.shape[:2], device=hidden.device, dtype=torch.float32
        )
        expected_codes = []
        for index, readout in enumerate(self.readouts):
            logits = readout(state)
            probabilities = None
            conditioning_weights = None
            if soft_conditioning:
                probabilities = logits.float().softmax(dim=-1)
                digit = probabilities.argmax(dim=-1)
                conditioning_weights = probabilities
                digit_values = torch.arange(
                    self.levels[index], device=logits.device, dtype=torch.float32
                )
                expected_digit = (probabilities * digit_values).sum(dim=-1)
                half_width = self.levels[index] // 2
                expected_codes.append(
                    (expected_digit - float(half_width)) / float(half_width)
                )
            elif straight_through:
                noise_rows = (
                    paired_noise_size
                    if paired_noise_size is not None
                    else int(logits.shape[0])
                )
                uniform = torch.rand(
                    (noise_rows, logits.shape[1], logits.shape[2]),
                    device=logits.device,
                    dtype=torch.float32,
                    generator=generator,
                ).clamp_(1e-7, 1 - 1e-7)
                gumbel = -torch.log(-torch.log(uniform))
                if paired_noise_size is not None:
                    gumbel = torch.cat([gumbel, gumbel], dim=0)
                probabilities = (
                    (logits.float() + gumbel) / straight_through_temperature
                ).softmax(dim=-1)
                digit = probabilities.argmax(dim=-1)
                hard = F.one_hot(
                    digit, num_classes=self.levels[index]
                ).to(probabilities.dtype)
                conditioning_weights = hard - probabilities.detach() + probabilities
                digit_values = torch.arange(
                    self.levels[index], device=logits.device, dtype=torch.float32
                )
                expected_digit = (
                    conditioning_weights * digit_values
                ).sum(dim=-1)
                half_width = self.levels[index] // 2
                expected_codes.append(
                    (expected_digit - float(half_width)) / float(half_width)
                )
            elif target is not None:
                digit = target[..., index]
            elif sample:
                if row_seeds is None:
                    raise ValueError("row_seeds are required for stable sampling")
                digit = self._rowwise_sample(
                    logits, row_seeds, salt=sample_step * len(self.levels) + index,
                    categorical_rng=categorical_rng,
                )
            else:
                digit = logits.argmax(dim=-1)
            confidence = confidence + logits.float().log_softmax(dim=-1).gather(
                -1, digit.unsqueeze(-1)
            ).squeeze(-1)
            logits_out.append(logits)
            digits_out.append(digit)
            if self.chained and index < len(self.previous):
                if conditioning_weights is None:
                    previous = self.previous[index](digit)
                else:
                    previous = torch.matmul(
                        conditioning_weights,
                        self.previous[index].weight.float(),
                    ).to(state.dtype)
                state = state + previous
        digits = torch.stack(digits_out, dim=-1)
        expected = (
            torch.stack(expected_codes, dim=-1)
            if soft_conditioning or straight_through
            else None
        )
        return DigitPrediction(
            logits_out,
            digits,
            self.digits_to_ids(digits),
            confidence,
            expected,
        )


class V2MaskedDLM(nn.Module):
    """Masked discrete diffusion conditioned on Morgan and reference tokens."""

    def __init__(
        self,
        *,
        codebook: int,
        levels: list[int],
        slots: int,
        morgan_bits: int,
        scalar_features: int,
        reference_dim: int,
        dim: int = 256,
        heads: int = 4,
        blocks: int = 6,
        morgan_tokens: int = 4,
        compound_bottleneck: int = 0,
        digit_head: str = "chained",
        separate_effect_path: bool = False,
        unimol_dim: int = 512,
        unimol_query_tokens: int = 4,
        control_slots: int = 0,
        control_dz: int = 8,
        guidance_scope: str = "all",
    ) -> None:
        super().__init__()
        if math.prod(levels) != codebook:
            raise ValueError("levels do not multiply to codebook")
        if digit_head not in ("independent", "chained"):
            raise ValueError("digit_head must be 'independent' or 'chained'")
        if guidance_scope not in ("all", "perturbation"):
            raise ValueError("guidance_scope must be 'all' or 'perturbation'")
        # "all" replaces every condition token with a learned null, so guidance
        # amplifies the reference/plate pathway together with the molecule.
        # "perturbation" drops only compound and dose/time, replacing them with
        # the observed vehicle control, and keeps the reference tokens intact,
        # so the guided direction is "this molecule vs vehicle on the same plate".
        self.guidance_scope = guidance_scope
        self.codebook = codebook
        self.mask_id = codebook
        self.slots = slots
        self.morgan_tokens = morgan_tokens
        self.compound_bottleneck = int(compound_bottleneck)
        self.scalar_features = scalar_features
        self.separate_effect_path = bool(separate_effect_path)
        self.unimol_query_tokens = int(unimol_query_tokens)
        if self.separate_effect_path and scalar_features != 5:
            raise ValueError("separate effect path requires the five-scalar contract")
        if self.separate_effect_path and self.unimol_query_tokens < 1:
            raise ValueError("separate effect path requires Uni-Mol query tokens")
        self.token = nn.Embedding(codebook + 1, dim)
        self.slot_position = nn.Parameter(torch.randn(slots, dim) / math.sqrt(dim))
        compound_hidden = self.compound_bottleneck or dim
        if compound_hidden < 1:
            raise ValueError("compound bottleneck must be non-negative")
        self.compound = nn.Sequential(
            nn.Linear(morgan_bits, compound_hidden),
            nn.GELU(),
            nn.Linear(compound_hidden, dim * morgan_tokens),
        )
        self.scalars = nn.Sequential(
            nn.Linear(scalar_features, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.reference_projection = nn.Linear(reference_dim, dim)
        # Frozen absolute-control-state slots.  ``control_slots=0`` keeps this
        # module absent so an existing checkpoint loads and behaves bitwise as
        # before.  The slot bank is ordered -- the tokenizer's decoder adds its
        # own slot position -- so without a position embedding the memory would
        # degenerate into a permutation-invariant set and slot identity is lost.
        self.control_slots = int(control_slots)
        if self.control_slots:
            self.control_projection = nn.Linear(int(control_dz), dim)
            self.control_position = nn.Parameter(
                torch.randn(self.control_slots, dim) / math.sqrt(dim)
            )
        self.null_condition = nn.Parameter(torch.randn(1, 1, dim) / math.sqrt(dim))
        if self.guidance_scope == "perturbation":
            # Never read in this scope: the unconditional branch is the observed
            # vehicle, not a learned null.  Kept as a buffer-shaped parameter so
            # checkpoints stay loadable, but hidden from the optimizer and DDP.
            self.null_condition.requires_grad_(False)
        if self.separate_effect_path:
            # In V3 classifier-free dropout removes only perturbation effect.
            # Keep the historical key loadable without exposing an unused DDP
            # parameter to the optimizer.
            self.null_condition.requires_grad_(False)
            self.effect_compound = nn.Sequential(
                nn.Linear(morgan_bits, compound_hidden),
                nn.GELU(),
                nn.Linear(compound_hidden, dim * morgan_tokens),
            )
            self.unimol_cls_projection = nn.Linear(unimol_dim, dim)
            self.unimol_atom_projection = nn.Linear(unimol_dim, dim)
            self.unimol_queries = nn.Parameter(
                torch.randn(self.unimol_query_tokens, dim) / math.sqrt(dim)
            )
            self.unimol_query_norm = nn.LayerNorm(dim)
            self.unimol_memory_norm = nn.LayerNorm(dim)
            self.unimol_attention = nn.MultiheadAttention(
                dim, heads, batch_first=True
            )
            self.effect_film = nn.Sequential(
                nn.Linear(4, dim), nn.SiLU(), nn.Linear(dim, 2 * dim)
            )
            nn.init.zeros_(self.effect_film[-1].weight)
            nn.init.zeros_(self.effect_film[-1].bias)
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(
            DLMBlock(dim, heads, effect_path=self.separate_effect_path)
            for _ in range(blocks)
        )
        self.output_norm = nn.LayerNorm(dim)
        self.digit_head = digit_head
        self.head = ChainedDigitHead(dim, levels, chained=digit_head == "chained")

    def initialize_effect_from_base(self) -> None:
        """Seed the V3 Morgan effect encoder from the warm-started V2 encoder."""

        if not self.separate_effect_path:
            raise RuntimeError("effect initialization requires separate_effect_path")
        self.effect_compound.load_state_dict(self.compound.state_dict(), strict=True)
        for block in self.blocks:
            block.effect_norm.load_state_dict(block.cross_norm.state_dict())
            block.effect_memory_norm.load_state_dict(block.memory_norm.state_dict())
            block.effect_attention.load_state_dict(
                block.cross_attention.state_dict(), strict=True
            )

    @staticmethod
    def _control_scalars(scalars: torch.Tensor) -> torch.Tensor:
        output = torch.zeros_like(scalars)
        output[:, 1] = 1.0
        output[:, 2:4] = scalars[:, 2:4]
        output[:, 4] = 1.0
        return output

    def _effect_memory(
        self,
        morgan: torch.Tensor,
        scalars: torch.Tensor,
        unimol_cls: torch.Tensor,
        unimol_atoms: torch.Tensor,
        unimol_atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch = morgan.shape[0]
        if unimol_cls.shape[:1] != (batch,) or unimol_atoms.shape[:1] != (batch,):
            raise ValueError("Uni-Mol features do not align with the DLM batch")
        if unimol_atom_mask.shape != unimol_atoms.shape[:2]:
            raise ValueError("Uni-Mol atom mask does not align with atom features")
        morgan_tokens = self.effect_compound(morgan.float()).view(
            batch, self.morgan_tokens, -1
        )
        cls = self.unimol_cls_projection(unimol_cls.float())
        atom = self.unimol_atom_projection(unimol_atoms.float())
        memory = torch.cat([cls.unsqueeze(1), atom], dim=1)
        valid = torch.cat(
            [
                torch.ones(batch, 1, dtype=torch.bool, device=morgan.device),
                unimol_atom_mask.bool(),
            ],
            dim=1,
        )
        query = self.unimol_queries.unsqueeze(0).expand(batch, -1, -1)
        query = query + cls.unsqueeze(1)
        pooled = query + self.unimol_attention(
            self.unimol_query_norm(query),
            self.unimol_memory_norm(memory),
            self.unimol_memory_norm(memory),
            key_padding_mask=~valid,
            need_weights=False,
        )[0]
        effect = torch.cat([morgan_tokens, pooled], dim=1)
        scale, shift = self.effect_film(scalars[:, :4].float()).chunk(2, dim=-1)
        return effect * (1.0 + torch.tanh(scale).unsqueeze(1)) + shift.unsqueeze(1)

    def hidden(
        self,
        noisy_ids: torch.Tensor,
        t: torch.Tensor,
        morgan: torch.Tensor,
        scalars: torch.Tensor,
        reference_tokens: torch.Tensor,
        drop_condition: torch.Tensor | None = None,
        control_morgan: torch.Tensor | None = None,
        unimol_cls: torch.Tensor | None = None,
        unimol_atoms: torch.Tensor | None = None,
        unimol_atom_mask: torch.Tensor | None = None,
        control_code: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch = noisy_ids.shape[0]
        if self.control_slots and control_code is None:
            raise ValueError("control_slots>0 requires control_code")
        effect_memory = None
        effect_active = None
        if self.separate_effect_path:
            if control_morgan is None:
                raise ValueError("separate effect path requires control Morgan inputs")
            if unimol_cls is None or unimol_atoms is None or unimol_atom_mask is None:
                raise ValueError("separate effect path requires frozen Uni-Mol inputs")
            base_morgan = control_morgan
            base_scalars = self._control_scalars(scalars)
            effect_memory = self._effect_memory(
                morgan, scalars, unimol_cls, unimol_atoms, unimol_atom_mask
            )
            active = (1.0 - scalars[:, 4].float()).clamp(0.0, 1.0)
            if drop_condition is not None:
                active = active * (~drop_condition.bool()).float()
            effect_active = active.view(batch, 1, 1)
        else:
            base_morgan = morgan
            base_scalars = scalars
        compound = self.compound(base_morgan.float()).view(
            batch, self.morgan_tokens, -1
        )
        if hasattr(self, "unimol_fusion"):
            if self.separate_effect_path or unimol_cls is None:
                raise ValueError("Uni-Mol fusion requires plain DLM and chemical CLS features")
            # Only chemical descriptors enter this learned input correction.
            # Vehicle rows and perturbation-dropped rows retain the base path.
            chemical = self.unimol_fusion(unimol_cls).view_as(compound)
            active = (1.0 - scalars[:, 4].float()).clamp(0.0, 1.0).view(batch, 1, 1)
            compound = compound + chemical * active
        scalar = self.scalars(base_scalars.float()).unsqueeze(1)
        reference = self.reference_projection(reference_tokens)
        memory = torch.cat([compound, scalar, reference], dim=1)
        if drop_condition is not None and not self.separate_effect_path:
            dropped = drop_condition.bool().view(batch, 1, 1)
            if self.guidance_scope == "all":
                memory = torch.where(
                    dropped, self.null_condition.expand_as(memory), memory
                )
            elif bool(drop_condition.any()):
                if control_morgan is None:
                    raise ValueError(
                        "guidance_scope='perturbation' requires control_morgan"
                    )
                null_compound = self.compound(control_morgan.float()).view(
                    batch, self.morgan_tokens, -1
                )
                null_scalar = self.scalars(
                    self._control_scalars(scalars).float()
                ).unsqueeze(1)
                perturbation = torch.cat([compound, scalar], dim=1)
                vehicle = torch.cat([null_compound, null_scalar], dim=1)
                memory = torch.cat(
                    [torch.where(dropped, vehicle, perturbation), reference], dim=1
                )
        if self.control_slots:
            # Appended AFTER the classifier-free drop on purpose: the control
            # state is the baseline a sample is anchored to, not the thing being
            # guided, so the unconditional branch must still know which plate it
            # is generating for.
            control = self.control_projection(
                control_code.float()
            ) + self.control_position.unsqueeze(0)
            memory = torch.cat([memory, control], dim=1)
        slots = self.token(noisy_ids) + self.slot_position.unsqueeze(0)
        slots = slots + self.time(timestep_embedding(t, slots.shape[-1])).unsqueeze(1)
        for block in self.blocks:
            slots = block(slots, memory, effect_memory, effect_active)
        return self.output_norm(slots)

    def forward(
        self,
        *args,
        target_ids: torch.Tensor | None = None,
        soft_conditioning: bool = False,
        straight_through: bool = False,
        paired_noise_size: int | None = None,
        straight_through_temperature: float = 1.0,
        generator: torch.Generator | None = None,
        **kwargs,
    ) -> DigitPrediction:
        return self.head(
            self.hidden(*args, **kwargs),
            target_ids=target_ids,
            soft_conditioning=soft_conditioning,
            straight_through=straight_through,
            paired_noise_size=paired_noise_size,
            straight_through_temperature=straight_through_temperature,
            generator=generator,
        )


class V2Autoregressive(nn.Module):
    """Left-to-right model over the tokenizer's ordered 128 FSQ slots.

    Position ``i`` receives BOS for ``i=0`` or the token at ``i-1`` and
    predicts token ``i``.  The mixed-radix head then predicts the five FSQ
    digits inside that token in their original chained order.
    """

    def __init__(
        self,
        *,
        codebook: int,
        levels: list[int],
        slots: int,
        morgan_bits: int,
        scalar_features: int,
        reference_dim: int,
        dim: int = 512,
        heads: int = 8,
        blocks: int = 12,
        morgan_tokens: int = 4,
        digit_head: str = "chained",
    ) -> None:
        super().__init__()
        if math.prod(levels) != codebook:
            raise ValueError("levels do not multiply to codebook")
        if digit_head not in ("independent", "chained"):
            raise ValueError("digit_head must be 'independent' or 'chained'")
        self.codebook = int(codebook)
        self.bos_id = int(codebook)
        self.slots = int(slots)
        self.morgan_tokens = int(morgan_tokens)
        self.scalar_features = int(scalar_features)
        self.token = nn.Embedding(codebook + 1, dim)
        self.slot_position = nn.Parameter(torch.randn(slots, dim) / math.sqrt(dim))
        self.compound = nn.Sequential(
            nn.Linear(morgan_bits, dim), nn.GELU(), nn.Linear(dim, dim * morgan_tokens)
        )
        self.scalars = nn.Sequential(
            nn.Linear(scalar_features, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.reference_projection = nn.Linear(reference_dim, dim)
        self.null_condition = nn.Parameter(torch.randn(1, 1, dim) / math.sqrt(dim))
        self.blocks = nn.ModuleList(CausalARBlock(dim, heads) for _ in range(blocks))
        self.output_norm = nn.LayerNorm(dim)
        self.digit_head = digit_head
        self.head = ChainedDigitHead(dim, levels, chained=digit_head == "chained")

    def hidden(
        self,
        input_ids: torch.Tensor,
        morgan: torch.Tensor,
        scalars: torch.Tensor,
        reference_tokens: torch.Tensor,
        *,
        drop_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("AR input ids must be two-dimensional")
        batch, length = input_ids.shape
        if length < 1 or length > self.slots:
            raise ValueError(
                f"AR prefix length must be in [1,{self.slots}], got {length}"
            )
        compound = self.compound(morgan.float()).view(
            batch, self.morgan_tokens, -1
        )
        scalar = self.scalars(scalars.float()).unsqueeze(1)
        reference = self.reference_projection(reference_tokens)
        memory = torch.cat([compound, scalar, reference], dim=1)
        if drop_condition is not None:
            dropped = drop_condition.bool().view(batch, 1, 1)
            memory = torch.where(
                dropped, self.null_condition.expand_as(memory), memory
            )
        slots = self.token(input_ids) + self.slot_position[:length].unsqueeze(0)
        for block in self.blocks:
            slots = block(slots, memory)
        return self.output_norm(slots)

    def forward(
        self,
        input_ids: torch.Tensor,
        morgan: torch.Tensor,
        scalars: torch.Tensor,
        reference_tokens: torch.Tensor,
        *,
        drop_condition: torch.Tensor | None = None,
        target_ids: torch.Tensor | None = None,
    ) -> DigitPrediction:
        return self.head(
            self.hidden(
                input_ids,
                morgan,
                scalars,
                reference_tokens,
                drop_condition=drop_condition,
            ),
            target_ids=target_ids,
        )


class AdaptiveControlAutoregressive(nn.Module):
    """First-DLM conditioning stack paired with a causal token generator."""

    def __init__(
        self,
        *,
        identity_weight: torch.Tensor,
        levels: list[int],
        slots: int,
        morgan_bits: int,
        scalar_features: int,
        dim: int = 512,
        heads: int = 8,
        blocks: int = 12,
        morgan_tokens: int = 4,
        reference_tokens: int = 4,
        reference_blocks: int = 2,
        digit_head: str = "chained",
    ) -> None:
        super().__init__()
        if identity_weight.ndim != 2:
            raise ValueError("tokenizer identity weight must be two-dimensional")
        identity = nn.Embedding.from_pretrained(
            identity_weight.detach().float().clone(), freeze=True
        )
        identity_dim = int(identity_weight.shape[1])
        self.reference = ReferenceSetEncoder(
            identity,
            identity_dim=identity_dim,
            feature_dim=5,
            dim=dim,
            tokens=reference_tokens,
            heads=heads,
            blocks=reference_blocks,
        )
        self.ar = V2Autoregressive(
            codebook=math.prod(levels),
            levels=levels,
            slots=slots,
            morgan_bits=morgan_bits,
            scalar_features=scalar_features,
            reference_dim=dim,
            dim=dim,
            heads=heads,
            blocks=blocks,
            morgan_tokens=morgan_tokens,
            digit_head=digit_head,
        )

    @property
    def slots(self) -> int:
        return int(self.ar.slots)

    @property
    def bos_id(self) -> int:
        return int(self.ar.bos_id)

    def reference_tokens(
        self,
        reference_gene_ids: torch.Tensor,
        reference_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.reference(reference_gene_ids, reference_features)

    def forward(
        self,
        input_ids: torch.Tensor,
        morgan: torch.Tensor,
        scalars: torch.Tensor,
        reference_gene_ids: torch.Tensor,
        reference_features: torch.Tensor,
        *,
        drop_condition: torch.Tensor | None = None,
        target_ids: torch.Tensor | None = None,
    ) -> DigitPrediction:
        reference = self.reference_tokens(reference_gene_ids, reference_features)
        return self.ar(
            input_ids,
            morgan,
            scalars,
            reference,
            drop_condition=drop_condition,
            target_ids=target_ids,
        )


class ReferenceGainHead(nn.Module):
    """Per-gene trust in the plate control, as a function of the plate itself.

    The metric subtracts an *estimated* train plate control from both sides, so
    the optimal absolute-profile prediction is anchored on the plate's true
    baseline, not on that estimate.  How far to move from the plate control
    toward the context mean is a shrinkage weight whose sufficient statistics --
    the control count and the within-plate variance -- already reach the model
    through the pooled reference tokens.  This head turns them into a gain

        reference_effective = plate_control + g * (eb_reference - plate_control)

    with ``g = 1`` reproducing the frozen empirical-Bayes weight exactly.  The
    output layers are zero-initialised, so a fresh head is bitwise a no-op and
    only training can move it.  It is deliberately bilinear: a per-gene vector
    dotted with a per-row plate vector, so no (rows x genes x dim) tensor is
    ever formed and the full 20k-gene space stays affordable.
    """

    def __init__(self, *, identity_dim: int, dim: int, span: float = 1.0,
                 mode: str = "gene") -> None:
        super().__init__()
        # The frozen gene identity lives on the reference encoder; taking it as
        # an argument keeps it out of this module's state dict instead of
        # duplicating a 20k x 384 frozen table in every checkpoint.
        if mode not in ("gene", "plate"):
            raise ValueError("reference-gain mode must be 'gene' or 'plate'")
        self.mode = mode
        self.span = float(span)
        self.scale = dim ** -0.5
        if mode == "gene":
            self.gene = nn.Sequential(
                nn.Linear(identity_dim, dim), nn.GELU(), nn.Linear(dim, dim)
            )
            self.plate = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
            self.gene_bias = nn.Linear(dim, 1)
            nn.init.zeros_(self.plate[-1].weight)
            nn.init.zeros_(self.plate[-1].bias)
            nn.init.zeros_(self.gene_bias.weight)
            nn.init.zeros_(self.gene_bias.bias)
        else:
            # Deliberately blind to gene identity.  Two panels do not share a
            # gene vocabulary, so a gene-aware head can name the panel and fake
            # a general shrinkage rule; this arm can only use the pooled control
            # count and within-plate variance, which is the transferable signal.
            self.plate = nn.Sequential(
                nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1)
            )
            nn.init.zeros_(self.plate[-1].weight)
            nn.init.zeros_(self.plate[-1].bias)

    def forward(
        self, reference_tokens: torch.Tensor, gene_identity: torch.Tensor
    ) -> torch.Tensor:
        """(rows, genes) multiplicative gain on the eb-minus-plate offset."""

        pooled = reference_tokens.float().mean(dim=1)
        if self.mode == "plate":
            genes = gene_identity.shape[-2]
            raw = self.plate(pooled).expand(-1, genes)
            return 1.0 + self.span * torch.tanh(raw)
        gene = self.gene(gene_identity.float())
        if gene.ndim == 3:
            gene = gene[0]
        plate = self.plate(pooled)
        raw = (plate @ gene.transpose(0, 1)) * self.scale
        raw = raw + self.gene_bias(gene).squeeze(-1).unsqueeze(0)
        return 1.0 + self.span * torch.tanh(raw)


class AdaptiveControlMaskedDLM(nn.Module):
    """Direct full-token DLM with an end-to-end adaptive-control encoder.

    Unlike the original M5 trainer, this system does not load a deterministic
    slot predictor merely to obtain its reference encoder.  The tokenizer gene
    identity is copied into a frozen embedding, while the permutation-invariant
    reference pooling and masked DLM are trained jointly.
    """

    def __init__(
        self,
        *,
        identity_weight: torch.Tensor,
        levels: list[int],
        slots: int,
        morgan_bits: int,
        scalar_features: int,
        dim: int = 512,
        heads: int = 8,
        blocks: int = 12,
        morgan_tokens: int = 4,
        compound_bottleneck: int = 0,
        reference_tokens: int = 4,
        reference_blocks: int = 2,
        digit_head: str = "chained",
        separate_effect_path: bool = False,
        unimol_dim: int = 512,
        unimol_query_tokens: int = 4,
        control_slots: int = 0,
        control_dz: int = 8,
        guidance_scope: str = "all",
        reference_gain: bool = False,
        reference_gain_span: float = 1.0,
        reference_gain_mode: str = "gene",
        reference_feature_channels: tuple[int, ...] = (0, 1, 2, 3, 4),
    ) -> None:
        super().__init__()
        if identity_weight.ndim != 2:
            raise ValueError("tokenizer identity weight must be two-dimensional")
        identity = nn.Embedding.from_pretrained(
            identity_weight.detach().float().clone(), freeze=True
        )
        identity_dim = int(identity_weight.shape[1])
        # Channel 0 is the EB reference itself; when a frozen control encoder
        # supplies the same state at full gene resolution it is redundant here.
        self.reference_feature_channels = tuple(int(c) for c in reference_feature_channels)
        self.reference = ReferenceSetEncoder(
            identity,
            identity_dim=identity_dim,
            feature_dim=len(self.reference_feature_channels),
            dim=dim,
            tokens=reference_tokens,
            heads=heads,
            blocks=reference_blocks,
        )
        self.dlm = V2MaskedDLM(
            codebook=math.prod(levels),
            levels=levels,
            slots=slots,
            morgan_bits=morgan_bits,
            scalar_features=scalar_features,
            reference_dim=dim,
            dim=dim,
            heads=heads,
            blocks=blocks,
            morgan_tokens=morgan_tokens,
            compound_bottleneck=compound_bottleneck,
            digit_head=digit_head,
            separate_effect_path=separate_effect_path,
            unimol_dim=unimol_dim,
            unimol_query_tokens=unimol_query_tokens,
            control_slots=control_slots,
            control_dz=control_dz,
            guidance_scope=guidance_scope,
        )
        self.reference_gain = (
            ReferenceGainHead(
                identity_dim=identity_dim, dim=dim, span=reference_gain_span,
                mode=reference_gain_mode,
            )
            if reference_gain
            else None
        )

    def reference_gain_weights(
        self, reference_tokens: torch.Tensor, gene_ids: torch.Tensor
    ) -> torch.Tensor | None:
        if self.reference_gain is None:
            return None
        return self.reference_gain(reference_tokens, self.reference.identity(gene_ids))

    @property
    def slots(self) -> int:
        return int(self.dlm.slots)

    @property
    def mask_id(self) -> int:
        return int(self.dlm.mask_id)

    def reference_tokens(
        self,
        reference_gene_ids: torch.Tensor,
        reference_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.reference(reference_gene_ids, reference_features)

    def forward(
        self,
        noisy_ids: torch.Tensor,
        t: torch.Tensor,
        morgan: torch.Tensor,
        scalars: torch.Tensor,
        reference_gene_ids: torch.Tensor,
        reference_features: torch.Tensor,
        *,
        drop_condition: torch.Tensor | None = None,
        control_morgan: torch.Tensor | None = None,
        unimol_cls: torch.Tensor | None = None,
        unimol_atoms: torch.Tensor | None = None,
        unimol_atom_mask: torch.Tensor | None = None,
        target_ids: torch.Tensor | None = None,
        soft_conditioning: bool = False,
        straight_through: bool = False,
        paired_noise_size: int | None = None,
        straight_through_temperature: float = 1.0,
        generator: torch.Generator | None = None,
        control_code: torch.Tensor | None = None,
    ) -> DigitPrediction:
        reference = self.reference_tokens(reference_gene_ids, reference_features)
        return self.dlm(
            noisy_ids,
            t,
            morgan,
            scalars,
            reference,
            drop_condition=drop_condition,
            control_morgan=control_morgan,
            unimol_cls=unimol_cls,
            unimol_atoms=unimol_atoms,
            unimol_atom_mask=unimol_atom_mask,
            control_code=control_code,
            target_ids=target_ids,
            soft_conditioning=soft_conditioning,
            straight_through=straight_through,
            paired_noise_size=paired_noise_size,
            straight_through_temperature=straight_through_temperature,
            generator=generator,
        )


def per_sample_masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Average masked-token CE inside each row before averaging the batch."""

    if logits.shape[:-1] != targets.shape or targets.shape != mask.shape:
        raise ValueError("logits, targets and mask are not aligned")
    element = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="none",
    ).reshape_as(targets)
    count = mask.sum(dim=1).clamp_min(1)
    return (element * mask).sum(dim=1).div(count).mean()


def masked_diffusion_loss(
    model: nn.Module,
    token_ids: torch.Tensor,
    morgan: torch.Tensor,
    scalars: torch.Tensor,
    reference_tokens: torch.Tensor,
    *,
    guidance_dropout: float = 0.1,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    # DDP deliberately exposes only ``forward`` as part of its public contract;
    # custom attributes such as ``head`` and ``mask_id`` live on ``module``.
    # Keep the forward call wrapped so gradients are synchronized, but read
    # immutable metadata from the underlying model.
    core = model.module if hasattr(model, "module") else model
    if not isinstance(core, V2MaskedDLM):
        raise TypeError(f"expected V2MaskedDLM, got {type(core).__name__}")
    batch, slots = token_ids.shape
    t = torch.rand(batch, device=token_ids.device, generator=generator).clamp_min(1 / slots)
    mask = torch.rand(
        token_ids.shape, device=token_ids.device, generator=generator
    ) < t.unsqueeze(1)
    # Every row must train at least one slot.
    empty = ~mask.any(dim=1)
    if empty.any():
        mask[empty, 0] = True
    noisy = torch.where(mask, core.mask_id, token_ids)
    drop = torch.rand(batch, device=token_ids.device, generator=generator) < guidance_dropout
    prediction = model(
        noisy, t, morgan, scalars, reference_tokens,
        drop_condition=drop, target_ids=token_ids,
    )
    target_digits = core.head.ids_to_digits(token_ids)
    losses = []
    for index, logits in enumerate(prediction.logits):
        losses.append(
            per_sample_masked_cross_entropy(
                logits, target_digits[..., index], mask
            )
        )
    loss = torch.stack(losses).mean()
    return loss, {
        "loss": float(loss.detach()),
        "masked_fraction": float(mask.float().mean()),
    }


def adaptive_masked_diffusion_loss(
    model: nn.Module,
    token_ids: torch.Tensor,
    morgan: torch.Tensor,
    scalars: torch.Tensor,
    reference_gene_ids: torch.Tensor,
    reference_features: torch.Tensor,
    *,
    control_morgan: torch.Tensor | None = None,
    unimol_cls: torch.Tensor | None = None,
    unimol_atoms: torch.Tensor | None = None,
    unimol_atom_mask: torch.Tensor | None = None,
    control_code: torch.Tensor | None = None,
    guidance_dropout: float = 0.1,
    mask_schedule: str = "linear",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked-token objective for :class:`AdaptiveControlMaskedDLM`."""

    core = model.module if hasattr(model, "module") else model
    if not isinstance(core, AdaptiveControlMaskedDLM):
        raise TypeError(
            f"expected AdaptiveControlMaskedDLM, got {type(core).__name__}"
        )
    batch, slots = token_ids.shape
    if slots != core.slots:
        raise ValueError(f"token length {slots} does not match DLM slots {core.slots}")
    progress = torch.rand(batch, device=token_ids.device, generator=generator)
    t = mask_ratio_schedule(progress, mask_schedule).clamp_min(1 / slots)
    mask = torch.rand(
        token_ids.shape, device=token_ids.device, generator=generator
    ) < t.unsqueeze(1)
    empty = ~mask.any(dim=1)
    if empty.any():
        mask[empty, 0] = True
    noisy = torch.where(mask, core.mask_id, token_ids)
    drop = (
        torch.rand(batch, device=token_ids.device, generator=generator)
        < guidance_dropout
    )
    prediction = model(
        noisy,
        t,
        morgan,
        scalars,
        reference_gene_ids,
        reference_features,
        drop_condition=drop,
        control_morgan=control_morgan,
        unimol_cls=unimol_cls,
        unimol_atoms=unimol_atoms,
        unimol_atom_mask=unimol_atom_mask,
        control_code=control_code,
        target_ids=token_ids,
    )
    target_digits = core.dlm.head.ids_to_digits(token_ids)
    losses = []
    for index, logits in enumerate(prediction.logits):
        losses.append(
            per_sample_masked_cross_entropy(
                logits, target_digits[..., index], mask
            )
        )
    loss = torch.stack(losses).mean()
    return loss, {
        "loss": float(loss.detach()),
        "masked_fraction": float(mask.float().mean()),
    }


def adaptive_autoregressive_loss(
    model: nn.Module,
    token_ids: torch.Tensor,
    morgan: torch.Tensor,
    scalars: torch.Tensor,
    reference_gene_ids: torch.Tensor,
    reference_features: torch.Tensor,
    *,
    guidance_dropout: float = 0.1,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Teacher-forced next-slot loss for the first-DLM-matched AR."""

    core = model.module if hasattr(model, "module") else model
    if not isinstance(core, AdaptiveControlAutoregressive):
        raise TypeError(
            f"expected AdaptiveControlAutoregressive, got {type(core).__name__}"
        )
    batch, slots = token_ids.shape
    if slots != core.slots:
        raise ValueError(f"token length {slots} does not match AR slots {core.slots}")
    if not 0.0 <= guidance_dropout <= 1.0:
        raise ValueError("guidance dropout must be in [0,1]")
    shifted = torch.empty_like(token_ids)
    shifted[:, 0] = core.bos_id
    shifted[:, 1:] = token_ids[:, :-1]
    drop = (
        torch.rand(batch, device=token_ids.device, generator=generator)
        < guidance_dropout
    )
    prediction = model(
        shifted,
        morgan,
        scalars,
        reference_gene_ids,
        reference_features,
        drop_condition=drop,
        target_ids=token_ids,
    )
    target_digits = core.ar.head.ids_to_digits(token_ids)
    losses = []
    correct_digits = torch.zeros((), device=token_ids.device, dtype=torch.float32)
    exact_token = torch.ones_like(token_ids, dtype=torch.bool)
    for index, logits in enumerate(prediction.logits):
        target = target_digits[..., index]
        losses.append(
            F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), target.reshape(-1)
            )
        )
        predicted = logits.argmax(dim=-1)
        correct_digits = correct_digits + (predicted == target).float().mean()
        exact_token &= predicted == target
    loss = torch.stack(losses).mean()
    return loss, {
        "loss": float(loss.detach()),
        "digit_accuracy": float((correct_digits / len(losses)).detach()),
        "token_accuracy": float(exact_token.float().mean().detach()),
        "condition_dropout": float(drop.float().mean().detach()),
    }


@torch.no_grad()
def sample_autoregressive(
    model: V2Autoregressive,
    morgan: torch.Tensor,
    scalars: torch.Tensor,
    reference_tokens: torch.Tensor,
    *,
    row_seeds: torch.Tensor,
    guidance_scale: float = 1.0,
) -> torch.Tensor:
    """Ancestrally sample one ordered FSQ-token sequence per condition row."""

    if not math.isfinite(guidance_scale) or guidance_scale < 0:
        raise ValueError("guidance scale must be finite and non-negative")
    batch = int(morgan.shape[0])
    if row_seeds.ndim != 1 or len(row_seeds) != batch:
        raise ValueError("row_seeds must contain one seed per condition row")
    prefix = torch.full(
        (batch, 1), model.bos_id, dtype=torch.long, device=morgan.device
    )
    generated = []
    for slot in range(model.slots):
        hidden = model.hidden(prefix, morgan, scalars, reference_tokens)
        current = hidden[:, -1:, :]
        if guidance_scale == 1.0:
            prediction = model.head(
                current,
                sample=True,
                row_seeds=row_seeds,
                sample_step=slot,
            )
        else:
            unconditional = model.hidden(
                prefix,
                morgan,
                scalars,
                reference_tokens,
                drop_condition=torch.ones(
                    batch, dtype=torch.bool, device=morgan.device
                ),
            )[:, -1:, :]
            prediction = model.head.guided_sample(
                current,
                unconditional,
                guidance_scale=guidance_scale,
                row_seeds=row_seeds,
                sample_step=slot,
            )
        next_token = prediction.token_ids[:, 0]
        generated.append(next_token)
        if slot + 1 < model.slots:
            prefix = torch.cat([prefix, next_token.unsqueeze(1)], dim=1)
    return torch.stack(generated, dim=1)


@torch.no_grad()
def sample_confidence_first(
    model: V2MaskedDLM,
    morgan: torch.Tensor,
    scalars: torch.Tensor,
    reference_tokens: torch.Tensor,
    *,
    row_seeds: torch.Tensor,
    steps: int = 4,
    schedule: str = "linear",
    guidance_scale: float = 1.0,
    categorical_rng: str = "legacy_lcg",
    sampling_mode: str = "categorical",
    control_morgan: torch.Tensor | None = None,
    unimol_cls: torch.Tensor | None = None,
    unimol_atoms: torch.Tensor | None = None,
    unimol_atom_mask: torch.Tensor | None = None,
    control_code: torch.Tensor | None = None,
) -> torch.Tensor:
    """One stable stochastic sample per row with confidence-first revealing.

    ``guidance_scale=1`` deliberately takes the original conditional-only path
    so existing sampling remains bitwise reproducible.  Other scales combine
    conditional and learned-null logits at every FSQ digit.
    """

    if steps < 1:
        raise ValueError("steps must be positive")
    if not math.isfinite(guidance_scale) or guidance_scale < 0:
        raise ValueError("guidance scale must be finite and non-negative")
    if categorical_rng not in ("legacy_lcg", "torch_row"):
        raise ValueError(f"unknown categorical RNG: {categorical_rng}")
    if sampling_mode not in ("categorical", "greedy"):
        raise ValueError(f"unknown sampling mode: {sampling_mode}")
    batch = morgan.shape[0]
    tokens = torch.full(
        (batch, model.slots), model.mask_id, dtype=torch.long, device=morgan.device
    )
    for step in range(steps):
        masked = tokens == model.mask_id
        t = masked.float().mean(dim=1)
        effect_inputs = {
            "control_morgan": control_morgan,
            "unimol_cls": unimol_cls,
            "unimol_atoms": unimol_atoms,
            "unimol_atom_mask": unimol_atom_mask,
            # Carried in the shared kwargs so BOTH the conditional and the
            # classifier-free null call receive it.  The control state is the
            # baseline the sample is anchored to, not the thing being guided,
            # so dropping it on the null branch would make guidance pull the
            # prediction off its own plate.
            "control_code": control_code,
        }
        hidden = model.hidden(
            tokens, t, morgan, scalars, reference_tokens, **effect_inputs
        )
        if guidance_scale == 1.0:
            candidate = model.head(
                hidden, sample=sampling_mode == "categorical",
                row_seeds=row_seeds, sample_step=step,
                categorical_rng=categorical_rng,
            )
        else:
            unconditional_hidden = model.hidden(
                tokens,
                t,
                morgan,
                scalars,
                reference_tokens,
                drop_condition=torch.ones(
                    batch, dtype=torch.bool, device=morgan.device
                ),
                **effect_inputs,
            )
            candidate = model.head.guided_sample(
                hidden,
                unconditional_hidden,
                guidance_scale=guidance_scale,
                row_seeds=row_seeds,
                sample_step=step,
                categorical_rng=categorical_rng,
                sampling_mode=sampling_mode,
            )
        cumulative = scheduled_visible_tokens(
            model.slots, step + 1, steps, schedule=schedule
        )
        already = model.slots - masked.sum(dim=1)
        reveal = (cumulative - already).clamp(min=0)
        confidence = candidate.confidence.masked_fill(~masked, -torch.inf)
        for row in range(batch):
            count = min(int(reveal[row]), int(masked[row].sum()))
            if count:
                index = confidence[row].topk(count).indices
                tokens[row, index] = candidate.token_ids[row, index]
    if torch.any(tokens == model.mask_id):
        raise RuntimeError("confidence-first sampler left masked slots")
    return tokens
