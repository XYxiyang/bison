"""Slot-based profile tokenizer: one profile -> N tokens over a shared codebook.

This replaces the earlier bottleneck, which quantized a single 64-dim vector
with a uniform levels list. That is scalar quantization, not tokenization: the
product of the levels was 8**64, so the code could never be an index into a
codebook and could never be a token sequence for a language model.

Here the encoder produces N slot vectors of dimension `dz = len(levels)`, each
quantized by FSQ with a short mixed-radix list such as [8, 5, 5, 4]. The product
of the levels is the codebook size (800), so every slot collapses to one token
index and a profile becomes N tokens over a shared vocabulary.

`verify_roundtrip` must pass before any discrete number is reported: what is
scored has to be exactly what an integer token sequence can reconstruct, not the
quantized float grid that happens to sit behind it.

Both sides are gene-token based — the encoder consumes whatever genes were
measured and the decoder produces whatever genes are queried — so a different
panel is a different set of vocabulary indices, not a different weight shape.

Guards against the failure modes measured in the previous implementation
(`src/bison_tokenizer/model/flextok.py`):

  * no side information is ever broadcast-added onto the slots; the cell line is
    handled arithmetically. The old encoder added a condition vector with 10-13x
    the norm of the slots to every slot, driving their pairwise cosine to 0.994
    and collapsing 512 slots onto one direction (measured slot-deviation energy
    8.8e-6).
  * slots are initialised at unit scale, not std=0.02, which is why the old slot
    bank never moved from its initialisation.
  * the only bounding at the bottleneck is FSQ's tanh. The old LayerNorm forced
    every slot onto a fixed radius and destroyed all magnitude information.
  * `slot_diagnostics` measures the exact quantities that caught the old bug and
    the training runner refuses to report a run that collapsed.
"""

from __future__ import annotations

import math

import numpy as np

import torch
from torch import nn


class FSQTokens(nn.Module):
    """FSQ over a mixed-radix levels list; one slot -> one token index."""

    def __init__(self, levels: list[int], round_codes: bool = True, eps: float = 1e-3) -> None:
        super().__init__()
        if len(levels) < 2:
            raise ValueError(f"levels list too short: {levels}")
        self.levels = list(levels)
        self.round_codes = round_codes
        self.dz = len(levels)
        self.codebook_size = math.prod(levels)
        self.bits_per_token = math.log2(self.codebook_size)

        half_l = [(n - 1) * (1 - eps) / 2 for n in levels]
        offset = [0.5 if n % 2 == 0 else 0.0 for n in levels]
        shift = [math.tan(o / h) if o else 0.0 for o, h in zip(offset, half_l)]
        self.register_buffer("half_l", torch.tensor(half_l), persistent=False)
        self.register_buffer("offset", torch.tensor(offset), persistent=False)
        self.register_buffer("shift", torch.tensor(shift), persistent=False)
        self.register_buffer("half_width", torch.tensor([n // 2 for n in levels]), persistent=False)
        # Mixed-radix place values, most significant first.
        basis = []
        running = 1
        for n in reversed(levels):
            basis.append(running)
            running *= n
        self.register_buffer(
            "basis", torch.tensor(list(reversed(basis)), dtype=torch.long), persistent=False
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        bounded = torch.tanh(z + self.shift) * self.half_l - self.offset
        if self.round_codes:
            bounded = bounded + (torch.round(bounded) - bounded).detach()
        return bounded / self.half_width

    def indices(self, normalized: torch.Tensor) -> torch.Tensor:
        """(..., dz) normalized codes -> (...) integer token indices.

        The shift is `half_width = L // 2`, not `(L - 1) // 2`. For an even L the
        two differ, and `forward` emits codes in `{-L//2, ..., L//2 - 1}` (for
        L=8: -4..3), so the smaller shift produced digit -1, which the clamp then
        folded onto 0 — a non-injective map that silently merged two levels of
        every even dimension. `[8,5,5,4]` could then only express 7*5*5*3 = 525
        of its 800 indices. Odd L was unaffected because the two expressions
        coincide there.
        """
        levels = torch.tensor(self.levels, device=normalized.device)
        half_width = self.half_width.to(normalized.device)
        basis = self.basis.to(normalized.device)
        digits = (torch.round(normalized * half_width) + half_width).long()
        if torch.any(digits < 0) or torch.any(digits >= levels):
            raise RuntimeError(f"FSQ digit out of range: {digits.min()}..{digits.max()}")
        return (digits * basis).sum(dim=-1)

    def from_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """(...) token indices -> (..., dz) normalized codes.

        Out-of-range ids raise instead of wrapping. Mixed-radix decoding is
        modular, so -1 silently became 799 and 800 became 0 — harmless while the
        only ids come from `indices()`, and a silent corruption the moment a
        language model emits ids of its own.
        """
        if int(indices.min()) < 0 or int(indices.max()) >= self.codebook_size:
            raise RuntimeError(
                f"token id out of range [0,{self.codebook_size}): "
                f"{int(indices.min())}..{int(indices.max())}"
            )
        levels = torch.tensor(self.levels, device=indices.device)
        basis = self.basis.to(indices.device)
        half_width = self.half_width.to(indices.device)
        digits = (indices.unsqueeze(-1) // basis) % levels
        return (digits - half_width).float() / half_width


@torch.no_grad()
def verify_roundtrip(quantizer: FSQTokens, samples: int = 200_000, device="cpu") -> dict:
    """Assert code -> token index -> code is lossless, two independent ways.

    (1) enumerate the whole codebook and require every index to survive;
    (2) push random pre-activations through `forward` and require the codes the
        model actually emits to survive. (1) alone would have missed nothing
        here, but (2) is the one that matters: it checks the reachable set.
    """
    quantizer = quantizer.to(device)
    index = torch.arange(quantizer.codebook_size, device=device)
    if not torch.equal(quantizer.indices(quantizer.from_indices(index)), index):
        raise RuntimeError("FSQ codebook enumeration failed to round-trip")

    z = torch.randn(samples, quantizer.dz, device=device) * 4.0
    code = quantizer(z)
    recovered = quantizer.from_indices(quantizer.indices(code))
    if not torch.allclose(recovered, code, atol=1e-6):
        raise RuntimeError("FSQ emitted codes failed to round-trip")
    reachable = int(quantizer.indices(code).unique().numel())
    return {"codebook_size": quantizer.codebook_size, "reachable_from_forward": reachable}


class Block(nn.Module):
    """Pre-norm cross- or self-attention followed by an MLP, both residual.

    Normalisation lives inside the residual branches, never on the value handed
    to the quantizer.
    """

    def __init__(self, dim: int, heads: int, expansion: int = 4) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, expansion * dim), nn.GELU(), nn.Linear(expansion * dim, dim)
        )

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None = None) -> torch.Tensor:
        q = self.norm_q(x)
        kv = q if memory is None else self.norm_kv(memory)
        x = x + self.attention(q, kv, kv, need_weights=False)[0]
        return x + self.mlp(self.norm_mlp(x))


class GeneTokens(nn.Module):
    """One token per measured gene: identity embedding plus its value.

    Optionally each gene also carries a per-row *side* vector describing its
    control reference -- see `side_channels`.  Without it the decoder's query for
    gene g is `identity[g]` alone, identical for every row in the batch, so the
    only per-row information the decoder has is the code.  Anything the code does
    not carry (notably the plate offset) then has to be removed from the target
    by an offline subtraction, which is what a fitted shrinkage scalar is for.
    Handing the reference to both towers instead lets the model learn that
    weighting per gene, and the scalar disappears from the data pipeline.
    """

    def __init__(
        self,
        n_vocab: int,
        dim: int,
        value_dim: int = 64,
        identity: nn.Module | None = None,
        side_channels: int = 0,
    ) -> None:
        super().__init__()
        # An externally supplied identity module lets the exact same encoder and
        # decoder consume the zero-shot semantic identity used by HVG Core.  The
        # default remains byte-for-byte compatible with existing call sites.
        self.identity = identity if identity is not None else nn.Embedding(n_vocab, dim)
        self.value = nn.Sequential(
            nn.Linear(1, value_dim), nn.GELU(), nn.Linear(value_dim, value_dim)
        )
        self.merge = nn.Linear(dim + value_dim, dim)
        # Two projections, not one: on the encoder side the reference says how
        # much of the observed value is artefact, on the decoder side it is a
        # correction to emit. Zero-initialised, so an untrained side path leaves
        # the model bit-identical to the historical one and a canary can assert
        # that equivalence before any budget is spent.
        self.side_channels = side_channels
        # `nn.Linear.__init__` draws from the global RNG before we zero it, which
        # would shift every parameter created after this point and break the
        # bit-identical canary against the historical run. Fork the stream so the
        # side path costs exactly zero random draws.
        with torch.random.fork_rng(devices=[]):
            self.side_in = nn.Linear(side_channels, dim) if side_channels else None
            self.side_out = nn.Linear(side_channels, dim) if side_channels else None
        for projection in (self.side_in, self.side_out):
            if projection is not None:
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)

    def _side(self, projection, side: torch.Tensor | None, where: str):
        if side is None:
            return None
        if projection is None:
            raise RuntimeError(f"{where}: side given but this model has no side channel")
        if side.shape[-1] != self.side_channels:
            raise ValueError(
                f"{where}: side has {side.shape[-1]} channels, expected {self.side_channels}"
            )
        return projection(side)

    def forward(
        self, gene_ids: torch.Tensor, values: torch.Tensor, side: torch.Tensor | None = None
    ) -> torch.Tensor:
        identity = self.identity(gene_ids)
        if identity.dim() == 2:
            identity = identity.unsqueeze(0).expand(values.shape[0], -1, -1)
        token = self.merge(torch.cat([identity, self.value(values.unsqueeze(-1))], dim=-1))
        projected = self._side(self.side_in, side, "GeneTokens.forward")
        return token if projected is None else token + projected

    def query(
        self, query_ids: torch.Tensor, batch: int, side: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Decoder-side gene queries, per row once `side` is supplied."""
        queries = self.identity(query_ids)
        if queries.dim() == 2:
            queries = queries.unsqueeze(0).expand(batch, -1, -1)
        projected = self._side(self.side_out, side, "GeneTokens.query")
        return queries if projected is None else queries + projected


class SlotTokenizer(nn.Module):
    def __init__(
        self,
        *,
        n_vocab: int,
        n_slots: int,
        levels: list[int] | None,
        dim: int = 384,
        heads: int = 6,
        encoder_blocks: int = 2,
        encoder_self_blocks: int = 0,
        decoder_blocks: int = 4,
        round_codes: bool = True,
        dz: int | None = None,
        heteroscedastic: bool = False,
        gene_identity: nn.Module | None = None,
        side_channels: int = 0,
    ) -> None:
        super().__init__()
        self.n_slots = n_slots
        self.quantizer = FSQTokens(levels, round_codes) if levels else None
        # The continuous control must have the same slot width as the quantized
        # run it is compared against, so that rounding is the only difference.
        self.dz = self.quantizer.dz if self.quantizer else (dz if dz else 8)

        self.side_channels = side_channels
        self.genes = GeneTokens(
            n_vocab, dim, identity=gene_identity, side_channels=side_channels
        )
        # Unit scale: the old bank was initialised at std=0.02, giving slots a
        # norm of ~0.45 that anything added to them immediately dominated.
        self.slots = nn.Parameter(torch.randn(n_slots, dim) / math.sqrt(dim))
        self.encoder_cross = nn.ModuleList(Block(dim, heads) for _ in range(encoder_blocks))
        # Slot-to-slot self-attention is OFF by default because it collapses the
        # slots. Measured at 3k steps with 32 slots: with it, slot deviation
        # energy 0.0007 and 1 of 800 codes used; without it, 0.6214 and 130 of
        # 800. When slots are similar their attention over each other is near
        # uniform, so its output approaches their mean and the residual pulls
        # them closer still. The continuous path escapes that loop by gradient
        # descent; the quantized path cannot, because once every slot lands on
        # the same code the decoder gets no signal to tell them apart. This is
        # the same end state as the previous implementation's broadcast-condition
        # bug, reached by a different route.
        self.encoder_self = nn.ModuleList(Block(dim, heads) for _ in range(encoder_self_blocks))
        self.to_code = nn.Linear(dim, self.dz)

        self.from_code = nn.Linear(self.dz, dim)
        self.slot_position = nn.Parameter(torch.randn(n_slots, dim) / math.sqrt(dim))
        self.decoder_cross = nn.ModuleList(Block(dim, heads) for _ in range(decoder_blocks))
        self.readout_norm = nn.LayerNorm(dim)
        # With `heteroscedastic` the readout emits a per-gene log-variance
        # alongside the mean, so the loss can learn which genes it cannot
        # predict instead of being told by a fixed train-time SNR split. Off by
        # default: `decode` has ten call sites and every existing checkpoint has
        # a one-channel readout, so the second channel is opt-in and `decode`
        # still returns the mean alone unless asked for both.
        self.heteroscedastic = heteroscedastic
        self.readout = nn.Linear(dim, 2 if heteroscedastic else 1)

    def _active_slot_count(self, n_slots: int | None) -> int:
        active = self.n_slots if n_slots is None else int(n_slots)
        if not 1 <= active <= self.n_slots:
            raise ValueError(f"n_slots must be in [1,{self.n_slots}], got {active}")
        if active < self.n_slots and self.encoder_self:
            raise RuntimeError(
                "nested prefixes require encoder_self_blocks=0; slot self-attention "
                "would make an early token depend on later slots"
            )
        return active

    def encode(
        self,
        gene_ids: torch.Tensor,
        values: torch.Tensor,
        return_slots: bool = False,
        *,
        n_slots: int | None = None,
        side: torch.Tensor | None = None,
    ):
        tokens = self.genes(gene_ids, values, side)
        active = self._active_slot_count(n_slots)
        slots = self.slots[:active].unsqueeze(0).expand(values.shape[0], -1, -1)
        for depth, cross in enumerate(self.encoder_cross):
            slots = cross(slots, tokens)
            if depth < len(self.encoder_self):
                slots = self.encoder_self[depth](slots)
        code = self.to_code(slots)  # no normalisation here, by design
        quantized = self.quantizer(code) if self.quantizer else code
        # `slots` is the d_model representation, `code` the dz projection before
        # quantization: collapse can happen at either, and they need separate
        # diagnostics to tell an architectural failure from a quantizer failure.
        return (quantized, slots, code) if return_slots else quantized

    def decode(
        self,
        code: torch.Tensor,
        query_ids: torch.Tensor,
        return_log_variance: bool = False,
        *,
        side: torch.Tensor | None = None,
    ):
        if code.ndim != 3:
            raise ValueError(f"code must be (batch, slots, dimensions), got {tuple(code.shape)}")
        active = self._active_slot_count(int(code.shape[1]))
        memory = self.from_code(code) + self.slot_position[:active]
        queries = self.genes.query(query_ids, code.shape[0], side)
        for block in self.decoder_cross:
            queries = block(queries, memory)
        output = self.readout(self.readout_norm(queries))
        if not self.heteroscedastic:
            if return_log_variance:
                raise RuntimeError("this tokenizer has no log-variance channel")
            return output.squeeze(-1)
        mean, log_variance = output.unbind(dim=-1)
        return (mean, log_variance) if return_log_variance else mean

    def forward(
        self,
        gene_ids: torch.Tensor,
        values: torch.Tensor,
        query_ids: torch.Tensor,
        return_log_variance: bool = False,
        *,
        n_slots: int | None = None,
        code_threshold: float | None = None,
        side: torch.Tensor | None = None,
    ):
        # DDP has to drive a full iteration through `__call__`, so the variance
        # channel is reached from here rather than by calling `decode` directly.
        if code_threshold is None:
            return self.decode(
                self.encode(gene_ids, values, n_slots=n_slots, side=side).float(),
                query_ids,
                return_log_variance,
                side=side,
            )
        # Same barrier as the panel-conditioned subclass: rounding is
        # straight-through, so the encoder is rewarded for driving |code| past
        # the flat part of tanh, where the gradient dies and the slot can never
        # come back. Both classes need it -- the panel-token ablation trains
        # through this path, and a barrier only the subclass has is a barrier
        # that silently does nothing here.
        quantized, _, code = self.encode(
            gene_ids, values, return_slots=True, n_slots=n_slots, side=side
        )
        output = self.decode(quantized.float(), query_ids, return_log_variance, side=side)
        excess = (code.abs() - code_threshold).clamp(min=0)
        return output, (excess ** 2).mean(), code.detach().abs().mean()


class ProgressiveResidualTokenizer(nn.Module):
    """Successive-refinement profile tokenizer with additive reconstructions.

    ``SlotTokenizer`` spends its entire rate in one pass.  This model keeps the
    same gene-token, attention and FSQ machinery, but exposes the rate as a
    sequence of independently decodable prefixes.  Stage zero reconstructs the
    input residual profile.  Every later stage encodes the *reconstruction
    error* left by the preceding prefix and adds a correction::

        error_k = values - stop_gradient(sum_{j < k} correction_j)

    The stop-gradient is deliberate.  It gives every stage a stationary target
    for one forward pass and prevents a later stage from teaching an earlier
    stage to manufacture an easier residual.  Prefix reconstruction losses are
    still allowed to update the shared encoder/decoder, so the whole model can
    be fine-tuned jointly after a base-stage warm start.

    The FSQ codebook and attention weights are shared across stages.  Only the
    learned slot queries and decoder slot positions are stage-specific.  This
    keeps a four-stage model close to the parameter count of a flat model and
    makes matched-rate ``flat K`` versus ``4 x K/4`` comparisons meaningful.

    Codes have shape ``(batch, stages, slots_per_stage, code_dimensions)`` and
    integer token ids have shape ``(batch, stages, slots_per_stage)``.  A flat
    ``(batch, stages * slots_per_stage)`` token array is accepted by
    :meth:`codes_from_token_ids` for storage and downstream sequence models.
    """

    def __init__(
        self,
        *,
        n_vocab: int,
        n_stages: int,
        slots_per_stage: int,
        levels: list[int] | None,
        dim: int = 384,
        heads: int = 6,
        encoder_blocks: int = 2,
        encoder_self_blocks: int = 0,
        decoder_blocks: int = 4,
        round_codes: bool = True,
        dz: int | None = None,
    ) -> None:
        super().__init__()
        if n_stages < 1:
            raise ValueError(f"n_stages must be positive, got {n_stages}")
        if slots_per_stage < 1:
            raise ValueError(f"slots_per_stage must be positive, got {slots_per_stage}")
        self.n_stages = int(n_stages)
        self.slots_per_stage = int(slots_per_stage)
        self.n_slots = self.n_stages * self.slots_per_stage
        self.quantizer = FSQTokens(levels, round_codes) if levels else None
        self.dz = self.quantizer.dz if self.quantizer else (dz if dz else 8)

        self.genes = GeneTokens(n_vocab, dim)
        self.stage_slots = nn.ParameterList([
            nn.Parameter(torch.randn(self.slots_per_stage, dim) / math.sqrt(dim))
            for _ in range(self.n_stages)
        ])
        self.encoder_cross = nn.ModuleList(Block(dim, heads) for _ in range(encoder_blocks))
        self.encoder_self = nn.ModuleList(Block(dim, heads) for _ in range(encoder_self_blocks))
        self.to_code = nn.Linear(dim, self.dz)

        self.from_code = nn.Linear(self.dz, dim)
        self.stage_positions = nn.ParameterList([
            nn.Parameter(torch.randn(self.slots_per_stage, dim) / math.sqrt(dim))
            for _ in range(self.n_stages)
        ])
        # A randomly initialised additive decoder otherwise makes every extra
        # prefix multiply the output variance before it has learned an error
        # correction.  Small refinement gains preserve a usable base prefix and
        # still receive a direct gradient on the first update.
        self.stage_gains = nn.ParameterList([
            nn.Parameter(torch.tensor(1.0 if stage == 0 else 0.1))
            for stage in range(self.n_stages)
        ])
        self.decoder_cross = nn.ModuleList(Block(dim, heads) for _ in range(decoder_blocks))
        self.readout_norm = nn.LayerNorm(dim)
        self.readout = nn.Linear(dim, 1)

    @property
    def bits_per_stage(self) -> float | None:
        if self.quantizer is None:
            return None
        return self.slots_per_stage * self.quantizer.bits_per_token

    def freeze_base_stage(self) -> None:
        """Freeze stage-specific base parameters for refinement warm-up.

        Shared attention and gene parameters remain trainable.  Prefix losses
        must therefore remain enabled when this mode is used; they keep the
        decoded base prefix from drifting while the shared transform adapts.
        """

        self.stage_slots[0].requires_grad_(False)
        self.stage_positions[0].requires_grad_(False)
        self.stage_gains[0].requires_grad_(False)

    def _encode_stage(
        self, stage: int, gene_ids: torch.Tensor, values: torch.Tensor
    ) -> torch.Tensor:
        tokens = self.genes(gene_ids, values)
        slots = self.stage_slots[stage].unsqueeze(0).expand(values.shape[0], -1, -1)
        for depth, cross in enumerate(self.encoder_cross):
            slots = cross(slots, tokens)
            if depth < len(self.encoder_self):
                slots = self.encoder_self[depth](slots)
        code = self.to_code(slots)
        return self.quantizer(code) if self.quantizer else code

    def _decode_stage(
        self, stage: int, code: torch.Tensor, query_ids: torch.Tensor
    ) -> torch.Tensor:
        memory = self.from_code(code) + self.stage_positions[stage]
        queries = self.genes.identity(query_ids)
        if queries.dim() == 2:
            queries = queries.unsqueeze(0).expand(code.shape[0], -1, -1)
        for block in self.decoder_cross:
            queries = block(queries, memory)
        correction = self.readout(self.readout_norm(queries)).squeeze(-1)
        return correction * self.stage_gains[stage]

    def encode(
        self,
        gene_ids: torch.Tensor,
        values: torch.Tensor,
        *,
        max_stages: int | None = None,
        return_prefixes: bool = False,
    ):
        stages = self.n_stages if max_stages is None else int(max_stages)
        if not 1 <= stages <= self.n_stages:
            raise ValueError(f"max_stages must be in [1,{self.n_stages}], got {stages}")
        codes = []
        prefixes = []
        reconstructed = torch.zeros_like(values)
        for stage in range(stages):
            error = values - reconstructed.detach()
            code = self._encode_stage(stage, gene_ids, error)
            reconstructed = reconstructed + self._decode_stage(stage, code.float(), gene_ids)
            codes.append(code)
            prefixes.append(reconstructed)
        stacked = torch.stack(codes, dim=1)
        return (stacked, prefixes) if return_prefixes else stacked

    def decode(
        self,
        code: torch.Tensor,
        query_ids: torch.Tensor,
        *,
        return_prefixes: bool = False,
    ):
        if code.dim() != 4:
            raise ValueError(
                "progressive codes must be (batch, stages, slots, dimensions), "
                f"got {tuple(code.shape)}"
            )
        if code.shape[2] != self.slots_per_stage:
            raise ValueError(
                f"expected {self.slots_per_stage} slots/stage, got {code.shape[2]}"
            )
        if not 1 <= code.shape[1] <= self.n_stages:
            raise ValueError(f"invalid encoded stage count {code.shape[1]}")
        reconstructed = None
        prefixes = []
        for stage in range(code.shape[1]):
            correction = self._decode_stage(stage, code[:, stage].float(), query_ids)
            reconstructed = correction if reconstructed is None else reconstructed + correction
            prefixes.append(reconstructed)
        return prefixes if return_prefixes else reconstructed

    def token_indices(self, code: torch.Tensor, *, flatten: bool = False) -> torch.Tensor:
        if self.quantizer is None:
            raise RuntimeError("continuous progressive tokenizer has no token indices")
        indices = self.quantizer.indices(code)
        return indices.flatten(1, 2) if flatten else indices

    def codes_from_token_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self.quantizer is None:
            raise RuntimeError("continuous progressive tokenizer has no token indices")
        if token_ids.dim() == 2:
            if token_ids.shape[1] % self.slots_per_stage:
                raise ValueError(
                    f"flat token length {token_ids.shape[1]} is not divisible by "
                    f"{self.slots_per_stage}"
                )
            token_ids = token_ids.reshape(
                token_ids.shape[0], -1, self.slots_per_stage
            )
        if token_ids.dim() != 3:
            raise ValueError(
                "progressive token ids must be (batch, stages, slots) or flat "
                f"(batch, tokens), got {tuple(token_ids.shape)}"
            )
        if token_ids.shape[1] > self.n_stages or token_ids.shape[2] != self.slots_per_stage:
            raise ValueError(f"invalid progressive token shape {tuple(token_ids.shape)}")
        return self.quantizer.from_indices(token_ids)

    def forward(
        self,
        gene_ids: torch.Tensor,
        values: torch.Tensor,
        query_ids: torch.Tensor,
        *,
        max_stages: int | None = None,
        return_prefixes: bool = False,
    ):
        code, input_prefixes = self.encode(
            gene_ids, values, max_stages=max_stages, return_prefixes=True
        )
        if torch.equal(gene_ids, query_ids):
            return input_prefixes if return_prefixes else input_prefixes[-1]
        return self.decode(code.float(), query_ids, return_prefixes=return_prefixes)


@torch.no_grad()
def token_statistics(token_ids: torch.Tensor, codebook_size: int) -> dict:
    """Token statistics that a pooled histogram cannot provide.

    The pooled marginal entropy over all slots and all profiles is not the rate.
    If every slot emitted one fixed but distinct token, each slot would carry no
    information at all while the pooled histogram over 32 such slots still reads
    5 bits. `per_slot_entropy_bits` — each slot's entropy across profiles,
    averaged over slots — is the quantity that catches that. Neither is the true
    entropy rate, which needs a sequence model's NLL; these bound it from above.

    `token_ids` is (profiles, slots).
    """
    profiles, slots = token_ids.shape
    pooled = torch.bincount(token_ids.flatten(), minlength=codebook_size).float()
    pooled = pooled / pooled.sum()
    pooled_nz = pooled[pooled > 0]

    per_slot = []
    for j in range(slots):
        counts = torch.bincount(token_ids[:, j], minlength=codebook_size).float()
        probability = counts / counts.sum()
        nonzero = probability[probability > 0]
        per_slot.append(float(-(nonzero * nonzero.log2()).sum()))

    unique_sequences = torch.unique(token_ids, dim=0).shape[0]
    return {
        "marginal_token_entropy_bits": float(-(pooled_nz * pooled_nz.log2()).sum()),
        "per_slot_entropy_bits_mean": float(np.mean(per_slot)),
        "per_slot_entropy_bits_min": float(np.min(per_slot)),
        "per_slot_entropy_bits_max": float(np.max(per_slot)),
        "per_slot_entropy_bits": per_slot,
        "constant_slots": int(sum(1 for e in per_slot if e < 1e-6)),
        "codes_used": int((pooled > 0).sum()),
        "codebook_size": codebook_size,
        "unique_sequences": unique_sequences,
        "unique_sequence_fraction": unique_sequences / profiles,
        "sequence_collision_rate": 1.0 - unique_sequences / profiles,
    }


@torch.no_grad()
def fsq_digit_statistics(quantizer: FSQTokens, token_ids: torch.Tensor) -> list[dict]:
    """Per-FSQ-coordinate usage and boundary saturation.

    Codebook coverage can look healthy while one mixed-radix coordinate is
    pinned to a boundary.  Reporting each digit separately catches that failure
    on the exact token ids written to disk.  All leading dimensions are treated
    as observations, so the function accepts flat, slot-wise, or progressive
    token arrays.
    """

    normalized = quantizer.from_indices(token_ids)
    half_width = quantizer.half_width.to(normalized.device)
    digits = (torch.round(normalized * half_width) + half_width).long()
    output = []
    for coordinate, levels in enumerate(quantizer.levels):
        values = digits[..., coordinate].flatten()
        counts = torch.bincount(values, minlength=levels).float()
        probability = counts / counts.sum().clamp(min=1)
        nonzero = probability[probability > 0]
        boundary = (values == 0) | (values == levels - 1)
        output.append({
            "coordinate": coordinate,
            "levels": int(levels),
            "levels_used": int((counts > 0).sum()),
            "entropy_bits": float(-(nonzero * nonzero.log2()).sum()),
            "boundary_fraction": float(boundary.float().mean()),
            "minimum_digit": int(values.min()),
            "maximum_digit": int(values.max()),
        })
    return output


@torch.no_grad()
def fsq_slot_digit_statistics(quantizer: FSQTokens, token_ids: torch.Tensor) -> list[dict]:
    """Detailed FSQ digit health for every stage/slot position."""

    if token_ids.dim() == 2:
        token_ids = token_ids.unsqueeze(1)
    if token_ids.dim() != 3:
        raise ValueError(
            "token ids must be (profiles, slots) or (profiles, stages, slots), "
            f"got {tuple(token_ids.shape)}"
        )
    normalized = quantizer.from_indices(token_ids)
    half_width = quantizer.half_width.to(normalized.device)
    digits = (torch.round(normalized * half_width) + half_width).long()
    output = []
    for stage in range(token_ids.shape[1]):
        for slot in range(token_ids.shape[2]):
            coordinates = []
            for coordinate, levels in enumerate(quantizer.levels):
                values = digits[:, stage, slot, coordinate]
                counts = torch.bincount(values, minlength=levels).float()
                probability = counts / counts.sum().clamp(min=1)
                nonzero = probability[probability > 0]
                coordinates.append({
                    "coordinate": coordinate,
                    "levels": int(levels),
                    "levels_used": int((counts > 0).sum()),
                    "entropy_bits": float(-(nonzero * nonzero.log2()).sum()),
                    "boundary_fraction": float(
                        ((values == 0) | (values == levels - 1)).float().mean()
                    ),
                    "minimum_digit": int(values.min()),
                    "maximum_digit": int(values.max()),
                })
            output.append({"stage": stage, "slot": slot, "digits": coordinates})
    return output


@torch.no_grad()
def slot_diagnostics(code: torch.Tensor, max_pairs: int = 4_000_000) -> dict:
    """The two quantities that exposed the previous implementation's collapse.

    `deviation_energy` is ||code - mean_slot(code)||^2 / ||code||^2; the old
    encoder measured 8.8e-6, meaning every slot carried the same vector.
    `slot_cosine_median` was 1.0000 there.
    """
    centered = code - code.mean(dim=1, keepdim=True)
    energy = float((centered.pow(2).sum() / code.pow(2).sum().clamp(min=1e-12)))
    normalized = torch.nn.functional.normalize(code, dim=-1)
    gram = normalized @ normalized.transpose(1, 2)
    n = gram.shape[1]
    off = gram.masked_select(~torch.eye(n, dtype=torch.bool, device=gram.device))
    # `torch.quantile` refuses inputs beyond ~16M elements, and the off-diagonal
    # count is batch * n * (n - 1): 1,024 slots overflows it and killed a
    # completed 20,000-update run at its final report. Subsample instead --
    # these are collapse tripwires, and a quantile over 4M sampled pairs answers
    # "did every slot become the same vector" exactly as well as the full set.
    if off.numel() > max_pairs:
        index = torch.randint(off.numel(), (max_pairs,), device=off.device)
        off = off[index]
    return {
        "deviation_energy": energy,
        "slot_cosine_median": float(off.median()),
        "slot_cosine_p90": float(off.quantile(0.9)),
        "cosine_pairs_sampled": int(off.numel()),
    }
