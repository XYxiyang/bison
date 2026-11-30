"""Molecule-into-backbone pathways installed on the frozen-source DualViewDLM without editing historical code.

variant 'tokens': K chemistry memory tokens = MLP([morgan - vehicle, dose/time scalars]) appended to the backbone memory
                  (scalar token + 128 control tokens), scaled by a learnable gate; zero for vehicle rows and dropped conditions.
variant 'slots' : a rank-r chemistry pattern added to the slot states before every block (prefix-style injection),
                  built from the same gated input; output factors zero-initialised so the original prediction is exact at gate 0.
The original rank-32 logits field is kept unchanged as a skip path; the FieldDigitHead is untouched.
"""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

import math
from types import MethodType
import torch
from torch import nn
from workflows.molecular.config import *
from bison.models.models import timestep_embedding


class ChemistryTokens(nn.Module):
    def __init__(self, morgan_bits, dim, tokens, gate_init):
        super().__init__()
        self.tokens = tokens
        self.net = nn.Sequential(nn.Linear(morgan_bits + 4, dim), nn.GELU(), nn.Linear(dim, dim * tokens))
        self.gate = nn.Parameter(torch.full((), float(gate_init)))

    def forward(self, morgan, control_morgan, scalars, drop_condition):
        chem = morgan.float() - control_morgan.float()
        active = (1.0 - scalars[:, 4].float()).clamp(0.0, 1.0)
        if drop_condition is not None:
            active = active * (~drop_condition.bool()).float()
        x = torch.cat([chem, scalars[:, :4].float()], dim=-1)
        out = self.net(x).view(len(morgan), self.tokens, -1)
        return out * (self.gate * active).view(-1, 1, 1)


class ChemistrySlots(nn.Module):
    def __init__(self, morgan_bits, dim, slots, rank, gate_init):
        super().__init__()
        self.projection = nn.Linear(morgan_bits + 4, rank)
        self.slot_factors = nn.Parameter(torch.randn(slots, rank) / math.sqrt(rank))
        self.feature_factors = nn.Parameter(torch.zeros(rank, dim))
        self.gate = nn.Parameter(torch.full((), float(gate_init)))

    def forward(self, morgan, control_morgan, scalars, drop_condition):
        chem = morgan.float() - control_morgan.float()
        active = (1.0 - scalars[:, 4].float()).clamp(0.0, 1.0)
        if drop_condition is not None:
            active = active * (~drop_condition.bool()).float()
        coefficients = torch.tanh(self.projection(torch.cat([chem, scalars[:, :4].float()], dim=-1))) * (self.gate * active)[:, None]
        return torch.einsum('br,sr,rd->bsd', coefficients, self.slot_factors, self.feature_factors)


def patched_hidden(self, noisy_ids, t, morgan, scalars, reference_tokens, drop_condition=None, control_morgan=None,
                   unimol_cls=None, unimol_atoms=None, unimol_atom_mask=None, control_code=None):
    if any(value is not None for value in (unimol_cls, unimol_atoms, unimol_atom_mask, control_code)):
        raise ValueError('field DLM has no external chemical/control encoder')
    if noisy_ids.ndim != 2 or noisy_ids.shape[1] != self.slots:
        raise ValueError('wrong token slot shape')
    if reference_tokens.shape[0] != noisy_ids.shape[0] or morgan.shape[0] != noisy_ids.shape[0]:
        raise ValueError('unaligned DLM inputs')
    if control_morgan is None:
        raise ValueError('chemistry pathway needs the observed vehicle fingerprint')
    field = self.chemical_effect(morgan, scalars, reference_tokens, control_morgan, drop_condition)
    if getattr(self, 'chem_field_off', False):
        field = field * 0.0  # keeps the graph so every field parameter still receives a (zero) gradient
    scalar = self.scalars(self._control_scalars(scalars).float()).unsqueeze(1)
    memory = torch.cat([scalar, self.reference_projection(reference_tokens)], dim=1)
    slots = self.token(noisy_ids) + self.slot_position.unsqueeze(0)
    slots = slots + self.time(timestep_embedding(t, slots.shape[-1])).unsqueeze(1)
    injection = None
    if self.chem_variant == 'tokens':
        memory = torch.cat([memory, self.chem_pathway(morgan, control_morgan, scalars, drop_condition).to(memory.dtype)], dim=1)
    else:
        injection = self.chem_pathway(morgan, control_morgan, scalars, drop_condition).to(slots.dtype) / math.sqrt(len(self.blocks))
    for block in self.blocks:
        slots = block(slots if injection is None else slots + injection, memory)
    return torch.cat([self.output_norm(slots), field.to(slots.dtype)], dim=-1)


def install(model, variant, *, tokens=4, rank=64, gate_init=1.0, seed=2027, field=True):
    dlm = model.dlm
    dlm.chem_field_off = not field
    if hasattr(dlm, 'chem_pathway'):
        raise RuntimeError('pathway already installed')
    dim = dlm.token.embedding_dim if hasattr(dlm.token, 'embedding_dim') else dlm.slot_position.shape[1]
    morgan_bits = dlm.chemical_projection.weight.shape[1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 4_150_119)
        if variant == 'tokens':
            module = ChemistryTokens(morgan_bits, dim, tokens, gate_init)
        elif variant == 'slots':
            module = ChemistrySlots(morgan_bits, dim, dlm.slots, rank, gate_init)
        else:
            raise ValueError('unknown variant ' + str(variant))
    dlm.chem_pathway = module
    dlm.chem_variant = variant
    object.__setattr__(dlm, '_original_hidden', dlm.hidden)
    object.__setattr__(dlm, 'hidden', MethodType(patched_hidden, dlm))
    return module


def new_parameter_names(model):
    return [n for n, _ in model.named_parameters() if n.startswith('dlm.chem_pathway.')]
