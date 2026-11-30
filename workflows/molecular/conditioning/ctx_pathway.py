"""Explicit cell-line (context) embedding + drug x context interaction for the molecular DLM (Tahoe pilot, 2026-09-24).

- Context identity: every reference-feature row reaching the model is produced by panel.reference.rows_training_features;
  we wrap that builder to record hash(float32 feature row) -> context index, and wrap model.view_reference (the single
  entry point for reference features in training and inference) to look the rows up and stash context ids on the DLM.
  A missing lookup raises (no silent fallback).
- Architecture: chemistry tokens (same as chem_pathway 'tokens') are FiLM-modulated by a learned context embedding
  (tokens * (1 + gamma(ctx)) + beta(ctx) * active); the context embedding is also added to the scalar memory token.
  gamma/beta/memory projections are zero-initialised, so at initialisation the model equals the 'tokens' variant.
"""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

import hashlib, math
from types import MethodType
import torch
from torch import nn
from workflows.molecular.config import *
import workflows.molecular.conditioning.chem_pathway as chem_pathway
from bison.models.models import timestep_embedding

_REGISTRY = {}


def _row_keys(arr):
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float32)).reshape(len(arr), -1)
    return [hashlib.blake2b(r.tobytes(), digest_size=16).digest() for r in a]


def wrap_panel(panel, offset=0):
    """Record context ids for every feature row this panel builds. offset allows multiple datasets in one table."""
    ref = panel.reference
    if getattr(ref, '_ctx_wrapped', False):
        raise ValueError('panel reference already wrapped')
    original = ref.rows_training_features
    ctx = np.asarray(panel.context)

    def wrapped(values, rows, context, *args, **kwargs):
        out = original(values, rows, context, *args, **kwargs)
        ids = np.asarray(context)[np.asarray(rows)].astype(np.int64) + offset
        for k, c in zip(_row_keys(out), ids):
            prev = _REGISTRY.get(k)
            if prev is not None and prev != c:
                raise ValueError('reference-feature row shared by two contexts')
            _REGISTRY[k] = int(c)
        return out
    object.__setattr__(ref, 'rows_training_features', wrapped); object.__setattr__(ref, '_ctx_wrapped', True)
    return int(ctx.max()) + 1


class ContextFiLM(nn.Module):
    def __init__(self, n_ctx, dim, tokens, emb=64, seed=2027):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 7_310_003)
            self.embedding = nn.Embedding(n_ctx, emb)
            nn.init.normal_(self.embedding.weight, std=1.0)
        self.tokens = tokens
        self.gamma = nn.Linear(emb, dim * tokens); self.beta = nn.Linear(emb, dim * tokens); self.memory = nn.Linear(emb, dim)
        for m in (self.gamma, self.beta, self.memory):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)


def patched_hidden(self, noisy_ids, t, morgan, scalars, reference_tokens, drop_condition=None, control_morgan=None,
                   unimol_cls=None, unimol_atoms=None, unimol_atom_mask=None, control_code=None):
    if any(v is not None for v in (unimol_cls, unimol_atoms, unimol_atom_mask, control_code)):
        raise ValueError('field DLM has no external chemical/control encoder')
    if control_morgan is None:
        raise ValueError('chemistry pathway needs the observed vehicle fingerprint')
    ids = getattr(self, '_ctx_ids', None)
    if ids is None or len(ids) != len(noisy_ids):
        raise ValueError('context ids missing or misaligned with the batch')

    field = self.chemical_effect(morgan, scalars, reference_tokens, control_morgan, drop_condition)
    e = self.ctx_film.embedding(ids)
    scalar = self.scalars(self._control_scalars(scalars).float()).unsqueeze(1) + self.ctx_film.memory(e).unsqueeze(1).to(reference_tokens.dtype)
    memory = torch.cat([scalar, self.reference_projection(reference_tokens)], dim=1)
    slots = self.token(noisy_ids) + self.slot_position.unsqueeze(0)
    slots = slots + self.time(timestep_embedding(t, slots.shape[-1])).unsqueeze(1)
    chem = self.chem_pathway(morgan, control_morgan, scalars, drop_condition)  # (B,K,dim), zero when inactive
    active = (1.0 - scalars[:, 4].float()).clamp(0.0, 1.0)
    if drop_condition is not None:
        active = active * (~drop_condition.bool()).float()
    K = self.ctx_film.tokens
    g = self.ctx_film.gamma(e).view(len(e), K, -1); b = self.ctx_film.beta(e).view(len(e), K, -1)
    chem = chem * (1.0 + g) + b * active.view(-1, 1, 1)
    memory = torch.cat([memory, chem.to(memory.dtype)], dim=1)
    for block in self.blocks:
        slots = block(slots, memory)
    return torch.cat([self.output_norm(slots), field.to(slots.dtype)], dim=-1)


def install(model, n_ctx, *, tokens=4, gate_init=1.0, seed=2027):
    chem_pathway.install(model, 'tokens', tokens=tokens, gate_init=gate_init, seed=seed, field=True)
    dlm = model.dlm
    dim = dlm.slot_position.shape[1]
    dlm.ctx_film = ContextFiLM(n_ctx, dim, tokens, seed=seed)
    object.__setattr__(dlm, 'hidden', MethodType(patched_hidden, dlm))
    routed = model.view_reference

    def view_reference(gene_ids, features, view_id):
        keys = _row_keys(features.detach().float().cpu().numpy())
        try:
            ids = [_REGISTRY[k] for k in keys]
        except KeyError:
            raise ValueError('reference-feature row without a recorded context')
        dlm._ctx_ids = torch.as_tensor(ids, device=features.device, dtype=torch.long)
        return routed(gene_ids, features, view_id)
    object.__setattr__(model, 'view_reference', view_reference)
    return dlm.ctx_film
