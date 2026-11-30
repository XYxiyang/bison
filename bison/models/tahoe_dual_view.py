"""Tahoe 双视图共享 DLM：原 FSQ、完整 control、raw Morgan，无锚点。"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from bison.training import train_full_dlm as base
from bison.data import assets as assets
from bison.data.chemical_episode_integration import TrainRowsOnly
from bison.models.compositional_field_dlm import CompositionalFieldDLM
from bison.models.full_control_dlm import GeneMemoryReferenceEncoder, make_full_reference_panel
from bison.models.models import AdaptiveControlMaskedDLM
from bison.data.export_discrete_tokens import array_sha256

VARIANTS = {
    'M0': dict(ce_view='balanced', reference_tokens=128, response_groups=4),
    'A_view': dict(ce_view='full', reference_tokens=128, response_groups=4),
    'A_control': dict(ce_view='balanced', reference_tokens=4, response_groups=4),
    'A_budget': dict(ce_view='balanced', reference_tokens=128, response_groups=16),
}
CONTRACT = 'tahoe_dual_view_raw_morgan_v1'


class DualViewDLM(AdaptiveControlMaskedDLM):
    def __init__(self, identity_weight, *, reference_tokens=128, dim=256, heads=8,
                 blocks=4, slots=128, levels=(8, 8, 8, 6, 5), morgan_bits=2048):
        nn.Module.__init__(self)
        if reference_tokens not in (4, 128):
            raise ValueError('only the declared 4/128 memory contrast is allowed')
        identity = nn.Embedding.from_pretrained(identity_weight.detach().float().clone(), freeze=True)
        self.reference_feature_channels = (0, 1, 2, 3, 4)
        # Always initialize 128 queries, then select the first four for A_control.
        # All other common initial parameters are exactly matched across arms.
        self.reference = GeneMemoryReferenceEncoder(identity, identity_dim=identity_weight.shape[1],
            feature_dim=5, dim=dim, tokens=128, heads=heads, blocks=2,
            retain_gene_memory=False, microbatch=8)
        if reference_tokens == 4:
            self.reference.pool_queries = nn.Parameter(self.reference.pool_queries[:4].detach().clone())
        self.dlm = CompositionalFieldDLM(field_mode='categorical', codebook=math.prod(levels),
            levels=list(levels), slots=slots, morgan_bits=morgan_bits, scalar_features=5,
            reference_dim=dim, dim=dim, heads=heads, blocks=blocks, morgan_tokens=4,
            compound_bottleneck=0, digit_head='independent', guidance_scope='perturbation',
            input_embedding='coordinates', chemical_route='factorized', chemical_rank=32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed() + 1_310_351)
            self.view_embedding = nn.Embedding(2, dim)
            nn.init.normal_(self.view_embedding.weight, std=1 / math.sqrt(dim))
        self.reference_gain = None

    def view_reference(self, gene_ids, features, view_id):
        if view_id.dtype != torch.long or view_id.shape != (len(features),):
            raise ValueError('explicit aligned int64 view_id required')
        if not bool(((view_id == 0) | (view_id == 1)).all()):
            raise ValueError('view_id must be Full=0 or HVG=1')
        return self.reference_tokens(gene_ids, features) + self.view_embedding(view_id)[:, None, :]

    def forward(self, noisy_ids, t, morgan, scalars, reference_gene_ids, reference_features,
                *, view_id, **conditioning):
        reference = self.view_reference(reference_gene_ids, reference_features, view_id)
        return self.dlm(noisy_ids, t, morgan, scalars, reference, **conditioning)


def load_system(device, variant):
    config = VARIANTS[variant]
    spec = json.loads((assets.ROOT / '.aris/compute/local-gpu-env.json').read_text())
    spec_hash = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if spec_hash != assets.ENV_SHA:
        raise ValueError('environment spec changed; cannot warm-reuse')
    summary = json.loads((assets.TOKENS / 'tokens_summary.json').read_text())
    if base.file_sha256(assets.TOKENIZER / 'checkpoint.pt') != assets.TOKENIZER_SHA or summary['tokenizer_checkpoint_sha256'] != assets.TOKENIZER_SHA:
        raise ValueError('original frozen tokenizer binding differs')
    tokenizer, _, run = base.load_tokenizer(assets.TOKENIZER, torch.device('cpu'))
    if (run.get('reference', {}).get('mode') != 'eb' or hasattr(tokenizer, 'panel_embed')
            or tokenizer.n_slots != 128 or list(tokenizer.quantizer.levels) != [8, 8, 8, 6, 5]):
        raise ValueError('original tokenizer contract differs')
    scale = float(run['panel_scaling']['factors']['tahoe'])
    if scale != 4.436661516745558:
        raise ValueError('original scale differs')
    tokenizer.requires_grad_(False).eval()
    panel = make_full_reference_panel(base.FullTokenPanel)('tahoe', 'train',
        token_root=assets.TOKENS, token_summary=summary, prepared_root=assets.PREPARED,
        handoff_root=assets.HANDOFF, reference_root=assets.REFERENCE,
        feature_root=assets.FEATURES, tokenizer_scale=scale)
    if panel.delta_invalid_rows or panel.delta_excluded_groups:
        raise ValueError('missing TRAIN controls or silently excluded biological groups')
    hvg = np.load(assets.TOKENS / 'tahoe_hvg_tokens.npy', mmap_mode='r')
    if hvg.shape != panel.tokens.shape:
        raise ValueError('dual token row/slot mismatch')
    bindings = {}
    for view, expected in [('full', np.arange(len(panel.gene_ids))), ('hvg', panel.hvg_local)]:
        local = np.load(assets.TOKENS / f'tahoe_{view}_local.npy')
        ids = np.load(assets.TOKENS / f'tahoe_{view}_gene_ids.npy')
        if not np.array_equal(local, expected) or not np.array_equal(ids, panel.gene_ids[expected]):
            raise ValueError('token cache view/gene identity binding differs')
        if array_sha256(ids) != summary['datasets']['tahoe']['views'][view]['gene_axis_sha256']:
            raise ValueError('token cache gene hash differs')
        bindings[view] = dict(tokens_sha256=base.file_sha256(assets.TOKENS / f'tahoe_{view}_tokens.npy'),
                              genes=len(ids), gene_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
    panel.values = TrainRowsOnly(panel.values, panel.partition)
    panel.tokens = TrainRowsOnly(panel.tokens, panel.partition)
    panel.hvg_tokens = TrainRowsOnly(hvg, panel.partition)
    panel.control_matcher.values = panel.values
    # These accesses are explicitly TRAIN only; heldout token arrays are never materialized.
    witness_rows = panel.rows[:256]
    if np.array_equal(panel.tokens[witness_rows], panel.hvg_tokens[witness_rows]):
        raise ValueError('Full and HVG targets unexpectedly identical')
    table = np.load(assets.FEATURES / 'morgan_table.npy', mmap_mode='r')
    torch.manual_seed(2027)
    model = DualViewDLM(tokenizer.genes.identity.weight.detach().cpu(),
                        reference_tokens=config['reference_tokens'], morgan_bits=table.shape[1])
    if any('anchor' in n or 'geometry.' in n for n in model.state_dict()):
        raise ValueError('anchor bank is forbidden')
    data_paths = [assets.FEATURES / 'morgan_table.npy', assets.FEATURES / 'tahoe.npz',
        assets.HANDOFF / 'splits/tahoe.csv.gz', assets.PREPARED / 'tahoe_benchmark_vocab_index.npy']
    data_paths += [assets.PREPARED / 'tahoe' / name for name in
                   ('partition.npy','is_control.npy','vocab_index.npy','context.npy','obs.parquet')]
    data_paths += sorted((assets.REFERENCE / 'tahoe').glob('*.npy'))
    data_paths.append(assets.REFERENCE / 'tahoe/reference.json')
    binding = dict(contract=CONTRACT, variant=variant, config=config, scale=scale,
        seed=2027, initialization='fresh_no_DLM_checkpoint', tokenizer_checkpoint_sha256=assets.TOKENIZER_SHA,
        token_summary_sha256=base.file_sha256(assets.TOKENS / 'tokens_summary.json'), views=bindings,
        chemical_input='raw_Morgan_minus_observed_vehicle_shared_projection', chemical_anchors=False,
        input_sha256={str(path):base.file_sha256(path) for path in data_paths},
        train_rows=len(panel.rows), response_groups_available=len(panel.delta_groups),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model.to(device), tokenizer.to(device), panel, torch.from_numpy(np.array(table, dtype=np.float32)).to(device), scale, binding


def draw_batch(panel, *, step, rank, variant):
    config = VARIANTS[variant]
    # Separate CE and response random streams; response budget cannot change CE examples.
    rng = np.random.default_rng(np.random.SeedSequence([2027, step, rank, 71503]))
    ce_rows = rng.choice(panel.rows, size=64, replace=True).astype(np.int64)
    rng_groups = np.random.default_rng(np.random.SeedSequence([2027, step, rank, 71504]))
    groups = rng_groups.integers(0, len(panel.delta_groups), size=8)
    count = config['response_groups'] // 2
    selected = groups[:count]

    class FixedDraw:
        def choice(self, values, size, replace):
            if size != 64 or not replace or not np.array_equal(values, panel.rows):
                raise ValueError('CE assembler interface differs')
            return ce_rows.copy()
        def integers(self, low, high, size):
            if low != 0 or high != len(panel.delta_groups) or size != count:
                raise ValueError('response assembler interface differs')
            return selected.copy()

    drawn = panel.draw(64, FixedDraw(), delta_batch_size=count, delta_sampling='uniform')
    views = (np.arange(64, dtype=np.int64) + step) % 2
    if config['ce_view'] == 'full':
        views[:] = 0
    take = views == 1
    drawn['tokens'][take] = panel.hvg_tokens[drawn['rows'][take]] if take.any() else drawn['tokens'][take]
    if drawn['tokens'].min() < 0 or drawn['tokens'].max() >= 15360:
        raise ValueError('tokens outside original FSQ vocabulary')
    if not (panel.partition[drawn['rows']] == 'train').all() or not (panel.partition[drawn['delta_rows']] == 'train').all():
        raise ValueError('non-TRAIN rows in actual training batch')
    return drawn, views, selected


def view_delta(model, tokenizer, batch, *, view, scale):
    size = len(batch['morgan'])
    device = batch['morgan'].device
    ids = torch.full((size, model.slots), model.mask_id, dtype=torch.long, device=device)
    output = model(ids, torch.ones(size, device=device), batch['morgan'], batch['scalars'],
        batch['reference_gene_ids'], batch['reference_features'],
        view_id=torch.full((size,), view, dtype=torch.long, device=device),
        control_morgan=batch['control_morgan'], soft_conditioning=True)
    codes = output.expected_codes
    if codes is None:
        raise ValueError('missing expected FSQ codes')
    codes.retain_grad()
    local = torch.arange(len(batch['full_gene_ids']), device=device) if view == 0 else batch['hvg_local']
    genes = batch['full_gene_ids'][local]
    # Keep complete gene attention while checkpointing decoder rows.
    decoded = torch.cat([checkpoint(lambda z: tokenizer.decode(z.float(), genes).float(),
        codes[i:i+1], use_reentrant=False) for i in range(size)])
    predicted = (decoded / scale + batch['model_reference'][:, local]).clamp_min(0)
    delta = base.groupwise_mean(predicted - batch['plate_control'][:, local],
        batch['group_index'], len(batch['target_delta']), batch['replicate_weight'])
    correlation = base.rowwise_pearson(delta, batch['target_delta'][:, local]).mean()
    return 1 - correlation, codes
