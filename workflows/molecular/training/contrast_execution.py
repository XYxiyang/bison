"""Within-plate drug-contrast loss.
Cells are TRAIN treated rows sharing (context, plate, scalars[dose/time]); K molecules per cell; per-molecule delta averaged over
its replicate rows in the cell; predictions and targets centered across the K molecules; loss = 1 - Pearson per molecule."""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

from collections import defaultdict
from torch.utils.checkpoint import checkpoint
from workflows.molecular.config import *


class TrainCells:
    def __init__(self, panel, min_molecules):
        rows = np.asarray(panel.treated_rows, dtype=np.int64)
        keys = defaultdict(lambda: defaultdict(list))
        for r in rows:
            key = (int(panel.context[r]), str(canonical.normalized(panel.plate[r])), tuple(np.round(np.asarray(panel.scalars[r], dtype=np.float64), 6).tolist()))
            keys[key][int(panel.compound[r])].append(int(r))
        self.cells = [(k, {c: np.asarray(v, dtype=np.int64) for c, v in mols.items()}) for k, mols in keys.items() if len(mols) >= min_molecules]
        self.molecule_counts = np.asarray([len(m) for _, m in self.cells], dtype=np.float64)
        self.probability = self.molecule_counts / self.molecule_counts.sum()
        self.summary = dict(treated_rows=int(len(rows)), cells_total=int(len(keys)), cells_eligible=int(len(self.cells)),
                            rows_in_eligible_cells=int(sum(len(v) for _, m in self.cells for v in m.values())),
                            median_molecules_per_cell=float(np.median(self.molecule_counts)) if len(self.cells) else 0.0)
        if not self.cells:
            raise RuntimeError(f'{panel.dataset}: no TRAIN cell with {min_molecules} molecules')

    def sample(self, rng, k):
        ci = int(rng.choice(len(self.cells), p=self.probability))
        key, mols = self.cells[ci]
        compounds = list(mols)
        chosen = rng.choice(len(compounds), size=min(k, len(compounds)), replace=False)
        groups = [mols[compounds[int(i)]] for i in chosen]
        return groups, dict(cell=key, molecules=[compounds[int(i)] for i in chosen])


def build_delta_batch(panel, groups):
    """Port of FullTokenPanel.draw's delta section for arbitrary row groups (TRAIN rows only)."""
    controls, targets, representatives, weights = [], [], [], []
    for group in groups:
        group = np.asarray(group, dtype=np.int64)
        group_controls = np.stack([panel.control_matcher.mean(panel.control_matcher.match(panel.observed_context[row], panel.plate[row], panel.time[row]))
                                   for row in group], axis=0).astype(np.float32)
        targets.append((np.asarray(panel.values[group], dtype=np.float32) - group_controls).mean(axis=0))
        conditioning = np.column_stack([panel.compound[group].astype(np.float64), panel.scalars[group].astype(np.float64),
                                        panel.context[group].astype(np.float64), panel.reference.row_group[group].astype(np.float64)])
        _, first, count = np.unique(conditioning, axis=0, return_index=True, return_counts=True)
        representatives.append(group[first]); weights.append(count.astype(np.float32)); controls.append(group_controls[first])
    delta_rows = np.concatenate(representatives).astype(np.int64)
    group_index = np.repeat(np.arange(len(groups), dtype=np.int64), [len(r) for r in representatives])
    batch = {
        'reference_gene_ids': panel.reference_gene_ids,
        'delta_rows': delta_rows,
        'delta_compound': panel.compound[delta_rows],
        'delta_scalars': panel.scalars[delta_rows],
        'delta_reference_features': panel.reference.rows_training_features(panel.values, delta_rows, panel.context, panel.is_control,
                                                                            columns=panel.reference_local, context_control_count=panel.context_control_count, mode='eb'),
        'delta_control_compound': np.full(len(delta_rows), panel.control_compound, dtype=np.int64),
        'delta_gene_ids': panel.gene_ids,
        'delta_hvg_local': panel.hvg_local,
        'delta_model_reference': panel.reference.rows_reference(delta_rows, panel.context, mode='eb'),
        'delta_plate_control': np.concatenate(controls, axis=0).astype(np.float32),
        'delta_group_index': group_index,
        'delta_replicate_weight': np.concatenate(weights).astype(np.float32),
        'delta_target': np.stack(targets, axis=0).astype(np.float32),
    }
    if getattr(panel, 'control_group_code', None) is not None:
        batch['delta_control_code'] = panel.control_code(delta_rows)
    return batch


def view_contrast(model, tokenizer, batch, *, view, scale, decoder_batch):
    size = len(batch['morgan']); device = batch['morgan'].device
    ids = torch.full((size, model.slots), model.mask_id, dtype=torch.long, device=device)
    output = model(ids, torch.ones(size, device=device), batch['morgan'], batch['scalars'], batch['reference_gene_ids'], batch['reference_features'],
                   view_id=torch.full((size,), view, dtype=torch.long, device=device), control_morgan=batch['control_morgan'], soft_conditioning=True)
    codes = output.expected_codes
    if codes is None:
        raise ValueError('Missing expected FSQ codes')
    codes.retain_grad()
    local = torch.arange(len(batch['full_gene_ids']), device=device) if view == 0 else batch['hvg_local']
    genes = batch['full_gene_ids'][local]
    decoded = torch.cat([checkpoint(lambda z: tokenizer.decode(z.float(), genes).float(), codes[i:i + decoder_batch], use_reentrant=False)
                         for i in range(0, size, decoder_batch)])
    predicted = (decoded / scale + batch['model_reference'][:, local]).clamp_min(0)
    delta = rt.base.groupwise_mean(predicted - batch['plate_control'][:, local], batch['group_index'], len(batch['target_delta']), batch['replicate_weight'])
    return delta, batch['target_delta'][:, local], codes


def contrast_losses(delta, target):
    return 1 - rt.base.rowwise_pearson(delta - delta.mean(0, keepdim=True), target - target.mean(0, keepdim=True))


def contrast_backward(model, tokenizer, panel, table, scale, cells, *, step, rank, world, k, weight, decoder_batch):
    device = next(model.parameters()).device
    rng = np.random.default_rng(np.random.SeedSequence([CONFIG['seed'], int(step), int(rank), 91507]))
    groups, meta = cells.sample(rng, k)
    batch = rt.base.delta_to_device(build_delta_batch(panel, groups), table, device)
    records = []
    for view in (0, 1):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            delta, target, codes = view_contrast(model, tokenizer, batch, view=view, scale=scale, decoder_batch=decoder_batch)
        losses = contrast_losses(delta, target)
        (losses.sum() * (weight / float(world * len(groups)))).backward()
        if codes.grad is None or not torch.isfinite(codes.grad).all():
            raise ValueError('Contrast code gradient invalid')
        records.append(dict(view=view, loss=float(losses.detach().float().mean()), molecules=len(groups)))
        del losses, delta, target, codes
    del batch
    return dict(cell=meta['cell'], molecules=meta['molecules'], rows=int(sum(len(g) for g in groups)), views=records)
