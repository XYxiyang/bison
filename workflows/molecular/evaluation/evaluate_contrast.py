"""Distributed soft1 VAL prediction (exact reference arm) for selected datasets, then CPU canonical + contrast scoring."""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

from workflows.molecular.config import *
import torch.distributed as dist


def predict_dataset(model, tokenizer, panel, table, scale, root):
    ds = panel.dataset; rank = dist.get_rank(); world = dist.get_world_size(); device = next(model.parameters()).device
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    model._view_panel = None; bind_panel(model, panel)
    rows = np.flatnonzero((panel.partition == 'val') & ~panel.is_control).astype(np.int64)
    if len(rows) != rt.original_bindings()[ds]['coverage']['val']['treated_rows']:
        raise ValueError('Incomplete ' + ds + ' VAL rows')
    first, positions = sampling.unique_conditioning(panel, rows)
    cid = sampling.observed_training_control_compound(panel, morgan_rows=len(table))
    with torch.inference_mode():
        for vi, view in enumerate(('full', 'hvg')):
            local = np.arange(len(panel.gene_ids), dtype=np.int64) if vi == 0 else np.asarray(panel.hvg_local, dtype=np.int64)
            folder = root / 'predictions' / ds / view
            if rank == 0:
                folder.mkdir(parents=True, exist_ok=True)
                for suffix, array in [('rows', rows), ('query_local', local), ('reference_local', local)]:
                    np.save(folder / f'{ds}_{suffix}.npy', array)
                arr = np.lib.format.open_memmap(folder / f'{ds}_predictions.npy', mode='w+', dtype=np.float32, shape=(len(rows), len(local)))
                arr[:] = np.nan; arr.flush(); del arr
            dist.barrier()
            arr = np.load(folder / f'{ds}_predictions.npy', mmap_mode='r+')
            genes = torch.as_tensor(panel.gene_ids[local], device=device); refgenes = torch.as_tensor(panel.reference_gene_ids, device=device)
            for start in range(rank * 32, len(first), world * 32):
                reps = first[start:start + 32]
                features = torch.from_numpy(panel.reference.rows_training_features(panel.values, reps, panel.context, panel.is_control, columns=panel.reference_local,
                                                                                   context_control_count=panel.context_control_count, mode='eb')).to(device)
                views = torch.full((len(reps),), vi, device=device, dtype=torch.long)
                reference = model.view_reference(refgenes, features, views)
                molecule = table[torch.as_tensor(panel.compound[reps], device=device)]
                scalars = torch.as_tensor(panel.scalars[reps], device=device)
                vehicle = table[torch.full((len(reps),), cid, device=device, dtype=torch.long)]
                mask = torch.full((len(reps), model.slots), model.mask_id, device=device, dtype=torch.long)
                hidden = model.dlm.hidden(mask, torch.ones(len(reps), device=device), molecule, scalars, reference, control_morgan=vehicle)
                soft = model.dlm.head(hidden, soft_conditioning=True)
                if soft.expected_codes.dtype != torch.float32:
                    raise ValueError('soft1 head must be FP32')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    decoded = torch.cat([tokenizer.decode(soft.expected_codes[i:i + 1].float(), genes) for i in range(len(reps))])
                residual = decoded.float().cpu().numpy() / scale
                for i, group in enumerate(range(start, start + len(reps))):
                    selected = positions[group]
                    ref = panel.reference.rows_reference(rows[selected], panel.context, local, mode='eb')
                    value = np.clip(residual[i][None, :] + ref, 0., None)
                    if value.dtype != np.float32 or not np.isfinite(value).all():
                        raise ValueError('Invalid soft1 predictions')
                    arr[selected] = value
            arr.flush(); del arr; dist.barrier()
            if rank == 0:
                arr = np.load(folder / f'{ds}_predictions.npy', mmap_mode='r')
                if not np.isfinite(arr).all():
                    raise ValueError('Unfilled VAL predictions')
                del arr
    dist.barrier()


def evaluate(model, tokenizer, panels, table, step, datasets, run_dir):
    rank = dist.get_rank(); root = Path(run_dir) / f'val_{step:06d}'; started = time.monotonic()
    was = model.training; model.eval(); flags = [(p, p.requires_grad) for p in model.parameters()]; model.requires_grad_(False)
    before = rt.assets.state_sha(model)
    try:
        for ds in datasets:
            panel, scale, _, _ = panels[ds]
            predict_dataset(model, tokenizer, panel, table, scale, root / ds)
        result = None
        if rank == 0:
            procs = {}
            for ds in datasets:
                env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = ''
                procs[ds] = subprocess.Popen([PYTHON, str(HERE / 'evaluation/score_contrast.py'), '--dataset', ds, '--folder', str(root / ds / 'predictions'), '--out', str(root / ds / 'scores')],
                                             env=env, cwd=str(HERE), stdout=open(root / ds / 'score.log', 'w'), stderr=subprocess.STDOUT)
            for ds, p in procs.items():
                if p.wait() != 0:
                    raise RuntimeError('scoring failed for ' + ds)
            scores = {ds: json.loads((root / ds / 'scores' / 'scores.json').read_text()) for ds in datasets}
            result = dict(step=step, datasets=scores, contrast_pooled=float(np.mean([scores[ds]['contrast_mean'] for ds in datasets])),
                          canonical_pooled=float(np.mean([scores[ds]['canonical_mean'] for ds in datasets])), seconds=time.monotonic() - started, model_sha256=before, test_used=False)
            write(root / 'summary.json', result)
        box = [result]; dist.broadcast_object_list(box, src=0)
        if rt.assets.state_sha(model) != before:
            raise ValueError('Evaluation mutated weights')
        return box[0]
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)
        model._view_panel = None; model.train(was)
