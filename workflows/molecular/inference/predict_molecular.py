"""[arm_predict_ctx: predict_molecular.py + context-FiLM checkpoints (2026-09-24)]
Single-GPU soft1 inference of a pilot checkpoint on complete VAL, two arms (molecule / vehicle), per-condition residuals + EB reference rows."""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

import argparse
from workflows.molecular.config import *
import workflows.molecular.conditioning.chem_pathway as chem_pathway
import workflows.molecular.conditioning.ctx_pathway as ctx_pathway


def load(path, device, decoder_adapt=None):
    path = resolve_checkpoint(path)
    tokenizer, run, summary = rt.load_tokenizer(); model = rt.new_model(tokenizer)
    if decoder_adapt:  # dataset-adapted decoder (decoder-only parameters of the frozen tokenizer)
        adapted = torch.load(decoder_adapt, map_location='cpu'); missing, unexpected = tokenizer.load_state_dict(adapted, strict=False)
        if unexpected or any(not any(k.startswith(d) for d in ('from_code', 'slot_position', 'decoder_cross', 'readout_norm', 'readout')) for k in adapted): raise ValueError('bad decoder adaptation file')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    variant = ck.get('chem_variant', 'none')
    if ck.get('ctx'):
        ctx_pathway.install(model, ck['n_ctx'], tokens=ck.get('chem_tokens', 4), gate_init=1.0, seed=CONFIG['seed'])
    elif variant != 'none':
        chem_pathway.install(model, variant, tokens=ck.get('chem_tokens', 4), rank=ck.get('chem_rank', 64), gate_init=1.0, seed=CONFIG['seed'], field=(ck.get('chem_field', 'on') == 'on'))
    model.load_state_dict(ck['state_dict'], strict=True); model.requires_grad_(False).eval()
    return model.to(device), tokenizer.to(device), run, summary, dict(path=str(path), sha256=sha(path), steps=ck.get('steps'), chem_variant=variant, ctx=bool(ck.get('ctx')), ctx_offsets=ck.get('ctx_offsets') or {})


def main(path, dataset, out, batch=32, split='val', max_rows=0, decoder_adapt=None, vehicle_scalars='treated'):
    device = torch.device('cuda', 0); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    model, tokenizer, run, summary, info = load(path, device, decoder_adapt); info['decoder_adapt'] = decoder_adapt
    table = torch.from_numpy(np.array(np.load(rt.assets.FEATURES / 'morgan_table.npy'), dtype=np.float32)).to(device)
    panel, scale, _, _ = rt.load_panel(dataset, run, summary); model._view_panel = None; bind_panel(model, panel)
    if info['ctx']:
        ctx_pathway.wrap_panel(panel, int(info['ctx_offsets'].get(dataset, 0)))
    rows = np.flatnonzero((panel.partition == split) & ~panel.is_control).astype(np.int64)
    if max_rows and len(rows) > max_rows:  # TRAIN calibration subset: fixed-seed random rows
        rows = np.sort(np.random.default_rng(2027).choice(rows, size=max_rows, replace=False))
    first, positions = sampling.unique_conditioning(panel, rows); cid = sampling.observed_training_control_compound(panel, morgan_rows=len(table))
    cond_of_row = np.full(len(rows), -1, np.int64)
    for g, pos in enumerate(positions):
        cond_of_row[pos] = g
    with torch.inference_mode():
        for vi, view in enumerate(('full', 'hvg')):
            local = np.arange(len(panel.gene_ids), dtype=np.int64) if vi == 0 else np.asarray(panel.hvg_local, dtype=np.int64)
            vdir = out / view; vdir.mkdir(exist_ok=True)
            np.save(vdir / 'rows.npy', rows); np.save(vdir / 'query_local.npy', local); np.save(vdir / 'cond_of_row.npy', cond_of_row)
            res = {arm: np.lib.format.open_memmap(vdir / f'residual_{arm}.npy', mode='w+', dtype=np.float32, shape=(len(first), len(local))) for arm in ('molecule', 'vehicle')}
            refarr = np.lib.format.open_memmap(vdir / 'reference_eb.npy', mode='w+', dtype=np.float32, shape=(len(rows), len(local)))
            genes = torch.as_tensor(panel.gene_ids[local], device=device); refgenes = torch.as_tensor(panel.reference_gene_ids, device=device)
            for start in range(0, len(first), batch):
                reps = first[start:start + batch]
                features = torch.from_numpy(panel.reference.rows_training_features(panel.values, reps, panel.context, panel.is_control, columns=panel.reference_local,
                                                                                   context_control_count=panel.context_control_count, mode='eb')).to(device)
                reference = model.view_reference(refgenes, features, torch.full((len(reps),), vi, device=device, dtype=torch.long))
                molecule = table[torch.as_tensor(panel.compound[reps], device=device)]; scalars = torch.as_tensor(panel.scalars[reps], device=device)
                vehicle = table[torch.full((len(reps),), cid, device=device, dtype=torch.long)]
                # vehicle-arm scalars: 'treated' keeps the row's dose/time with is_control=0 (historical; leaves non-zero dose/time-driven chemistry
                # tokens in the tokens model), 'control' uses the control-like scalar vector (dose 0, is_control 1) so chemistry tokens are exactly 0
                veh_scalars = scalars if vehicle_scalars == 'treated' else torch.as_tensor(np.asarray(sampling.control_scalars(panel.scalars[reps]), dtype=np.float32), device=device)
                mask = torch.full((len(reps), model.slots), model.mask_id, device=device, dtype=torch.long); ones = torch.ones(len(reps), device=device)
                for arm, chem, scal in (('molecule', molecule, scalars), ('vehicle', vehicle, veh_scalars)):
                    hidden = model.dlm.hidden(mask, ones, chem, scal, reference, control_morgan=vehicle); soft = model.dlm.head(hidden, soft_conditioning=True)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        decoded = torch.cat([tokenizer.decode(soft.expected_codes[i:i + 1].float(), genes) for i in range(len(reps))])
                    res[arm][start:start + len(reps)] = decoded.float().cpu().numpy() / scale
                for i, g in enumerate(range(start, start + len(reps))):
                    sel = positions[g]; refarr[sel] = panel.reference.rows_reference(rows[sel], panel.context, local, mode='eb')
            for arm in list(res):
                res[arm].flush()
            refarr.flush(); del refarr; res.clear()
    write(out / 'DONE.json', dict(at=now(), checkpoint=info, dataset=dataset, split=split, vehicle_scalars=vehicle_scalars, conditions=len(first), rows=len(rows), vehicle_compound=cid, test_used=(split == 'test')))
    log('arm_predict_done', **info, dataset=dataset)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True); p.add_argument('--dataset', required=True); p.add_argument('--out', required=True); p.add_argument('--split', default='val', choices=('val', 'test', 'train')); p.add_argument('--max-rows', type=int, default=0); p.add_argument('--decoder-adapt', default=None); p.add_argument('--vehicle-scalars', default='treated', choices=('treated', 'control')); a = p.parse_args()
    torch.manual_seed(2027); main(a.checkpoint, a.dataset, a.out, split=a.split, max_rows=a.max_rows, decoder_adapt=a.decoder_adapt, vehicle_scalars=a.vehicle_scalars)
