"""Train the context-conditioned molecular-effect DLM."""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

import argparse
from datetime import timedelta
import torch.distributed as dist
from workflows.molecular.config import *
from workflows.molecular.training.contrast_execution import TrainCells, contrast_backward
from workflows.molecular.evaluation.evaluate_contrast import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True); p.add_argument('--checkpoint', required=True); p.add_argument('--datasets', required=True)
    p.add_argument('--steps', type=int, required=True); p.add_argument('--val-every', type=int, default=0); p.add_argument('--schedule-start', type=int, default=-1)
    p.add_argument('--contrast-weight', type=float, default=CONFIG['contrast_weight']); p.add_argument('--skip-val0', action='store_true')
    p.add_argument('--lr-peak', type=float, default=CONFIG['lr_peak']); p.add_argument('--lr-floor', type=float, default=CONFIG['lr_floor']); p.add_argument('--molecules', type=int, default=CONFIG['molecules_per_cell'])
    p.add_argument('--chem-tokens', type=int, default=4); p.add_argument('--chem-gate-init', type=float, default=1.0); p.add_argument('--seed', type=int, default=CONFIG['seed']); p.add_argument('--cross-weight', type=float, default=10.0); p.add_argument('--cross-drugs', type=int, default=4); p.add_argument('--cross-contexts', type=int, default=4); p.add_argument('--stop-at', type=int, default=0)
    a = p.parse_args()
    CONFIG['seed'] = a.seed; draw_offset = 0 if a.seed == 2027 else (a.seed - 2027) * 1_000_003  # seed != 2027: new init, new contrast sampling, shifted CE batch order
    CONFIG['lr_peak'] = a.lr_peak; CONFIG['lr_floor'] = a.lr_floor; CONFIG['molecules_per_cell'] = a.molecules
    rank = int(os.environ['RANK']); world = int(os.environ['WORLD_SIZE'])
    if world != 8 or rank != int(os.environ['LOCAL_RANK']):
        raise ValueError('Eight local ranks required')
    torch.set_num_threads(2); torch.cuda.set_device(rank); device = torch.device('cuda', rank)
    dist.init_process_group('nccl', timeout=timedelta(hours=3))
    run_dir = Path(a.run_dir); folder = run_dir / 'train'
    if rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    datasets = [d for d in a.datasets.split(',') if d]
    eval_datasets = list(datasets)
    def status(stage, **kw):
        value = dict(at=now(), stage=stage, host=socket.gethostname(), pid=os.getpid(), rank=rank, **kw)
        write(folder / f'status_rank{rank}.json', value)
        if rank == 0:
            log(stage, **kw)
    started = time.monotonic(); status('loading')
    tokenizer, run, summary = rt.load_tokenizer()
    if a.seed != 2027:  # historical new_model hard-codes torch.manual_seed(2027); redirect that single call without editing frozen source
        _orig_seed = torch.manual_seed; torch.manual_seed = lambda _s, _o=_orig_seed, _v=a.seed: _o(_v)
        try:
            model = rt.new_model(tokenizer).to(device)
        finally:
            torch.manual_seed = _orig_seed
    else:
        model = rt.new_model(tokenizer).to(device)
    tokenizer = tokenizer.to(device)
    frozen = rt.assets.state_sha(tokenizer)
    import workflows.molecular.conditioning.ctx_pathway as ctx_pathway, workflows.molecular.training.cross_execution as cross_execution
    panels = {}; cells = {}; xcells = {}; offset = 0; ctx_offsets = {}
    for ds in datasets:
        panels[ds] = rt.load_panel(ds, run, summary); cells[ds] = TrainCells(panels[ds][0], CONFIG['min_molecules'])
        ctx_offsets[ds] = offset; offset += ctx_pathway.wrap_panel(panels[ds][0], offset)
        if a.cross_weight > 0:
            try:
                xcells[ds] = cross_execution.CrossCells(panels[ds][0])
            except RuntimeError:
                pass  # no plate shared by >=2 contexts for the same molecule (single-context or per-context plates): no interaction loss
        status('panel_loaded', dataset=ds, cells=cells[ds].summary, cross=(xcells[ds].summary if ds in xcells else None), context_offset=offset)
    n_ctx = offset
    if a.cross_weight > 0 and not xcells:
        status('no_multi_context_cells', note='cross-context loss inactive: no dataset here has a plate shared by >=2 contexts (as for these datasets inside JOINT)')
    ctx_pathway.install(model, n_ctx, tokens=a.chem_tokens, gate_init=a.chem_gate_init, seed=CONFIG['seed'])
    model = model.to(device)
    new_keys = set(n for n, _ in model.named_parameters() if n.startswith('dlm.chem_pathway.') or n.startswith('dlm.ctx_film.'))
    if a.checkpoint == 'fresh':
        ck_path = Path('fresh'); exposures = {ds: 0 for ds in datasets}
    else:
        ck_path = resolve_checkpoint(a.checkpoint); ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        result = model.load_state_dict(ck['state_dict'], strict=False)
        if set(result.missing_keys) not in (new_keys, set()) or result.unexpected_keys:
            raise ValueError(f'checkpoint keys differ: missing {result.missing_keys} unexpected {result.unexpected_keys}')
        pathway_loaded_from_checkpoint = bool(new_keys) and not result.missing_keys
        exposures = {ds: int((ck.get('exposures') or {}).get(ds, int(ck.get('steps') or 0))) for ds in datasets}
        del ck
    base_sha = rt.assets.state_sha(model)
    optimizer = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=CONFIG['lr_peak'], weight_decay=CONFIG['weight_decay'])
    table = torch.from_numpy(np.array(np.load(rt.assets.FEATURES / 'morgan_table.npy'), dtype=np.float32)).to(device)
    if len(datasets) == 8 and a.schedule_start >= 0:
        seq = np.load(SCHEDULE)['dataset_index'][a.schedule_start:a.schedule_start + a.steps]
        if len(seq) != a.steps:
            raise ValueError('planned schedule too short')
        order = [DATASETS[int(i)] for i in seq]
    elif len(datasets) == 1:
        order = [datasets[0]] * a.steps
    elif a.schedule_start >= 0:  # subset (e.g. leave-one-out): keep the historical order, drop the excluded datasets' updates
        kept = [DATASETS[int(i)] for i in np.load(SCHEDULE)['dataset_index'] if DATASETS[int(i)] in datasets]
        order = kept[a.schedule_start:a.schedule_start + a.steps]
        if len(order) != a.steps:
            raise ValueError(f'planned subset schedule too short: {len(kept)} updates available for {datasets}')
    else:
        raise ValueError('Either all eight datasets with a schedule start, a subset with a schedule start, or a single dataset')
    digest = [None] * 8; dist.all_gather_object(digest, base_sha)
    if len(set(digest)) != 1:
        raise ValueError('Rank model mismatch')
    # Gradient-path check: the contrast loss alone must reach the chemical projection and the tokenizer must stay frozen.
    optimizer.zero_grad(set_to_none=True)
    ds0 = order[0]; panel, scale, mapping, _ = panels[ds0]; model.train(); bind_panel(model, panel)
    crec = contrast_backward(model, tokenizer, panel, table, scale, cells[ds0], step=exposures[ds0], rank=rank, world=world, k=CONFIG['molecules_per_cell'],
                             weight=a.contrast_weight, decoder_batch=CONFIG['decoder_batch'])
    chem = model.dlm.chemical_projection.weight.grad
    chem_norm = float(chem.norm()) if chem is not None else 0.0
    pathway_norm = float(torch.sqrt(sum((q.grad.float() ** 2).sum() for n, q in model.named_parameters() if n in new_keys and q.grad is not None))) if new_keys else None
    total_norm = float(torch.sqrt(sum((q.grad.float() ** 2).sum() for q in model.parameters() if q.grad is not None)))
    field_on = ('tokens' == 'none') or ('on' == 'on')
    if any(q.grad is not None for q in tokenizer.parameters()):
        raise ValueError('Frozen tokenizer received gradients')
    if a.contrast_weight > 0 and field_on and (chem is None or not np.isfinite(chem_norm) or chem_norm <= 0):
        raise ValueError('Contrast loss does not reach the chemical projection')
    if not field_on and not (pathway_norm and np.isfinite(pathway_norm) and pathway_norm > 0):
        raise ValueError('Contrast loss does not reach the chemistry tokens with the field removed')
    optimizer.zero_grad(set_to_none=True)
    check = dict(status='pass', at=now(), rank=rank, dataset=ds0, contrast_only_chemical_projection_grad_norm=chem_norm, contrast_only_total_grad_norm=total_norm, contrast_only_pathway_grad_norm=pathway_norm, chem_variant='tokens',
                 first_cell=crec, base_checkpoint=str(ck_path), base_sha256=base_sha, frozen_tokenizer=frozen)
    write(folder / f'gradient_check_rank{rank}.json', check); status('gradient_check', **{k: check[k] for k in ('contrast_only_chemical_projection_grad_norm', 'contrast_only_total_grad_norm')})
    history = []
    def validation(step):
        status('validation', step=step)
        value = evaluate(model, tokenizer, panels, table, step, datasets, run_dir); history.append(value)
        best = max(history, key=lambda r: (r['contrast_pooled'], -r['step']))
        if rank == 0:
            write(run_dir / 'selection.json', dict(best_step=best['step'], best_contrast=best['contrast_pooled'], best_canonical=best['canonical_pooled'], history=history,
                                                   selected_checkpoint=str(folder / f"checkpoint_{best['step']:06d}.pt"), selection=CONFIG['selection'], test_used=False))
        states = [None] * 8; dist.all_gather_object(states, rt.assets.state_sha(model))
        if len(set(states)) != 1 or rt.assets.state_sha(tokenizer) != frozen:
            raise ValueError('Rank/tokenizer state changed')
        if rank == 0:
            path = folder / f'checkpoint_{step:06d}.pt'; tmp = path.with_suffix('.tmp')
            torch.save(dict(state_dict=model.state_dict(), steps=step, exposures=dict(exposures), base_checkpoint=str(ck_path), base_sha256=base_sha,
                            frozen_tokenizer_state_sha256=frozen, contrast_weight=a.contrast_weight, config=CONFIG, rank_sha256=states, chem_variant='tokens', chem_tokens=a.chem_tokens, chem_rank=64, chem_field='on', seed=a.seed, ctx=True, n_ctx=n_ctx, ctx_offsets=ctx_offsets, cross_weight=a.cross_weight), tmp)
            tmp.replace(path); write(path.with_suffix('.pt.json'), dict(steps=step, sha256=sha(path), rank_sha256=states, complete_write=True))
        dist.barrier(); status('validation_complete', step=step, contrast=value['contrast_pooled'], canonical=value['canonical_pooled'], best_step=best['step'], seconds=value['seconds'])
    if not a.skip_val0:
        validation(0)
    model.train(); status('training', step=0); durations = []
    with (folder / f'rank{rank}_steps_pid{os.getpid()}.jsonl').open('a', buffering=1) as stream:
        last = min(a.steps, a.stop_at) if a.stop_at else a.steps
        for update in range(last):
            ds = order[update]; step = update + 1; panel, scale, mapping, _ = panels[ds]; bind_panel(model, panel)
            for group in optimizer.param_groups:
                group['lr'] = lr_at(update, a.steps)
            optimizer.zero_grad(set_to_none=True); torch.cuda.synchronize(); tick = time.monotonic()
            record = training_execution.backward_step(model, tokenizer, panel, table, scale, mapping, step=exposures[ds] + draw_offset, rank=rank, run_id='R2')
            optimized_execution.consensus(record['coverage']['global_task_sha256'])
            crec = contrast_backward(model, tokenizer, panel, table, scale, cells[ds], step=exposures[ds], rank=rank, world=world, k=CONFIG['molecules_per_cell'],
                                     weight=a.contrast_weight, decoder_batch=CONFIG['decoder_batch'])
            if a.cross_weight > 0 and ds in xcells:
                xrec = cross_execution.cross_backward(model, tokenizer, panel, table, scale, xcells[ds], step=exposures[ds], rank=rank, world=world, kd=a.cross_drugs, lc=a.cross_contexts, weight=a.cross_weight, decoder_batch=CONFIG['decoder_batch'])
            else:
                xrec = dict(views=[dict(loss=0.0), dict(loss=0.0)])
            rt.reduce_gradients(model, None)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['clip'], error_if_nonfinite=True)
            optimizer.step(); exposures[ds] += 1; torch.cuda.synchronize(); seconds = time.monotonic() - tick
            metrics = torch.tensor([record['ce'] / 8, np.mean([r['loss'] for r in record['response']]) / 8 if record['response'] else 0.0,
                                    crec['views'][0]['loss'] / 8, crec['views'][1]['loss'] / 8, seconds, xrec['views'][0]['loss'] / 8, xrec['views'][1]['loss'] / 8], device=device, dtype=torch.float64)
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM); durations.append(float(metrics[4]) / 8)
            item = dict(at=now(), step=step, dataset=ds, lr=optimizer.param_groups[0]['lr'], grad_norm=float(norm), seconds=seconds, global_ce=float(metrics[0]),
                        response_loss=float(metrics[1]), contrast_full=float(metrics[2]), contrast_hvg=float(metrics[3]), cross_full=float(metrics[5]), cross_hvg=float(metrics[6]), cell=str(crec['cell']), molecules=crec['molecules'])
            stream.write(json.dumps(item, allow_nan=False) + '\n')
            if step == 1 or step % 25 == 0:
                status('training', step=step, dataset=ds, lr=item['lr'], seconds=float(metrics[4]) / 8, global_ce=item['global_ce'], response_loss=item['response_loss'],
                       contrast_full=item['contrast_full'], contrast_hvg=item['contrast_hvg'], cross_full=item['cross_full'], cross_hvg=item['cross_hvg'], grad_norm=item['grad_norm'])
            if (a.val_every and step % a.val_every == 0) or (step == last and last < a.steps):
                validation(step)
    if rt.assets.state_sha(tokenizer) != frozen:
        raise ValueError('Frozen tokenizer mutated')
    result = dict(status='complete', at=now(), rank=rank, steps=a.steps, stop_at=a.stop_at, datasets=datasets, exposures=exposures, base_checkpoint=str(ck_path), base_sha256=base_sha,
                  contrast_weight=a.contrast_weight, lr_peak=a.lr_peak, lr_floor=a.lr_floor, molecules=a.molecules, chem_variant='tokens', chem_tokens=a.chem_tokens, chem_rank=64, chem_gate_init=a.chem_gate_init, chem_field='on', seed=a.seed, ctx=True, n_ctx=n_ctx, cross_weight=a.cross_weight, draw_offset=draw_offset, median_step_seconds=float(np.median(durations)) if durations else None, elapsed_seconds=time.monotonic() - started,
                  best_step=(max(history, key=lambda r: (r['contrast_pooled'], -r['step']))['step'] if history else None), test_used=False)
    write(folder / f'result_rank{rank}.json', result); dist.barrier()
    if rank == 0:
        write(run_dir / 'result.json', result)
    status('complete', step=a.steps); dist.destroy_process_group()


if __name__ == '__main__':
    main()
