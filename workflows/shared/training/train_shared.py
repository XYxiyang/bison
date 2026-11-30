"""One optimizer, exact per-dataset quotas, same R2 objective with batched response and NCCL SUM."""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import workflows.shared.runtime as rt
import workflows.shared.training.training_execution as batched
import workflows.shared.training.optimized_execution as execution


def lr_at(update):
    c = rt.CONFIG
    if update >= c['fresh_updates']:
        return 1e-4 * .5 * (1 + math.cos(math.pi * (update-c['fresh_updates'])/c['continuation_updates']))
    warm = c['warmup_updates']
    factor = (update+1)/warm if update < warm else .5*(1+math.cos(math.pi*(update-warm)/(c['fresh_updates']-warm)))
    return 3e-4 * factor


def score_child(dataset, prediction, output, split, label):
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    with (output / 'scorer.log').open('x') as stream:
        subprocess.run([sys.executable, str(rt.HERE/'evaluation/score_cli.py'), '--dataset', dataset,
                        '--prediction', str(prediction), '--output', str(output),
                        '--split', split, '--label', label], env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    return json.loads((output/'scores.json').read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    if world != 8 or rank != int(os.environ['LOCAL_RANK']):
        raise ValueError('Eight local ranks required')
    torch.set_num_threads(2)
    rt.guard(full_data=rank == 0)
    a.output.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    dist.init_process_group('nccl', timeout=timedelta(hours=3))
    nccl_group = None

    def emit(stage, **kw):
        data = dict(at=rt.now(), stage=stage, rank=rank, pid=os.getpid(), **kw)
        rt.write_json(a.output / f'rank{rank}_status.json', data)
        print('JOINT_R2 '+json.dumps(data, allow_nan=False), flush=True)

    emit('loading')
    tokenizer, run, summary = rt.load_tokenizer()
    model = rt.new_model(tokenizer).to(device)
    tokenizer = tokenizer.to(device)
    frozen, initial = rt.assets.state_sha(tokenizer), rt.assets.state_sha(model)
    panels = {}
    for ds in rt.DATASETS:
        panels[ds] = rt.load_panel(ds, run, summary)
        emit('panel_loaded', dataset=ds)
    table = torch.from_numpy(np.array(np.load(rt.assets.FEATURES/'morgan_table.npy'), dtype=np.float32)).to(device)
    binding = rt.joint_binding()
    gathered = [None]*world
    dist.all_gather_object(gathered, dict(model=initial, tokenizer=frozen, binding=binding))
    if any(v != gathered[0] for v in gathered):
        raise ValueError('Rank initialization/tokenizer/binding mismatch')
    seq = np.load(rt.PLAN/'planned_schedule.npz')
    index, local_updates = seq['dataset_index'][:rt.CONFIG['stop_at_update']], seq['dataset_local_update'][:rt.CONFIG['stop_at_update']]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=.05)
    durations, exposures, history = defaultdict(list), defaultdict(int), []
    best_score, best_step = -float('inf'), None
    start_update = 0
    if rt.CONFIG.get('resume'):
        spec = rt.CONFIG['resume']
        parent = Path(spec['checkpoint'])
        side = json.loads(parent.with_suffix('.pt.json').read_text())
        if not side['complete_write'] or side['binding'] != spec['expected_parent_binding'] or rt.sha(parent) != side['sha256']:
            raise ValueError('Resume checkpoint source binding or SHA mismatch')
        payload = torch.load(parent, map_location='cpu', weights_only=False)
        if payload['canary'] or payload['steps'] != spec['step'] or payload['binding'] != spec['expected_parent_binding']:
            raise ValueError('Resume checkpoint is not the recorded formal parent')
        if payload['frozen_tokenizer_state_sha256'] != frozen or payload['initial_sha256'] != initial:
            raise ValueError('Resume initial model or tokenizer changed')
        if payload['source_receipt_sha256'] != spec['parent_source_receipt_sha256']:
            raise ValueError('Resume original source receipt mismatch')
        start_update = int(payload['steps'])
        if not 0 < start_update < min(rt.CONFIG['validation_updates']):
            raise ValueError('This migration only supports pre-first-VAL checkpoints')
        model.load_state_dict(payload['state_dict'], strict=True)
        optimizer.load_state_dict(payload['optimizer_state_dict'])
        restored = rt.assets.state_sha(model)
        if payload['final_rank_sha256'] != [restored]*8 or side['rank_sha256'] != [restored]*8:
            raise ValueError('Resume state differs from original eight-rank checkpoint')
        exposures.update({d:int(n) for d,n in payload['exposures'].items()})
        expected = {d:int(np.count_nonzero(index[:start_update] == i)) for i,d in enumerate(rt.DATASETS)}
        if any(exposures[d] != expected[d] for d in expected):
            raise ValueError('Resume dataset counters differ from exact schedule')
        steps = {int(v['step'].item()) for v in optimizer.state.values() if 'step' in v}
        if steps != {start_update}:
            raise ValueError('AdamW state was reset or has inconsistent update counters')
        restored_all=[None]*8
        dist.all_gather_object(restored_all,restored)
        if len(set(restored_all)) != 1:raise ValueError('Ranks restored different states')
        if rank == 0:
            rt.write_json(a.output/'resume.json',dict(at=rt.now(),parent=str(parent),parent_sha256=side['sha256'],
                global_step=start_update,model_sha256=restored,optimizer_restored=True,exposures=dict(exposures),
                remaining_updates=len(index)-start_update,global_budget=len(index)))
        del payload
    started = time.monotonic()

    def save(step, name):
        hashes = [None]*world
        dist.all_gather_object(hashes, rt.assets.state_sha(model))
        if len(set(hashes)) != 1 or rt.assets.state_sha(tokenizer) != frozen:
            raise ValueError('Rank divergence or frozen tokenizer mutation')
        path = a.output/name
        if rank == 0:
            payload = dict(state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                           binding=binding, steps=step, canary=False, final_rank_sha256=hashes,
                           initial_sha256=initial, frozen_tokenizer_state_sha256=frozen,
                           exposures=dict(exposures), source_receipt_sha256=rt.sha(rt.SOURCE_RECEIPT))
            temp = path.with_suffix('.tmp')
            torch.save(payload, temp)
            temp.replace(path)
            rt.write_json(path.with_suffix('.pt.json'), dict(steps=step, sha256=rt.sha(path),
                          rank_sha256=hashes, binding=binding, complete_write=True))
        dist.barrier()
        return path

    model.train()
    emit('ready', updates=len(index), initial_sha256=initial)
    with (a.output/f'rank{rank}_steps.jsonl').open('x', buffering=1) as log:
        for update in range(start_update, len(index)):
            di, local = index[update], local_updates[update]
            ds, local = rt.DATASETS[int(di)], int(local)
            panel, scale, mapping, _ = panels[ds]
            if exposures[ds] != local:
                raise ValueError('Dataset-local update counter skipped or repeated')
            if update == rt.CONFIG['fresh_updates']:
                parent = a.output/f'checkpoint_{update:06d}.pt'
                side = json.loads(parent.with_suffix('.pt.json').read_text())
                if rt.sha(parent) != side['sha256'] or side['rank_sha256'] != [rt.assets.state_sha(model)]*8:
                    raise ValueError('Continuation own-parent checkpoint mismatch')
                optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=.05)
                if optimizer.state:
                    raise ValueError('Continuation optimizer was not reset')
                if rank == 0:
                    rt.write_json(a.output/'continuation_reset.json', dict(at=rt.now(), update=update,
                                  parent_checkpoint_sha256=side['sha256'], optimizer_state_restored=False))
            tick = time.monotonic()
            for group in optimizer.param_groups:
                group['lr'] = lr_at(update)
            optimizer.zero_grad(set_to_none=True)
            record = batched.backward_step(model, tokenizer, panel, table, scale, mapping,
                                                  step=local, rank=rank, run_id='R2')
            execution.consensus(record['coverage']['global_task_sha256'])
            rt.reduce_gradients(model, nccl_group)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            exposures[ds] += 1
            torch.cuda.synchronize()
            seconds = time.monotonic()-tick
            durations[ds].append(seconds)
            record.update(at=rt.now(), step=update+1, local_update=local+1, dataset=ds,
                          rank=rank, seconds=seconds, lr=lr_at(update), grad_norm=float(norm))
            log.write(json.dumps(record, allow_nan=False)+'\n')
            if update < 3 or (update+1)%10 == 0:
                emit('training', step=update+1, dataset=ds, local_update=local+1,
                     ce=record['ce'], delta=record['delta'], seconds=seconds)
            checkpoint = None
            check_steps = rt.CONFIG['validation_updates']
            if ((update+1)%2000 == 0 or update+1 in check_steps):
                checkpoint = save(update+1, f'checkpoint_{update+1:06d}.pt')
            if update+1 in check_steps:
                emit('validation', step=update+1)
                # One dataset per rank, all using the exact same shared checkpoint.
                val_ds = rt.DATASETS[rank]
                root = a.output/f'validation_{update+1:06d}'/val_ds
                model.eval()
                rt.generate(model, tokenizer, panels[val_ds], table, checkpoint,
                            root/'predictions', 'val', update+1)
                rows = score_child(val_ds, root/'predictions', root/'scores', 'val', 'joint8')
                model.train()
                all_rows = [None]*8
                dist.all_gather_object(all_rows, rows)
                flat = [r for block in all_rows for r in block]
                exact = [r for r in flat if r['strict_exact_control']]
                if len(exact) != 14:
                    raise ValueError('Shared checkpoint selector must use strict seven datasets')
                score = float(np.mean([r['pearson_delta'] for r in exact]))
                if score > best_score:
                    best_score, best_step = score, update+1
                history.append(dict(step=update+1, strict7_mean=score, scores=flat))
                if rank == 0:
                    rt.write_json(a.output/'selection.json', dict(best_step=best_step, best_score=best_score,
                                  selected_checkpoint=str(a.output/f'checkpoint_{best_step:06d}.pt'),
                                  history=history, selection='VAL_only_strict7_equal_dataset_and_view',
                                  same_checkpoint_for_all_datasets=True))
                emit('validation_complete', step=update+1, strict7_mean=score, best_step=best_step)
    checkpoint = save(len(index), 'checkpoint_terminal.pt')
    if rt.assets.state_sha(tokenizer) != frozen or rt.assets.state_sha(model) == initial:
        raise ValueError('Frozen tokenizer changed or joint model did not update')
    expected = {ds:rt.CONFIG['prefix_exposures'][ds] for ds in rt.DATASETS}
    if dict(exposures) != expected:
        raise ValueError('Final data exposure quotas differ')
    rt.guard()
    result = dict(status='complete', at=rt.now(), binding=binding,
                  canary=False, rank=rank, updates=len(index), exposures=dict(exposures),
                  elapsed_seconds=time.monotonic()-started, frozen_tokenizer_state_sha256=frozen,
                  median_step_seconds={d:float(np.median(v[3:] or v)) for d,v in durations.items()},
                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  best_step=best_step, optimizer_val_expression_access=False)
    rt.write_json(a.output/f'rank{rank}_result.json', result)
    dist.barrier()
    if rank == 0:
        all_results = [json.loads((a.output/f'rank{r}_result.json').read_text()) for r in range(8)]
        if any(r['status'] != result['status'] or r['binding'] != binding for r in all_results):
            raise ValueError('Some ranks failed acceptance')
        rt.write_json(a.output/'result.json', dict(result, ranks=all_results))
    emit('complete', updates=len(index))
    dist.barrier()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
