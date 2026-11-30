"""Native independent Full/HVG inference, shared by online VAL and final TEST."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from recipe import assets
from control_protocol import PROTOCOL, TEST_PROTOCOL, LEVELS
from collections import Counter
from bison.inference import sample_full_dlm as sampling
from bison.models.models import sample_confidence_first
from scripts.multi_ae_v2.project_source_receipt_v2 import read_receipt, assert_receipt, digest

def generate(model,tokenizer,panel,table,scale,binding,*,checkpoint_path,output_root,
             split,steps,source_receipt,canary=False):
    if (split=='train_canary')!=canary or split not in ('train_canary','val','test'):
        raise ValueError('invalid generation split')
    receipt = read_receipt(source_receipt)
    output_root.mkdir(parents=True,exist_ok=False)
    dataset = panel.dataset
    device = next(model.parameters()).device
    if model.training:
        raise ValueError('inference requires explicit eval mode')
    model_hash,tokenizer_hash = assets.state_sha(model),assets.state_sha(tokenizer)
    if canary:
        # Explicitly include all seven missing-control TRAIN biological groups.
        rows=np.asarray([int(panel.delta_groups[g][0]) for g in panel.fallback_group_ids]
            +[int(panel.treated_rows[0])],dtype=np.int64)
        rows=np.unique(rows)
    else:
        rows = np.flatnonzero((panel.partition == split) & ~panel.is_control).astype(np.int64)
        if len(rows) != binding['coverage'][split]['treated_rows']:
            raise ValueError('complete noncontrol split coverage differs')
    matcher=panel.strict_control_matcher if split=='test' else panel.control_matcher
    matches=[]
    for row in rows:
        matches.append(matcher.match(panel.observed_context[row],panel.plate[row],panel.time[row]).level)
        if matcher.match(panel.observed_context[row], panel.plate[row], panel.time[row]).level == 'invalid':
            raise ValueError('no authorized TRAIN control; TEST exact, TRAIN/VAL hierarchy; no dropping')
    first, positions = sampling.unique_conditioning(panel, rows)
    control_first, control_positions = sampling.unique_control_conditioning(panel, rows)
    seed_keys = sampling.paired_control_seed_keys(positions, control_first, control_positions)
    control_id = sampling.observed_training_control_compound(panel, morgan_rows=len(table))
    reference_genes = torch.from_numpy(panel.reference_gene_ids).to(device)
    started = time.monotonic()
    view_reports = {}
    out_dataset = output_root / dataset
    out_dataset.mkdir()
    all_seeds = np.stack([seed_keys + np.int64(2027 + d * 10_000_019) * np.int64(1_000_003) for d in range(4)])
    np.save(output_root / 'row_seeds.npy', all_seeds)
    np.save(output_root / 'representative_rows.npy', first)
    with torch.inference_mode():
        for view, space, local in [(0,'full',np.arange(len(panel.gene_ids), dtype=np.int64)), (1,'hvg',panel.hvg_local)]:
            genes = torch.from_numpy(panel.gene_ids[local]).to(device)
            predictions = np.empty((len(rows),len(local)), dtype=np.float32)
            original_ids = np.empty((4,len(first),128), dtype=np.int32)
            for start in range(0,len(first),32):
                stop = min(start+32,len(first))
                representative = first[start:stop]
                features = panel.reference.rows_training_features(panel.values, representative,
                    panel.context, panel.is_control, columns=panel.reference_local,
                    context_control_count=panel.context_control_count, mode='eb')
                reference = model.view_reference(reference_genes, torch.from_numpy(features).to(device),
                    torch.full((len(representative),),view,dtype=torch.long,device=device))
                morgan = table[torch.from_numpy(panel.compound[representative]).to(device)]
                scalars = torch.from_numpy(panel.scalars[representative]).to(device)
                vehicle = table[torch.full((len(representative),),control_id,dtype=torch.long,device=device)]
                accumulated = np.zeros((len(representative),len(local)),dtype=np.float64)
                for draw in range(4):
                    seeds = torch.from_numpy(all_seeds[draw,start:stop]).to(device)
                    ids = sample_confidence_first(model.dlm,morgan,scalars,reference,
                        control_morgan=vehicle,row_seeds=seeds,steps=8,schedule='cosine',
                        guidance_scale=1.,categorical_rng='torch_row',sampling_mode='categorical')
                    if canary:
                        repeated = sample_confidence_first(model.dlm,morgan,scalars,reference,
                            control_morgan=vehicle,row_seeds=seeds,steps=8,schedule='cosine',
                            guidance_scale=1.,categorical_rng='torch_row',sampling_mode='categorical')
                        if not torch.equal(ids,repeated):
                            raise ValueError('native seeded generation is not repeatable')
                    original_ids[draw,start:stop] = ids.cpu().numpy()
                    codes = tokenizer.quantizer.from_indices(ids).float()
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        decoded = torch.cat([tokenizer.decode(codes[i:i+1],genes) for i in range(len(codes))])
                    accumulated += decoded.float().cpu().numpy() / scale
                residual = (accumulated / 4).astype(np.float32)
                for i, group in enumerate(range(start,stop)):
                    selected = positions[group]
                    reference_value = panel.reference.rows_reference(rows[selected],panel.context,local,mode='eb')
                    predictions[selected] = np.clip(residual[i][None,:] + reference_value,0.,None)
                print('DUAL_SAMPLE ' + json.dumps(dict(at=assets.now(), split=split, view=space,
                    conditionings=stop,total=len(first),elapsed_seconds=time.monotonic()-started)),flush=True)
            if not np.isfinite(predictions).all() or original_ids.min()<0 or original_ids.max()>=15360:
                raise ValueError('nonfinite prediction or non-native token ID')
            directory = out_dataset / space
            directory.mkdir()
            for name, value in [('rows',rows),('predictions',predictions),('query_local',local),('reference_local',panel.reference_local if view==0 else panel.hvg_local)]:
                np.save(directory / f'{dataset}_{name}.npy',value)
            np.save(directory / 'original_ids.npy',original_ids)
            view_reports[space] = dict(view_id=view, genes=len(local), rows=len(rows),
                original_ids_sha256=digest(directory / 'original_ids.npy'),
                predictions_sha256=digest(directory / f'{dataset}_predictions.npy'),
                generated_independently=True, input_genes=len(panel.gene_ids) if view==0 else len(local), input_view=space, inference_gene_ids=panel.gene_ids[local].tolist())
    if assets.state_sha(model)!=model_hash or assets.state_sha(tokenizer)!=tokenizer_hash:
        raise ValueError('inference changed model/tokenizer state')
    assert_receipt(receipt)
    result = dict(at=assets.now(),status='complete',split=split,canary=canary,views=view_reports,
        run_id='R2',dataset=dataset,checkpoint_steps=steps,trajectory_evaluation_after_training=split=='test',
        rows=len(rows),conditionings=len(first),elapsed_seconds=time.monotonic()-started,
        dlm_checkpoint=str(checkpoint_path.resolve()),dlm_checkpoint_sha256=digest(checkpoint_path),
        tokenizer_checkpoint_sha256=assets.TOKENIZER_SHA,arguments=dict(tokenizer_root=str(assets.TOKENIZER)),
        samples=4,sample_steps=8,sample_schedule='cosine',guidance_scale=1.,categorical_rng='torch_row',
        sampling_mode='categorical',batch_size=32,decoder_batch_rows=1,seed=2027,
        hvg_from_full_slice=False,view_id_used=True,test_informed_development=True,
        test_expression_rows_indexed=False,val_expression_rows_indexed=False,
        primary_score_computed=False,primary_metric_contract=TEST_PROTOCOL if split=='test' else PROTOCOL,
        control_match_counts=dict(Counter(matches)),fallback_used=any(x!='context_plate_time' for x in matches),
        source_receipt_sha256=digest(source_receipt))
    assets.write_new(out_dataset / 'run.json',result)
    assets.write_new(output_root / 'result.json',result)
    print('DUAL_SAMPLE_COMPLETE',split,len(rows),flush=True)

    return result
