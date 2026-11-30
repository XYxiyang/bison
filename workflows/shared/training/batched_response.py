"""R2 execution optimization: same CE/group union and weights, batched by view."""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
import workflows.shared.runtime as rt


def subset_groups(delta, drawn, groups):
    group_lookup=np.full(len(drawn['delta_target']),-1,dtype=np.int64)
    group_lookup[groups]=np.arange(len(groups))
    mapped=group_lookup[drawn['delta_group_index']]
    rows=np.flatnonzero(mapped>=0)
    device=delta['group_index'].device
    ridx=torch.as_tensor(rows,dtype=torch.long,device=device)
    gidx=torch.as_tensor(groups,dtype=torch.long,device=device)
    result={}
    for key,value in delta.items():
        if key=='group_index':result[key]=torch.as_tensor(mapped[rows],dtype=torch.long,device=device)
        elif key in rt.base.DELTA_ROW_FIELDS:result[key]=value.index_select(0,ridx)
        elif key in rt.base.DELTA_GROUP_FIELDS:result[key]=value.index_select(0,gidx)
        else:result[key]=value
    return result


def view_delta(model,tokenizer,batch,*,view,scale,decoder_batch=16):
    size=len(batch['morgan']);device=batch['morgan'].device
    ids=torch.full((size,model.slots),model.mask_id,dtype=torch.long,device=device)
    output=model(ids,torch.ones(size,device=device),batch['morgan'],batch['scalars'],
                 batch['reference_gene_ids'],batch['reference_features'],
                 view_id=torch.full((size,),view,dtype=torch.long,device=device),
                 control_morgan=batch['control_morgan'],soft_conditioning=True)
    codes=output.expected_codes
    if codes is None:raise ValueError('Missing expected FSQ codes')
    codes.retain_grad()
    local=torch.arange(len(batch['full_gene_ids']),device=device) if view==0 else batch['hvg_local']
    genes=batch['full_gene_ids'][local]
    decoded=torch.cat([checkpoint(lambda z:tokenizer.decode(z.float(),genes).float(),
                                  codes[i:i+decoder_batch],use_reentrant=False)
                       for i in range(0,size,decoder_batch)])
    predicted=(decoded/scale+batch['model_reference'][:,local]).clamp_min(0)
    delta=rt.base.groupwise_mean(predicted-batch['plate_control'][:,local],batch['group_index'],
                                 len(batch['target_delta']),batch['replicate_weight'])
    losses=1-rt.base.rowwise_pearson(delta,batch['target_delta'][:,local])
    return losses,codes


def backward_step(model,tokenizer,panel,table,scale,mapping,*,step,rank,run_id,decoder_batch=16):
    device=next(model.parameters()).device
    drawn,views,tasks,counts,coverage=rt.solo.draw_step(panel,mapping,step=step,rank=rank,run_id=run_id)
    torch.manual_seed(2027+71505+rank+8*step)
    generator=torch.Generator(device=device).manual_seed(2027+71506+rank+8*step)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        ce,_=rt.solo_train.condition_focused_ce(model,*rt.base.to_device(drawn,table,device),
            control_morgan=table[torch.from_numpy(drawn['control_compound']).to(device)],
            view_id=torch.from_numpy(views).to(device),generator=generator,
            full_mask_probability=.5,guidance_dropout=.1,mask_schedule='linear')
    (ce/8).backward();ce_value=float(ce.detach());del ce
    records=[]
    if tasks:
        delta=rt.base.delta_to_device(drawn,table,device)
        for view in (0,1):
            selected=[i for i,(_,v) in enumerate(tasks) if v==view]
            if not selected:continue
            batch=subset_groups(delta,drawn,selected)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                losses,codes=view_delta(model,tokenizer,batch,view=view,scale=scale,decoder_batch=decoder_batch)
            # Sum of the same equally weighted per-biological-group correlations.
            weight=2.5/float(counts[view]);(losses.sum()*weight).backward()
            if codes.grad is None or not torch.isfinite(codes.grad).all():raise ValueError('Decoder code gradient invalid')
            norms=torch.zeros(len(selected),device=device)
            norms.index_add_(0,batch['group_index'],codes.grad.float().square().sum((1,2)))
            if not bool((norms>0).all()):raise ValueError('Some complete group has zero code gradient')
            values=losses.detach().float().cpu().tolist()
            records.extend(dict(group=tasks[i][0],view=view,loss=loss,global_weight=weight)
                           for i,loss in zip(selected,values))
            del losses,codes,batch
        del delta
    if any(p.grad is not None for p in tokenizer.parameters()):raise ValueError('Frozen tokenizer received parameter gradients')
    return dict(ce=ce_value,delta=float(np.mean([r['loss'] for r in records])) if records else None,
                response=records,coverage=coverage,ce_rows=drawn['rows'].tolist(),
                global_response_view_counts=counts.tolist())
