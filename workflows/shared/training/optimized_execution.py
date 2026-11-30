"""Second-stage execution candidate. No architecture, sampling, or loss change."""

# Allow direct execution from a checkout as well as module execution.
from pathlib import Path as _SourcePath
import sys as _source_sys

_source_root = str(_SourcePath(__file__).resolve().parents[3])
if _source_root not in _source_sys.path:
    _source_sys.path.insert(0, _source_root)

from collections import OrderedDict
from contextlib import contextmanager
import numpy as np
import torch
import torch.distributed as dist
import workflows.shared.runtime as rt
import workflows.shared.training.batched_response as batched

ORIGINAL_DRAW=rt.solo.draw_step
ROW_KEYS=('delta_rows','delta_compound','delta_scalars','delta_reference_features',
          'delta_control_compound','delta_model_reference','delta_plate_control',
          'delta_replicate_weight','delta_control_code')
STATIC_KEYS=('delta_gene_ids','delta_hvg_local')


class GroupCache:
    def __init__(self,panel,limit=128<<20):
        self.panel=panel;self.limit=limit;self.bytes=0;self.entries=OrderedDict();self.costs={}
        self.hits=0;self.misses=0

    def rows(self,gid):
        if gid not in self.costs:
            p=self.panel;g=p.delta_groups[gid]
            cond=np.column_stack([p.compound[g].astype(np.float64),p.scalars[g].astype(np.float64),
                                  p.context[g].astype(np.float64),p.reference.row_group[g].astype(np.float64)])
            self.costs[gid]=len(np.unique(cond,axis=0))
        return self.costs[gid]

    def assemble(self,rows,views,groups):
        batch=rt.solo.assemble(self.panel,rows,views,[])
        if not groups:return batch
        available={g:self.entries[g] for g in groups if g in self.entries}
        missing=list(dict.fromkeys(g for g in groups if g not in available))
        # Reuse exactly the original complete-group target/control calculation.
        new={}
        if missing:
            raw=rt.solo.assemble(self.panel,rows,views,missing)
            for i,gid in enumerate(missing):
                take=np.flatnonzero(raw['delta_group_index']==i)
                item={k:np.array(raw[k][take],copy=True) for k in ROW_KEYS if k in raw}
                item['delta_target']=np.array(raw['delta_target'][i:i+1],copy=True)
                item.update({k:raw[k] for k in STATIC_KEYS})
                new[gid]=item
        selected=[]
        for gid in groups:
            if gid in self.entries:
                self.hits+=1;item=self.entries.pop(gid);self.entries[gid]=item
            else:
                self.misses+=1;item=new[gid] if gid in new else available[gid]
                size=sum(v.nbytes for k,v in item.items() if k not in STATIC_KEYS)
                if size<=self.limit:
                    while self.entries and self.bytes+size>self.limit:
                        _,old=self.entries.popitem(last=False)
                        self.bytes-=sum(v.nbytes for k,v in old.items() if k not in STATIC_KEYS)
                    self.entries[gid]=item;self.bytes+=size
            selected.append(item)
        for key in ROW_KEYS+('delta_target',):
            if key in selected[0]:batch[key]=np.concatenate([item[key] for item in selected],axis=0)
        batch['delta_group_index']=np.repeat(np.arange(len(groups),dtype=np.int64),[len(x['delta_rows']) for x in selected])
        batch.update({key:selected[0][key] for key in STATIC_KEYS})
        return batch


CACHES={}
def cache(panel):
    if panel not in CACHES:CACHES[panel]=GroupCache(panel)
    return CACHES[panel]


def draw(panel,mapping,*,step,rank,run_id,balance=True,cached=True):
    assert run_id=='R2'
    rows,views=rt.solo.global_ce(panel,step)
    assignments,counts,report=rt.solo.selected_tasks(panel,mapping,rows,views,world=8)
    c=cache(panel)
    if balance:
        tasks=sorted(task for a in assignments for task in a)
        genes=[len(panel.gene_ids),len(panel.hvg_local)]
        cost={task:c.rows(task[0])*(len(panel.gene_ids)+genes[task[1]]) for task in tasks}
        assignments=[[] for _ in range(8)];loads=[0]*8
        for task in sorted(tasks,key=lambda t:(-cost[t],t)):
            worker=min(range(8),key=lambda r:(loads[r],r))
            assignments[worker].append(task);loads[worker]+=cost[task]
        assert sorted(task for a in assignments for task in a)==tasks
        report=dict(report,per_rank_group_counts=[len(x) for x in assignments],
                    prior_estimated_rank_cost=report['estimated_rank_cost'],estimated_rank_cost=loads,
                    per_rank_condition_rows=[sum(c.rows(g) for g,_ in a) for a in assignments],
                    cost_model='compressed_condition_rows_times_control_plus_output_genes')
    local=slice(rank*16,(rank+1)*16);tasks=assignments[rank];groups=[g for g,_ in tasks]
    batch=c.assemble(rows[local],views[local],groups) if cached else rt.solo.assemble(panel,rows[local],views[local],groups)
    assert len(batch['rows'])==16 and np.bincount(views[local],minlength=2).tolist()==[8,8]
    return batch,views[local],tasks,counts,report


@contextmanager
def execution(model,*,reference_batch=32,balance=True,cached=True):
    previous=rt.solo.draw_step;micro=model.reference.microbatch
    model.reference.microbatch=reference_batch
    def current(*a,**kw):return draw(*a,**kw,balance=balance,cached=cached)
    rt.solo.draw_step=current
    try:yield
    finally:rt.solo.draw_step=previous;model.reference.microbatch=micro


def consensus(digest):
    value=torch.tensor(list(bytes.fromhex(digest)),dtype=torch.uint8,device=torch.cuda.current_device())
    gathered=torch.empty((8*32,),dtype=torch.uint8,device=value.device)
    dist.all_gather_into_tensor(gathered,value)
    if not bool((gathered.view(8,32)==value).all()):raise ValueError('Complete group/view union mismatch')


def backward_step(model,*a,reference_batch=32,balance=True,cached=True,decoder_batch=32,**kw):
    with execution(model,reference_batch=reference_batch,balance=balance,cached=cached):
        return batched.backward_step(model,*a,decoder_batch=decoder_batch,**kw)
