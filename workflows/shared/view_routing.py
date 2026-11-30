"""Parameter-free routing: crop HVG control before shared reference encoding."""
from types import MethodType
import numpy as np
import torch


def install(model):
    # No module/parameter/buffer additions: checkpoint keys and initialization unchanged.
    object.__setattr__(model, '_unrouted_view_reference', model.view_reference)
    object.__setattr__(model, 'view_reference', MethodType(view_reference, model))
    model._view_panel = None


def bind_panel(model, panel):
    device=next(model.parameters()).device
    if model._view_panel is panel: return
    if not np.array_equal(panel.reference_gene_ids, panel.gene_ids):
        raise ValueError('Expected original Full native reference gene axis')
    model._view_panel=panel
    model._full_input_ids=torch.as_tensor(panel.reference_gene_ids,device=device)
    model._hvg_input_local=torch.as_tensor(panel.hvg_local,dtype=torch.long,device=device)
    model._hvg_input_ids=model._full_input_ids[model._hvg_input_local]


def view_reference(self,gene_ids,features,view_id):
    if self._view_panel is None: raise ValueError('Native Full/HVG axes must be bound before forward')
    if view_id.dtype!=torch.long or view_id.shape!=(len(features),): raise ValueError('Invalid view IDs')
    if not bool(((view_id==0)|(view_id==1)).all()): raise ValueError('Unknown view')
    if not torch.equal(gene_ids,self._full_input_ids): raise ValueError('Incoming Full axis changed')
    if features.shape[1:]!=(len(gene_ids),5): raise ValueError('Expected original five-channel control')
    # Preserve the original path exactly when all rows request Full.
    if bool((view_id==0).all()): return self._unrouted_view_reference(gene_ids,features,view_id)
    hvg=self._hvg_input_local
    if bool((view_id==1).all()):
        return self._unrouted_view_reference(self._hvg_input_ids,features[:,hvg],view_id)
    # Mixed CE batches have different native lengths. Encode separately and restore row order.
    full_rows=torch.nonzero(view_id==0).flatten(); hvg_rows=torch.nonzero(view_id==1).flatten()
    a=self._unrouted_view_reference(gene_ids,features[full_rows],view_id[full_rows])
    b=self._unrouted_view_reference(self._hvg_input_ids,features[hvg_rows][:,hvg],view_id[hvg_rows])
    joined=torch.cat([a,b],dim=0)
    return joined[torch.argsort(torch.cat([full_rows,hvg_rows]))]


def input_probe(model,panel):
    bind_panel(model,panel)
    was_training=model.training; model.eval()
    state=torch.random.get_rng_state(); cuda_state=torch.cuda.get_rng_state()
    try:
        row=np.asarray(panel.treated_rows[:1])
        raw=panel.reference.rows_training_features(panel.values,row,panel.context,panel.is_control,
            columns=panel.reference_local,context_control_count=panel.context_control_count,mode='eb')
        device=next(model.parameters()).device
        x=torch.as_tensor(raw,device=device).requires_grad_(True)
        ids=model._full_input_ids
        v0=torch.zeros(1,dtype=torch.long,device=device);v1=torch.ones_like(v0)
        seen=[]
        hook=model.reference.register_forward_pre_hook(lambda module,args:seen.append(args[0].detach().cpu().tolist()))
        try:
            full=model.view_reference(ids,x,v0)
            full_old=model._unrouted_view_reference(ids,x,v0)
            hvg=model.view_reference(ids,x,v1)
            hvg_explicit=model._unrouted_view_reference(model._hvg_input_ids,x[:,model._hvg_input_local],v1)
            mixed=model.view_reference(ids,x.expand(2,-1,-1),torch.tensor([0,1],device=device))
            outside=torch.ones(len(ids),dtype=torch.bool,device=device);outside[model._hvg_input_local]=False
            changed=x.detach().clone();changed[:,outside]+=7.
            perturbed=model.view_reference(ids,changed,v1)
            grad=torch.autograd.grad(hvg.square().mean(),x)[0]
        finally: hook.remove()
        full_error=float((full-full_old).abs().max());hvg_error=float((hvg-hvg_explicit).abs().max())
        invariant_error=float((hvg-perturbed).abs().max())
        mixed_error=float((mixed-torch.cat([full,hvg])).abs().max())
        outside_grad=float(grad[:,outside].abs().max()) if bool(outside.any()) else 0.
        inside_grad=float(grad[:,model._hvg_input_local].abs().max())
        expected_hvg=model._hvg_input_ids.cpu().tolist()
        if seen[2]!=expected_hvg or seen[3]!=expected_hvg or seen[-1]!=expected_hvg:
            raise ValueError('HVG encoder observed wrong gene IDs')
        if full_error!=0 or hvg_error!=0 or invariant_error!=0 or outside_grad!=0 or inside_grad<=0 or mixed_error>1e-5:
            raise ValueError(f'View routing probe failed: {full_error,hvg_error,invariant_error,outside_grad,inside_grad,mixed_error}')
        return dict(status='pass',dataset=panel.dataset,full_genes=len(ids),hvg_genes=len(expected_hvg),
            full_vs_original_max_abs=full_error,hvg_vs_explicit_crop_max_abs=hvg_error,
            non_hvg_perturbation_effect=invariant_error,non_hvg_input_gradient=outside_grad,
            hvg_input_gradient_max=inside_grad,mixed_batch_error=mixed_error,actual_encoder_gene_axes_checked=True)
    finally:
        model.train(was_training)
        torch.random.set_rng_state(state);torch.cuda.set_rng_state(cuda_state)
