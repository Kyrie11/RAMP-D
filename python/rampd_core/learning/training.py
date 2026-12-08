"""Small pilot training, fixed seeds and one active loss. No Native dependency."""
import math, random
import torch
from ..datasets.collate import collate
from .joint_decoder import FactualJointModel
from .masked_losses import joint_nll,metric_sums,scene_mode_quality_loss,weak_motion_event_aux

def _batches(rows,batch_size,order=None):
    order=list(range(len(rows))) if order is None else order
    for i in range(0,len(order),batch_size): yield collate([rows[j] for j in order[i:i+batch_size]])

def to_device(batch,device):
    return {k:({a:b.to(device) for a,b in v.items()} if isinstance(v,dict) else v.to(device)) for k,v in batch.items()}

@torch.no_grad()
def evaluate(model,rows,batch_size=2,device='cpu',*,include_radial=False):
    model.eval(); totals={}; nll=0.; radial=0.
    for b in _batches(rows,batch_size):
        b=to_device(b,device); p=model(b['inputs'],b['candidate']); l=joint_nll(p,b['target'],b['valid']); s=metric_sums(p,b['target'],b['valid'],b['cv'])
        if l is None: continue
        nll+=float(l)*s['knots']
        if include_radial:radial+=float(joint_nll(p,b['target'],b['valid'],family='radial_laplace'))*s['knots']
        for k,v in s.items(): totals[k]=totals.get(k,0)+v
    n=totals.get('knots',0); a=totals.get('actors',0)
    if not n or not a: raise ValueError('evaluation has no valid labels')
    result=dict(valid_knots=n,valid_actors=a,scenes=totals['scenes'],joint_nll_per_knot=nll/n,top1_ADE_m=totals['top1_sum']/n,joint_minADE_m=totals['joint_min_sum']/n,cv_ADE_m=totals['cv_sum']/n,top1_last_valid_FDE_m=totals['top1_fde_sum']/a)
    if include_radial:result['radial_nll_per_knot']=radial/n
    return result

def fit(train,val,*,epochs=10,batch_size=2,seed=7,d=64,modes=3,neighbors=16,lr=.001,device='cpu',freeze_encoder=False,diagnostic_overfit=False,residual_init="cv",objective="gaussian",selection="nll",weight_decay=.01,motion_context=False,soft_gate=False,query_modes=False,local_history=False,anchor_cv=False,trajectory_modes=False,mode_quality_weight=0.,mode_quality_temperature=.2,weak_event_weight=0.,weak_event_relevance=0.,partial_start_weight=0.):
    if not math.isfinite(partial_start_weight) or partial_start_weight<0:raise ValueError('partial start configuration')
    if partial_start_weight and weak_event_weight:raise ValueError('do not double count overlapping start targets; compare separate ablations')
    if not math.isfinite(mode_quality_weight) or mode_quality_weight<0 or not math.isfinite(mode_quality_temperature) or mode_quality_temperature<=0: raise ValueError('mode quality configuration')
    if not math.isfinite(weak_event_weight) or weak_event_weight<0 or not math.isfinite(weak_event_relevance) or weak_event_relevance<0:raise ValueError('weak event configuration')
    if objective not in ('gaussian','radial_laplace') or selection not in ('nll','ade') or not math.isfinite(weight_decay) or weight_decay<0: raise ValueError('objective/selection/decay')
    if not train or not val or epochs<1 or batch_size<1 or not math.isfinite(lr) or lr<=0: raise ValueError('training configuration')
    from ..datasets.factual_dataset import IndexedCacheRows
    tr_ids=train.identities() if isinstance(train,IndexedCacheRows) else train
    va_ids=val.identities() if isinstance(val,IndexedCacheRows) else val
    if any(r['split']!='training' or r.get('training_allowed') is not True for r in tr_ids) or any(r['split']!='validation' or r.get('training_allowed') is not False for r in va_ids): raise ValueError('split/authorization')
    if {r['scenario_id'] for r in tr_ids}&{r['scenario_id'] for r in va_ids} or {r['source_digest'] for r in tr_ids}&{r['source_digest'] for r in va_ids}: raise ValueError('train/validation overlap')
    if diagnostic_overfit: train=train[:1]
    torch.manual_seed(seed); rng=random.Random(seed); model=FactualJointModel(d,modes,neighbors,motion_context=motion_context,soft_gate=soft_gate,query_modes=query_modes,local_history=local_history,anchor_cv=anchor_cv,trajectory_modes=trajectory_modes).to(device)
    if residual_init not in ("cv","legacy"): raise ValueError("residual initialization")
    if residual_init=="cv":
        torch.nn.init.zeros_(model.decode[-1].weight); torch.nn.init.zeros_(model.decode[-1].bias)
    if freeze_encoder:
        for p in model.encoder.parameters(): p.requires_grad_(False)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=weight_decay)
    key=('radial_nll_per_knot' if objective=='radial_laplace' else 'joint_nll_per_knot') if selection=='nll' else 'top1_ADE_m'
    def eval_rows(rows):return evaluate(model,rows,batch_size,device,include_radial=objective=='radial_laplace')
    history=[dict(epoch=0,train=eval_rows(train),validation=eval_rows(val))]
    best=history[0]['train' if diagnostic_overfit else 'validation'][key]
    best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; best_epoch=0
    for epoch in range(1,epochs+1):
        model.train(); order=list(range(len(train)));rng.shuffle(order); grad=[]; loss_sum=0.; loss_n=0; group_grad={}; quality_sum=0.; quality_batches=0;event_sum=0.;event_batches=0;event_counts=[0,0];partial_count=0;partial_sum=0.;partial_batches=0
        for b in _batches(train,batch_size,order):
            b=to_device(b,device); optimizer.zero_grad(set_to_none=True); pred=model(b['inputs'],b['candidate']); loss=joint_nll(pred,b['target'],b['valid'],family=objective)
            if loss is None: continue
            if not torch.isfinite(loss): raise ValueError('nonfinite loss')
            nk=int(b['valid'].sum()); loss_sum+=float(loss.detach())*nk; loss_n+=nk
            # Separate diagnostic term; no change to declared density or NLL evaluation.
            if mode_quality_weight:
                quality=scene_mode_quality_loss(pred['logits'],pred['xy'],b['target'],b['valid'],temperature_m=mode_quality_temperature)
                if quality is not None:
                    quality_sum+=float(quality.detach());quality_batches+=1;loss=loss+mode_quality_weight*quality
            if weak_event_weight and b['target'].shape[-2]>=6:
                ev,counts=weak_motion_event_aux(pred,b['inputs'],b['candidate'],b['target'],b['valid'],relevance_weight=weak_event_relevance)
                if ev is not None:
                    loss=loss+weak_event_weight*ev;event_sum+=float(ev.detach());event_batches+=1;event_counts=[a+b for a,b in zip(event_counts,counts)]
            if partial_start_weight:
                from .factual_event_views import partial_start_aux
                auxiliary,n=partial_start_aux(pred,b['inputs'],b['target'],b['valid'])
                if auxiliary is not None:
                    loss=loss+partial_start_weight*auxiliary;partial_count+=n;partial_sum+=float(auxiliary.detach());partial_batches+=1
            loss.backward()
            for name,module in [('encoder',model.encoder),('candidate',model.candidate),('decoder',model.decode),('mode_logits',model.trajectory_score if trajectory_modes else (model.query_logits if query_modes else model.logits))]:
                g=math.sqrt(sum(float(p.grad.detach().square().sum()) for p in module.parameters() if p.grad is not None)); group_grad[name]=max(group_grad.get(name,0.),g)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True); grad.append(float(norm)); optimizer.step()
        if not grad: raise ValueError('no active training loss')
        tm=eval_rows(train); vm=eval_rows(val)
        history.append(dict(epoch=epoch,train=tm,validation=vm,grad_norm_max=max(grad),grad_group_max=group_grad,optimization_batch_objective_per_knot=loss_sum/loss_n,mode_quality_batch_mean=quality_sum/quality_batches if quality_batches else None,mode_quality_active_batches=quality_batches,weak_event_batch_mean=event_sum/event_batches if event_batches else None,weak_event_active_batches=event_batches,weak_event_counts=event_counts,partial_start_targets=partial_count,partial_start_batch_mean=partial_sum/partial_batches if partial_batches else None))
        criterion=(tm if diagnostic_overfit else vm)[key]
        if criterion<best:
            best=criterion; best_epoch=epoch; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    checkpoint_train=eval_rows(train)
    overfit_pass=None
    if diagnostic_overfit:
        initial=history[0]['train']; floor=math.log(2*math.pi)
        excess0=max(initial['joint_nll_per_knot']-floor,0.); excess1=max(checkpoint_train['joint_nll_per_knot']-floor,0.)
        overfit_pass=bool((excess0>1e-6 and excess1<=.8*excess0) or (checkpoint_train['top1_ADE_m']<=.8*initial['top1_ADE_m']) or (initial['top1_ADE_m']<=.05 and checkpoint_train['top1_ADE_m']<=.05))
    return model,dict(checkpoint_training=checkpoint_train,overfit_diagnostic_pass=overfit_pass,active_heads=['joint'],inactive_heads=['event','occupancy','observation','viability','margin','deadline','causal'],seed=seed,settings=dict(d=d,modes=modes,neighbors=neighbors,epochs=epochs,batch_size=batch_size,lr=lr,freeze_encoder=freeze_encoder,diagnostic_overfit=diagnostic_overfit,device=device,residual_init=residual_init,objective=objective,selection=selection,weight_decay=weight_decay,motion_context=motion_context,soft_gate=soft_gate,query_modes=query_modes,local_history=local_history,anchor_cv=anchor_cv,trajectory_modes=trajectory_modes,mode_quality_weight=mode_quality_weight,mode_quality_temperature=mode_quality_temperature,weak_event_weight=weak_event_weight,weak_event_relevance=weak_event_relevance,partial_start_weight=partial_start_weight),best_epoch=best_epoch,history=history,checkpoint_validation=eval_rows(val),scope='PILOT_FACTUAL_NOT_COUNTERFACTUAL_NOT_SC',selection_metric=key,training_objective=objective,gaussian_metrics_fixed_sigma_m=1.0)
