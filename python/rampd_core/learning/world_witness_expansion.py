"""Finite proposal queries, NOT hard support or calibrated physical probabilities.
A query specifies an event for ONE actor over its pre-feedback local paths.
Highest-mass witness can be found without enumerating the Cartesian product.
After coupled feedback, re-evaluate every event; pre-feedback coverage is not
invariant under the feedback map. No label/realized future is accepted here.
"""
import math
import torch
from .persistent_actor_modes import materialize_top_worlds
from .trajectory_response_mass import trajectory_first_hit_mass


@torch.no_grad()
def response_queries(pred,anchor,actors,*,batch_index=0):
    """Construct planning queries from candidate paths, never actual future labels."""
    xy=pred['xy'][batch_index];K,A,L,H,_=xy.shape
    if anchor.shape!=(A,2) or not torch.isfinite(anchor).all():raise ValueError('anchor')
    hit=(xy-anchor[None,:,None,None,:]).norm(dim=-1)>=.5
    bins=torch.where(hit.any(-1),hit.int().argmax(-1)+1,0)
    q={}
    for a in actors:
        if type(a) is not int or not 0<=a<A:raise ValueError('actor')
        # Coarse event opportunities, not every individual bin. Include early,
        # late and no crossing. An exact bin can be requested by external planner.
        for name,m in [('wait',bins[:,a]==0),('early',(bins[:,a]>0)&(bins[:,a]<=H//2)),('late',bins[:,a]>H//2)]:
            q[f'{a}:{name}']=(a,m)
    return q


@torch.no_grad()
def expand_queries(pred,queries,*,budget=16,batch_index=0,required=(),query_priority=None):
    """Reserve best positive-mass assignment per query, then fill likelihood.
    Budget may leave queries uncovered; explicitly distinguish impossible in
    this proposal from unselected. Mandatory assignments (including zero mass)
    are not silently dropped. Query order is a planner heuristic.
    """
    lp=pred['local_log_weights'][batch_index].double(); prior=pred['scene_logits'][batch_index].double().log_softmax(-1);K,A,L=lp.shape
    # Use the same normalized full roster as materialization.
    if not torch.allclose(lp.logsumexp(-1),torch.zeros_like(lp[...,0]),atol=2e-6,rtol=0):raise ValueError('invalid local weights')
    lp=lp-lp.logsumexp(-1,keepdim=True); best=lp.argmax(-1);base=lp.max(-1).values
    order=list(queries) if query_priority is None else list(query_priority)
    if len(set(order))!=len(order) or set(order)!=set(queries):raise ValueError('query order')
    # Validate required before querying masks.
    if type(budget) is not int or budget<1:raise ValueError('budget')
    if required:materialize_top_worlds(pred,batch_index=batch_index,budget=len(required),required=required)
    chosen=list(dict.fromkeys((k,tuple(l)) for k,l in required))
    if len(chosen)>budget:raise ValueError('mandatory budget')
    witnesses={};event_mass={}
    for name,(a,m) in queries.items():
        if type(a) is not int or not 0<=a<A or m.shape!=(K,L) or m.dtype!=torch.bool:raise ValueError('query roster')
        m=m.to(lp.device);s=lp[:,a].masked_fill(~m,-torch.inf);event_mass[name]=float((prior.exp()*(s.logsumexp(-1)).exp()).sum())
        values,ix=s.max(-1);joint=prior+base.sum(-1)-base[:,a]+values
        k=int(joint.argmax());
        if torch.isfinite(joint[k]):
            ls=best[k].tolist();ls[a]=int(ix[k]);witnesses[name]=(k,tuple(ls))
    def covered(key,assignment):
        a,m=queries[key];k,l=assignment;return bool(m[k,l[a]])
    # Cover query priorities first, but do not spend a second slot on a query
    # already witnessed by a positive-mass selected assignment.
    def positive(assignment):
        k,l=assignment;return bool(torch.isfinite(prior[k]+lp[k,torch.arange(A,device=lp.device),list(l)].sum()))
    for q in order:
        if len(chosen)>=budget:break
        if q in witnesses and not any(covered(q,z) and positive(z) for z in chosen):
            z=witnesses[q]
            if z not in chosen:chosen.append(z)
    out=materialize_top_worlds(pred,batch_index=batch_index,budget=budget,required=chosen)
    results={}
    for q in order:
        mass=math.fsum(r['probability'] for r in out['worlds'] if covered(q,(r['scene_mode'],r['local_modes'])))
        results[q]=dict(full_factored_event_mass=event_mass[q],selected_event_mass=mass,status=('COVERED' if mass>0 else 'BUDGET_OR_ORDER_MISS' if q in witnesses else 'NO_POSITIVE_PROPOSAL_WITNESS'))
    return dict(out,queries=results,query_required_count=len(chosen),scope=out['scope'])


@torch.no_grad()
def refined_response(refined,anchor):
    """Recompute event mass AFTER coupled mapping. Residual belongs to finite proposal only."""
    xy=refined['xy'];weights=torch.tensor([refined['probabilities']],dtype=torch.float64,device=xy.device);res=torch.tensor([refined['residual']],dtype=torch.float64,device=xy.device)
    return dict(trajectory_first_hit_mass(xy.double(),anchor.double(),weights,res),scope='REFINED_FINITE_PROPOSAL_ONLY',real_world_residual=None)


class DeclaredAssignmentBridge:
    """Explicit finite hypothesis-to-atom mapping for the planner integration seam.
    Mapping is declared by the task builder, NOT a proof of physical equivalence.
    Missing mapping/budget does not change the independent verifier's support.
    A new expansion can evict nonrequired *proposal* atoms; past replay witnesses
    and the planner's independent support are unaffected.
    """
    def __init__(self,pred,mapping,*,budget=8,refine=None):
        self.pred=pred;self.mapping={w:(k,tuple(l)) for w,(k,l) in mapping.items()};self.budget=budget;self.refine=refine;self.requests=[]
        if any(not isinstance(w,str) or not w for w in self.mapping) or len(set(self.mapping.values()))!=len(self.mapping):raise ValueError('declared hypothesis mapping')
        for z in self.mapping.values():materialize_top_worlds(pred,budget=1,required=[z])
        self.current=materialize_top_worlds(pred,budget=budget)
    def initial_order(self):
        by={z:w for w,z in self.mapping.items()};return [by[z] for r in self.current['worlds'] if (z:=(r['scene_mode'],r['local_modes'])) in by]
    def request(self,world_id):
        if world_id not in self.mapping:
            self.requests.append(dict(world=world_id,status='UNMAPPED_VERIFIER_HYPOTHESIS'));return
        z=self.mapping[world_id];p=materialize_top_worlds(self.pred,budget=self.budget,required=[z]);self.current=p
        row=next(r for r in p['worlds'] if (r['scene_mode'],r['local_modes'])==z)
        receipt=dict(world=world_id,status='PROPOSAL_EXPANDED_NOT_VERIFIED',assignment=[z[0],list(z[1])],probability=row['probability'],represented_mass=p['represented_mass'],residual=p['residual'])
        if self.refine is not None:
            rr=self.refine(p)
            if rr.get('assignments')!=[(x['scene_mode'],x['local_modes']) for x in p['worlds']] or rr.get('probabilities')!=[x['probability'] for x in p['worlds']] or rr.get('residual')!=p['residual']:raise ValueError('refinement changed assignment/mass')
            receipt['refined']=True
        self.requests.append(receipt)
