"""Declared external-closure extension of finite motion atoms.
A genuine common-world interface test, not a trained Event/Observation kernel,
actuated controller, or continuous verifier. Conditional protocol probabilities
are explicitly supplied for the FULL declared protocol roster per scene mode.
The same clock path drives per-agent context and endpoint marks. No reweighting
from independent response/observation heads.
"""
from dataclasses import replace
from fractions import Fraction as Q
import math
import torch
from .world_context import RegionContext,ClosureHypothesis
from .task_world_selection import sampled_resource_roles
from .trajectory_response_mass import trajectory_first_hit_mass
from ..datasets.world_distribution import partial_coupled_mark_mass


def receipt_state(h,t,actor_id):
    if not h.delivery_enabled:return False
    if h.actor_receipts is not None:
        r=dict(h.actor_receipts)
        if actor_id not in r:return None
        return r[actor_id] is not None and t>=Q(str(r[actor_id]))
    planned=Q(str(h.effective if h.planned_on is None else h.planned_on))
    return t>=(Q(str(h.receipt_at)) if h.receipt_at is not None else planned+Q(str(h.receipt_delay)))


@torch.no_grad()
def rollout_declared_closure(adapter,inputs,candidate,proposal,*,scene_id,actor_ids,cutoff,polygon,hypotheses,conditional_probabilities):
    if inputs['history'].shape[0]!=1 or len(actor_ids)!=inputs['history'].shape[1] or len(set(actor_ids))!=len(actor_ids) or not actor_ids or not scene_id:raise ValueError('scene identity')
    h=tuple(hypotheses);K=adapter.base.modes
    q=torch.as_tensor(conditional_probabilities,dtype=torch.float64)
    if not h or not all(isinstance(v,ClosureHypothesis) for v in h) or len({v.world_id for v in h})!=len(h) or q.shape!=(K,len(h)) or not torch.isfinite(q).all() or (q<0).any() or not torch.allclose(q.sum(-1),torch.ones(K,dtype=q.dtype),rtol=0,atol=1e-9):raise ValueError('conditional protocol roster')
    # The adapter checks original mass identity; validate again before product.
    base=proposal['worlds'];total=math.fsum(r['probability'] for r in base)
    if proposal.get('scope')!='FINITE_FACTORED_PROPOSAL_ONLY' or not base or abs(total-proposal['represented_mass'])>1e-9 or abs(total+proposal['residual']-1)>1e-9 or any(not math.isfinite(r['probability']) or r['probability']<0 or type(r['scene_mode']) is not int or not 0<=r['scene_mode']<K for r in base):raise ValueError('motion proposal mass')
    H=candidate.shape[1];nominal=torch.arange(1,H+1,device=candidate.device,dtype=candidate.dtype)/10
    if not torch.allclose(inputs['dt'][0],nominal,rtol=0,atol=1e-6):raise ValueError('declared nominal 10Hz closure clock')
    cur=inputs['history'][:,:,-1];heading=cur[:,:,[3,2]];mask=inputs['actor_mask'];dims=cur[...,6:8];paths=[];audit=[];rows=[]
    for j,hyp in enumerate(h):
        group=[dict(r,probability=r['probability']*float(q[r['scene_mode'],j])) for r in base];gm=math.fsum(r['probability'] for r in group)
        ids=[f'{hyp.world_id}:{r["scene_mode"]}:'+','.join(map(str,r['local_modes'])) for r in group]
        if len(set(ids))!=len(ids):raise ValueError('world identity')
        context=RegionContext(scene_id=scene_id,actor_ids=actor_ids,cutoff=cutoff,polygon=polygon,worlds=[replace(hyp,world_id=i) for i in ids],heading=heading,actor_mask=mask,dimensions=dims)
        rr=adapter.refine_worlds(inputs,candidate,dict(proposal,worlds=group,represented_mass=gm,residual=max(0.,1-gm)),context_step=context,context_identity=dict(scene_id=scene_id,actor_ids=tuple(actor_ids),world_ids=tuple(ids),cutoff=cutoff))
        paths.append(rr['xy']);audit.append(dict(hypothesis=hyp.world_id,interval_start_context=context.audit))
        for ident,row in zip(ids,group):
            rows.append(dict(world_id=ident,protocol=hyp.world_id,assignment=(row['scene_mode'],tuple(row['local_modes'])),probability=row['probability'],event=[int(Q(str(hyp.effective))<=Q(t,10)<Q(str(hyp.expires))) for t in range(H+1)],ego_message_received=[receipt_state(hyp,Q(t,10),actor_ids[0]) for t in range(H+1)]))
    xy=torch.cat(paths,dim=1);mass=math.fsum(r['probability'] for r in rows);res=max(0.,1-mass)
    if abs(mass-total)>1e-9 or len({r['world_id'] for r in rows})!=len(rows):raise ValueError('joint probability mass or world ID')
    # Unknown receipt is an unknown observation, NOT an observed SILENCE mark.
    marks=[]
    for t in range(H+1):
        known=[dict(world_id=r['world_id'],event=r['event'][t],observation=int(r['ego_message_received'][t]),weight=r['probability']) for r in rows if r['ego_message_received'][t] is not None]
        unknown=math.fsum(r['probability'] for r in rows if r['ego_message_received'][t] is None)
        d=partial_coupled_mark_mass(known,unknown_mass=min(1.,res+unknown),support_complete=False)
        marks.append(dict(step=t,joint=[dict(event=e,observation=o,mass=v) for (e,o),v in sorted(d['joint'].items())],event_closed_mass=math.fsum(r['probability'] for r in rows if r['event'][t]),unknown_observation_mass=unknown,unexpanded_mass=res,joint_residual=d['unknown_mass']))
    actor_indices=[i for i in range(len(actor_ids)) if bool(mask[0,i]) and bool((dims[0,i]>0).all())]
    resource=sampled_resource_roles(xy,inputs,{'declared':polygon},actor_indices)
    for i,r in enumerate(rows):r['sampled_resource_roles']={k:v[i] for k,v in resource.items()}
    response=trajectory_first_hit_mass(xy.double(),cur[:,:,:2].double(),torch.tensor([[r['probability'] for r in rows]],dtype=torch.float64,device=xy.device),torch.tensor([res],dtype=torch.float64,device=xy.device))
    return dict(rows=rows,xy=xy,response=response,marks=marks,context_audit=audit,represented_mass=mass,residual=res,real_world_residual=None,scope='DECLARED_EXTERNAL_CLOSURE_COMMON_PATH_ONLY',formal_sc=False,training_allowed=False,online_allowed=False)
