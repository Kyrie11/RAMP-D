"""Bounded proposal selection, not verification or calibrated real-world support.
Select after feedback from a finite pool with a reserved likelihood quota.
Task relevance is a generated candidate-proximity proxy, never target labels.
"""
import math
import torch
from .persistent_actor_modes import materialize_top_worlds
from .world_witness_expansion import response_queries, expand_queries, refined_response


def _key(row):
    return row['scene_mode'], tuple(row['local_modes'])


@torch.no_grad()
def candidate_actor_priority(pred, candidate, actors):
    """Minimum aligned distance over positive proposal paths, not collision/TTC."""
    xy=pred['xy'][0]; lp=pred['local_log_weights'][0]
    if candidate.shape!=(1,xy.shape[-2],3) or not torch.isfinite(candidate).all():raise ValueError('candidate roster')
    if len(set(actors))!=len(actors) or any(type(i) is not int or not 0<=i<xy.shape[1] for i in actors):raise ValueError('actor roster')
    d=(xy-candidate[0,None,None,None,:,:2]).norm(dim=-1).amin(-1).masked_fill(~lp.isfinite(),torch.inf).amin((0,2))
    return sorted(actors,key=lambda i:(float(d[i]),i))


@torch.no_grad()
def choose_refined_pool(pred, inputs, candidate, adapter, actors, *, budget=16, max_query_actors=8, pool_multiplier=3, likelihood_fraction=.5, required=(), resource_polygons=None):
    """One shared pool, one feedback pass, then select by actual post-feedback roles.
    `resource_polygons`: optional explicitly supplied task polygons in the same
    local frame. They are sampled occupancy proxies with frozen headings.
    Omitted roles and unexpanded mass are explicit, not zero probabilities.
    """
    if type(budget) is not int or budget<1 or type(max_query_actors) is not int or max_query_actors<1 or type(pool_multiplier) is not int or pool_multiplier<1 or not 0<=likelihood_fraction<=1:raise ValueError('selection settings')
    required=list(dict.fromkeys((k,tuple(l)) for k,l in required))
    if len(required)>budget:raise ValueError('mandatory budget')
    anchor=inputs['history'][:,:,-1,:2];rank=candidate_actor_priority(pred,candidate,actors);focus=rank[:max_query_actors]
    queries=response_queries(pred,anchor[0],focus)
    order=sorted(queries,key=lambda q:(focus.index(int(q.split(':')[0])),q.split(':')[1]=='wait',q))
    top=materialize_top_worlds(pred,budget=budget*pool_multiplier,required=required)
    # Add per-actor response witnesses to the high-mass pool; no actual labels.
    witness=expand_queries(pred,queries,budget=max(1,len(required)+len(queries)),required=required,query_priority=order)
    union=dict.fromkeys([_key(r) for r in top['worlds']]+[_key(r) for r in witness['worlds']]);pool=materialize_top_worlds(pred,budget=len(union),required=list(union))
    rr=adapter.refine_worlds(inputs,candidate,pool);dist=refined_response(rr,anchor);bins=dist['hit_bins'][0];H=rr['xy'].shape[-2]
    mass=[r['probability'] for r in pool['worlds']];keys=[_key(r) for r in pool['worlds']];n=len(keys)
    roles={};weights={}
    for rank_i,i in enumerate(focus):
        for label,mask in [('wait',bins[:,i]==0),('early',(bins[:,i]>0)&(bins[:,i]<=H//2)),('late',bins[:,i]>H//2)]:
            name=f'{i}:{label}';roles[name]=mask.tolist();weights[name]=1/(1+rank_i)
    if resource_polygons:
        resource=sampled_resource_roles(rr['xy'],inputs,resource_polygons,focus)
        for name,mask in resource.items():roles[name]=mask;weights[name]=2.0
    # Coverage is positive-mass proposal coverage; explicit zero-weight mandatory
    # atoms remain selected but do not pretend to contribute statistical support.
    live={q for q,m in roles.items() if any(v and mass[i]>0 for i,v in enumerate(m))}
    structural_live={q for q,m in roles.items() if any(m)}
    chosen=[keys.index(z) for z in required];target=min(n,budget)
    likelihood_slots=min(target,max(len(chosen),math.ceil(budget*likelihood_fraction)))
    for i in sorted(range(n),key=lambda i:(-mass[i],keys[i])):
        if len(chosen)>=likelihood_slots:break
        if i not in chosen:chosen.append(i)
    def covered():return {q for q in live if any(roles[q][i] and mass[i]>0 for i in chosen)}
    while len(chosen)<target:
        missing=live-covered()
        i=max((i for i in range(n) if i not in chosen),key=lambda i:(math.fsum(weights[q] for q in sorted(missing) if roles[q][i] and mass[i]>0),mass[i],-i))
        chosen.append(i)
    def subset(rows):
        s=[rows[i] for i in chosen];return s
    out_rows=subset(pool['worlds']);total=math.fsum(r['probability'] for r in out_rows);res=max(0.,1-total)
    result=dict(pool,worlds=out_rows,represented_mass=total,residual=res)
    refined=dict(rr,xy=rr['xy'][:,chosen],assignments=subset(rr['assignments']),probabilities=subset(rr['probabilities']),represented_mass=total,residual=res)
    # Remove pool-indexed auxiliary tensors, not aligned with selected roster.
    refined={k:v for k,v in refined.items() if k in ('xy','assignments','probabilities','represented_mass','residual','scope','real_world_residual','formal_sc')}
    return result,refined,dict(pool_worlds=n,pool_mass=pool['represented_mass'],focus_actors=focus,omitted_query_actors=len(actors)-len(focus),available_pool_roles=len(live),selected_pool_roles=len(covered()),uncovered_pool_roles=sorted(live-covered()),resource_role_count=sum(q.startswith('resource:') for q in live),structural_available_pool_roles=len(structural_live),structural_selected_pool_roles=sum(any(roles[q][i] for i in chosen) for q in structural_live),scope='POST_FEEDBACK_TASK_PROXIMITY_HEURISTIC_NOT_VERIFICATION')


def sampled_resource_roles(xy,inputs,polygons,actors):
    """Sampled contact, re-evaluated after feedback; fixed anchor heading proxy.
    Only explicit task polygons, no invented map semantics. No continuous claim.
    """
    from shapely.geometry import Polygon
    if xy.ndim!=5 or xy.shape[0]!=1 or not torch.isfinite(xy).all():raise ValueError('resource paths')
    cur=inputs['history'][0,:,-1];out={}
    for name,points in polygons.items():
        poly=Polygon(points)
        if not isinstance(name,str) or not name or not poly.is_valid or poly.area<=0:raise ValueError('task resource polygon')
        for i in actors:
            c,s,L,W=map(float,cur[i,[3,2,6,7]])
            if min(L,W)<=0 or abs(c*c+s*s-1)>1e-3:raise ValueError('resource footprint')
            offsets=[(c*a-s*b,s*a+c*b) for a,b in ((-L/2,-W/2),(L/2,-W/2),(L/2,W/2),(-L/2,W/2))]
            series=[]
            for path in xy[0,:,i].detach().cpu().tolist():
                series.append([poly.intersects(Polygon([(x+dx,y+dy) for dx,dy in offsets])) for x,y in [cur[i,:2].tolist()]+path])
            out[f'resource:{name}:{i}:enter']=[any(not a and b for a,b in zip(v,v[1:])) for v in series]
            out[f'resource:{name}:{i}:release']=[any(a and not b for a,b in zip(v,v[1:])) for v in series]
            out[f'resource:{name}:{i}:occupied_end']=[v[-1] for v in series]
            out[f'resource:{name}:{i}:never_occupied']=[not any(v) for v in series]
    return out


def partial_prediction_review(mass,allowed,residual):
    """Conservative per-row identification bounds over unknown finite proposal
    mass AND allowed truth. No independent normalization of selected worlds.
    Bounds aggregate per-row extrema (may be loose under shared-world coupling).
    None denotes an infinite support NLL endpoint; not a finite clipped score.
    """
    from .trajectory_response_mass import allowed_mass_range
    m=allowed_mass_range(mass,allowed,residual);info=m['informative'];lo=mass[...,1:].sum(-1);hi=(lo+residual[:,None]).clamp(max=1)
    yes=allowed[...,1:].any(-1);no=allowed[...,0];low=torch.minimum(torch.where(yes,(1-hi).square(),torch.inf),torch.where(no,lo.square(),torch.inf));high=torch.maximum(torch.where(yes,(1-lo).square(),-torch.inf),torch.where(no,hi.square(),-torch.inf))
    return dict(brier_lower=low,brier_upper=high,horizon_width=hi-lo,allowed_lower=m['lower'],allowed_upper=m['upper'],informative=info)
