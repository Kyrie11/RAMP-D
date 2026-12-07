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
def choose_refined_pool(pred, inputs, candidate, adapter, actors, *, budget=16, max_query_actors=8, pool_multiplier=3, likelihood_fraction=.5, required=(), resource_polygons=None, required_actors=(), resource_heading_policy="anchor"):
    """One shared pool, one feedback pass, then select by actual post-feedback roles.
    `resource_polygons`: optional explicitly supplied task polygons in the same
    local frame. They are sampled occupancy proxies with frozen headings.
    Omitted roles and unexpanded mass are explicit, not zero probabilities.
    """
    if type(budget) is not int or budget<1 or type(max_query_actors) is not int or max_query_actors<1 or type(pool_multiplier) is not int or pool_multiplier<1 or not 0<=likelihood_fraction<=1:raise ValueError('selection settings')
    required=list(dict.fromkeys((k,tuple(l)) for k,l in required))
    if len(required)>budget:raise ValueError('mandatory budget')
    anchor=inputs['history'][:,:,-1,:2];rank=candidate_actor_priority(pred,candidate,actors)
    requested=list(dict.fromkeys(required_actors))
    if not set(requested)<=set(actors) or len(requested)>max_query_actors:raise ValueError('required task actor budget/roster')
    focus=(requested+[i for i in rank if i not in requested])[:max_query_actors]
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
        resource=sampled_resource_roles(rr['xy'],inputs,resource_polygons,focus,heading_policy=resource_heading_policy)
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
    return result,refined,dict(pool_worlds=n,pool_mass=pool['represented_mass'],focus_actors=focus,required_task_actors=requested,resource_heading_policy=resource_heading_policy,omitted_query_actors=len(actors)-len(focus),available_pool_roles=len(live),selected_pool_roles=len(covered()),uncovered_pool_roles=sorted(live-covered()),resource_role_count=sum(q.startswith('resource:') for q in live),structural_available_pool_roles=len(structural_live),structural_selected_pool_roles=sum(any(roles[q][i] for i in chosen) for q in structural_live),scope='POST_FEEDBACK_TASK_PROXIMITY_HEURISTIC_NOT_VERIFICATION')


def sampled_resource_events(xy,inputs,polygons,actors,*,heading_policy='anchor',work=None):
    """One footprint per actor/world/knot, shared across all resources.
    AABB rejection is only a broad phase. Exact sampled polygon intersection
    follows for every candidate; boundary touch is still included. This is a
    pose proxy, not a swept-footprint or capacity certificate.
    """
    from shapely.geometry import Polygon
    from shapely.prepared import prep
    if heading_policy not in ('anchor','velocity_proxy'):raise ValueError('heading policy')
    if xy.ndim!=5 or xy.shape[0]!=1 or not torch.isfinite(xy).all():raise ValueError('resource paths')
    from .rea_encoder import current_anchor
    cur=current_anchor(inputs)[0];out={};H=xy.shape[-2]
    if len(set(actors))!=len(actors) or any(type(i)!=int or not 0<=i<xy.shape[2] for i in actors):raise ValueError('resource actor roster')
    if heading_policy=='velocity_proxy':
        dt=inputs['dt'][0].detach().cpu().tolist()
        if len(dt)!=H or any(not math.isfinite(t) or t<=p for p,t in zip([0.]+dt,dt)):raise ValueError('resource clock')
    else:dt=None
    regions={}
    for name,points in polygons.items():
        poly=Polygon(points)
        if not isinstance(name,str) or not name or not poly.is_valid or poly.area<=0:raise ValueError('task resource polygon')
        regions[name]=(prep(poly),poly.bounds)
    nfoot=npoly=ntests=0
    for i in actors:
        c0,s0,L,W=map(float,cur[i,[3,2,6,7]])
        if not all(math.isfinite(v) for v in (c0,s0,L,W)) or min(L,W)<=0 or abs(c0*c0+s0*s0-1)>1e-3:raise ValueError('resource footprint')
        series={name:[] for name in regions};paths=xy[0,:,i].detach().cpu().tolist()
        for path in paths:
            c,s=c0,s0;points=[cur[i,:2].tolist()]+path;rows={name:[] for name in regions}
            for j,(x,y) in enumerate(points):
                if j and dt is not None:
                    dx,dy=x-points[j-1][0],y-points[j-1][1];dist=math.hypot(dx,dy);step=dt[j-1]-(dt[j-2] if j>1 else 0.)
                    if dist/step>.2:c,s=dx/dist,dy/dist
                # Preserve original arithmetic association, including exact
                # floating-point boundary contacts at sampled positions.
                vertices=[(x+(c*a-s*b),y+(s*a+c*b)) for a,b in ((-L/2,-W/2),(L/2,-W/2),(L/2,W/2),(-L/2,W/2))]
                xl,yl=min(v[0] for v in vertices),min(v[1] for v in vertices);xh,yh=max(v[0] for v in vertices),max(v[1] for v in vertices);nfoot+=1;foot=None
                for name,(poly,(a,b,d,e)) in regions.items():
                    if xh<a or d<xl or yh<b or e<yl:hit=False
                    else:
                        if foot is None:foot=Polygon(vertices);npoly+=1
                        hit=bool(poly.intersects(foot));ntests+=1
                    rows[name].append(hit)
            for name in regions:series[name].append(rows[name])
        for name,seq in series.items():
            enter=[next((j for j,(a,b) in enumerate(zip(v,v[1:]),1) if not a and b),0) for v in seq];release=[next((j for j,(a,b) in enumerate(zip(v,v[1:]),1) if a and not b),0) for v in seq]
            out[f'resource:{name}:{i}']=dict(sampled_occupancy=seq,initial_occupied=[v[0] for v in seq],first_enter_bin=enter,first_release_bin=release,occupied_end=[v[-1] for v in seq],never_occupied=[not any(v) for v in seq],heading_policy=heading_policy,scope='SAMPLED_POSE_PROXY_NOT_CONTINUOUS_RESOURCE_CERTIFICATE')
    if work is not None:work.update(footprint_knots=nfoot,polygon_constructions=npoly,exact_intersections=ntests,potential_pairs=nfoot*len(regions))
    return out


def sampled_resource_roles(xy,inputs,polygons,actors,*,heading_policy='anchor'):
    out={}
    for name,r in sampled_resource_events(xy,inputs,polygons,actors,heading_policy=heading_policy).items():
        out[name+':enter']=[x>0 for x in r['first_enter_bin']];out[name+':release']=[x>0 for x in r['first_release_bin']];out[name+':occupied_end']=r['occupied_end'];out[name+':never_occupied']=r['never_occupied'];out[name+':initial_occupied']=r['initial_occupied']
    return out


def resource_event_mass(events,weights,residual):
    """Mass intervals for sampled resource events. weights may be exact selected
    atom masses or empirical draw weights, never silently normalized."""
    w=[float(x) for x in weights];residual=float(residual)
    if not w or any(not math.isfinite(x) or x<0 for x in w) or not math.isfinite(residual) or residual<0 or abs(math.fsum(w)+residual-1)>2e-6:raise ValueError('resource mass')
    out={}
    for key,r in events.items():
        n=len(r['sampled_occupancy'])
        if n==0:raise ValueError('resource roster')
        H=len(r['sampled_occupancy'][0])-1
        if n!=len(w) or H<1 or any(len(v)!=H+1 or any(type(b)!=bool for b in v) for v in r['sampled_occupancy']):raise ValueError('resource roster')
        seq=r['sampled_occupancy']
        expected=dict(initial_occupied=[v[0] for v in seq],occupied_end=[v[-1] for v in seq],never_occupied=[not any(v) for v in seq],first_enter_bin=[next((j for j,(a,b) in enumerate(zip(v,v[1:]),1) if not a and b),0) for v in seq],first_release_bin=[next((j for j,(a,b) in enumerate(zip(v,v[1:]),1) if a and not b),0) for v in seq])
        if any(r.get(k)!=v for k,v in expected.items()):raise ValueError('resource event/occupancy mismatch')
        def bounds(mask):
            if len(mask)!=n:raise ValueError('resource mass roster')
            lo=min(1.,math.fsum(a for a,b in zip(w,mask) if b));return [lo,min(1.,lo+residual)]
        last_occupied=[max((j for j,b in enumerate(v) if b),default=-1) for v in seq]
        out[key]=dict(initial_occupied=bounds(r['initial_occupied']),sampled_occupied=[bounds([v[j] for v in r['sampled_occupancy']]) for j in range(H+1)],entered_by=[bounds([0<b<=j for b in r['first_enter_bin']]) for j in range(1,H+1)],released_by=[bounds([0<b<=j for b in r['first_release_bin']]) for j in range(1,H+1)],clear_sampled_suffix=[bounds([k<j for k in last_occupied]) for j in range(H+1)],reentry_after_release=bounds([any(0<k<j and not a and b for j,(a,b) in enumerate(zip(v,v[1:]),1)) for v,k in zip(seq,r['first_release_bin'])]),scope='FINITE_PROPOSAL_SAMPLED_EVENT_MASS_NOT_REAL_SUPPORT')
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
