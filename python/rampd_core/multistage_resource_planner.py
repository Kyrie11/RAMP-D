"""Restricted multi-observation-tree, six-state continuous candidate planner.
Independent declared support only; no real sensor or actuator authorization.
Candidate path verification is separate from finite tree synthesis. Safety-only
fallback is finite-horizon, NOT a task completion certificate or invariant set.
"""
from collections import defaultdict
from fractions import Fraction as Q
from copy import deepcopy
from functools import lru_cache
import math,time
from .curved_branch_reference import generate,box,digest,obstacle_box,PARAMS,DIST,GEOM
from .curved_tail_reference import gap
from .certificate import replay_certificate
from .footprint import SweptFootprint,VehicleGeometry
from .interval import Interval
from .model import friction_value_enclosure
from .continuous_resource_contract import resource_specs,possible_intervals
from .declared_actor_motion import actor_outer,validate_actor_motion


def geometry_for(task):
    g=VehicleGeometry(**task['geometry']) if 'geometry' in task else GEOM
    if task.get('center_reference_straight_only') and (g.center_offset_x_m!=0 or g.center_offset_y_m!=0):raise ValueError('center reference requires zero geometry offset')
    return g


def validate_task(task):
    H=task['horizon'];worlds=task['worlds'];road=task['road'];goal=task['goal']
    if type(H)!=int or not 1<=H<=12 or not worlds or task.get('declared_complete') is not True:raise ValueError('explicit finite support and horizon required')
    box(goal);geometry_for(task)
    if len(road)!=2 or any(len(r)!=2 or not all(math.isfinite(v) for v in r) or r[0]>=r[1] for r in road):raise ValueError('road')
    ref=None
    for w,z in worlds.items():
        if not isinstance(w,str) or not w or not isinstance(z['observations'],list) or len(z['observations'])!=H or any(not isinstance(o,str) or not o for o in z['observations']):raise ValueError('public trace')
        s=resource_specs(z,road)
        if s is None:raise ValueError('resources required')
        g=tuple((r,p) for r,p,_,_ in s)
        if ref is not None and g!=ref:raise ValueError('resource graph mismatch')
        ref=g
        if not isinstance(z['obstacles'],list):raise ValueError('explicit obstacle roster')
        for ob in z['obstacles']:validate_actor_motion(ob,H)
    return H


class _SlabMemo:
    """Per-search bounded memo of exact world-independent computations.
    Keys include full certificate digest, absolute clock, control, geometry
    and road. No certificate validity or world-dependent decision is cached.
    Final replay never uses this memo.
    """
    def __init__(self, max_segments=32000):
        self.limit=max_segments; self.data={}; self.segments=0; self.hits=0; self.misses=0
    def get(self,c,t,u,geom,road):
        key=(digest(c),t,tuple(u),geom,tuple(tuple(r) for r in road))
        if key in self.data:
            self.hits+=1;return self.data[key]
        self.misses+=1
        result=tuple(_ego_slab(seg,t,u,geom,road) for seg in c['segments'])
        if self.segments+len(result)<=self.limit:
            self.data[key]=result;self.segments+=len(result)
        return result


def _ego_slab(seg,t,u,geom,road):
    a,b=(Q(t)+Q(*map(int,seg[k])) for k in ('start_time_exact','end_time_exact'))
    s=box(seg['tube']);f=SweptFootprint(s,geom,a,b).aabb;xy=((f.x.lo,f.x.hi),(f.y.lo,f.y.hi))
    road_m=min(min((Interval.point(x[0])-Interval.point(r[0])).lo,(Interval.point(r[1])-Interval.point(x[1])).lo) for x,r in zip(xy,road))
    fr=friction_value_enclosure(s,PARAMS).hi
    limits=s.v.lo>=0 and s.v.hi<=4 and s.a.lo>=-2 and s.a.hi<=2 and max(abs(s.delta.lo),abs(s.delta.hi))<=.2 and abs(u[0])<=1 and abs(u[1])<=.1
    return a,b,xy,road_m,fr,limits


def verify_candidate(task,initial,path,certs,w,offset=0,*,terminal=True,replay=None,_slab_memo=None):
    H=validate_task(task);z=task['worlds'][w];road=task['road'];spec=resource_specs(z,road);geom=geometry_for(task)
    if task.get('center_reference_straight_only'):
        # The declared straight center-reference plant has exact zero yaw and
        # steer; outward integrator padding can enlarge both intervals. Keep
        # the full outer tube, not a narrowed replacement. Root requires exact
        # zero; continuation is valid only with a linked execution history.
        state=box(initial)
        if any(u[1]!=0 for u in path) or (offset==0 and any(z.lo!=0 or z.hi!=0 for z in (state.psi,state.delta))) or (offset>0 and any(not z.contains(0.) for z in (state.psi,state.delta))):raise ValueError('straight center reference only')
    if type(offset)!=int or offset<0 or not path or len(path)!=len(certs) or offset+len(path)>H or (terminal and offset+len(path)!=H):raise ValueError('absolute path clock')
    prev=initial;rows=[];bad=0;minmargin=math.inf
    blockers=dict(road=0,collision_separation=0,friction=0,state_control_limits=0,resource_window=0,resource_capacity=0)
    resource_evidence={key:dict(possible_occupied_slabs=0,window_unproven_slabs=0,capacity_unproven_slabs=0,window_slack_lower_s=None) for key,_,_,_ in spec}
    for i,(u,c) in enumerate(zip(path,certs)):
        if (c['initial']!=prev or c['control']!=[[v,v] for v in u] or c['params']!=PARAMS.__dict__ or c['derivative_disturbance']!=DIST or Q(float.fromhex(c['horizon_hex']))!=1 or not (replay(c) if replay else replay_certificate(c).ok)):raise ValueError('native witness linkage')
        slabs=(_ego_slab(seg,offset+i,u,geom,road) for seg in c['segments']) if _slab_memo is None else _slab_memo.get(c,offset+i,u,geom,road)
        for a,b,xy,road_m,fr,limits in slabs:
            obs=[actor_outer(ob,a,b) for ob in z['obstacles']]
            sep=min((max(gap(x,y) for x,y in zip(xy,ob)) for ob in obs),default=100.)
            rr=[]
            for key,r,opening,closing in spec:
                touch=max(gap(x,y) for x,y in zip(xy,r))<=0
                other=any(max(gap(x,y) for x,y in zip(ob,r))<=0 for ob in obs)
                win=not touch or opening<=a<=b<=closing;cap=not touch or not other
                rr.append(dict(id=key,possible_occupied=touch,window_ok=win,capacity_ok=cap))
                re=resource_evidence[key]
                if touch:
                    re['possible_occupied_slabs']+=1;slack=min(a-opening,closing-b)
                    old=re['window_slack_lower_s'];re['window_slack_lower_s']=slack if old is None else min(old,slack)
                re['window_unproven_slabs']+=int(not win);re['capacity_unproven_slabs']+=int(not cap)
            ok=road_m>=0 and sep>0 and fr<=1 and limits and all(r['window_ok'] and r['capacity_ok'] for r in rr)
            for name,unproven in (('road',road_m<0),('collision_separation',sep<=0),('friction',fr>1),('state_control_limits',not limits),('resource_window',any(not r['window_ok'] for r in rr)),('resource_capacity',any(not r['capacity_ok'] for r in rr))):blockers[name]+=int(unproven)
            bad+=not ok;minmargin=min(minmargin,road_m,sep,1-fr)
            rows.append(dict(start=str(a),end=str(b),road_lower=road_m,collision_lower=sep,friction_upper=fr,limits=limits,resources=rr,safe=ok))
        prev=c['endpoint']
    end=box(prev);tt=Q(offset+len(path));foot=SweptFootprint(end,geom,tt,tt).aabb
    axes=[{'contained':g.contains(x),'disjoint':x.hi<g.lo or x.lo>g.hi} for g,x in zip(box(task['goal']).as_tuple(),end.as_tuple())]
    accepted=all(x['contained'] for x in axes) and foot.x.lo>spec[-1][1][0][1]
    # Disjoint terminal coordinate is an actual task failure witness only with
    # valid dynamics; unproven physical slab never becomes collision FAIL.
    status='PASS' if not bad and (accepted or not terminal) else 'FAIL' if terminal and not bad and any(x['disjoint'] for x in axes) else 'UNKNOWN'
    # Counts of unproven outer slabs, NOT actual collision or capacity witnesses.
    for re in resource_evidence.values():
        if re['window_slack_lower_s'] is not None:re['window_slack_lower_s']=str(re['window_slack_lower_s'])
    constraint_evidence=dict(unproven_slabs=blockers,terminal_axes_uncontained=[i for i,v in enumerate(axes) if not v['contained']],terminal_axes_disjoint=[i for i,v in enumerate(axes) if v['disjoint']],terminal_resource_clear=foot.x.lo>spec[-1][1][0][1],resources=resource_evidence,scope='DECLARED_OUTER_SLAB_DIAGNOSTICS_NOT_PHYSICAL_FAIL')
    return dict(status=status,constraint_evidence=constraint_evidence,physical_prefix_certified=not bad,terminal_accepted=accepted,terminal_axes=axes,endpoint=prev,failed_slabs=bad,margin=minmargin,margin_scope='LEGACY_MIXED_UNIT_HEURISTIC_NOT_METRES',margin_components=dict(road_lower_m=min(r['road_lower'] for r in rows),collision_axis_lower_m=min(r['collision_lower'] for r in rows) if z['obstacles'] else None,friction_slack_lower=min(1-r['friction_upper'] for r in rows)),possible_resource_intervals=possible_intervals(rows,expected_start=offset,expected_end=offset+len(path),expected_resources=[r[0] for r in spec]),rows=rows,scope='DECLARED_RECTANGULAR_RESOURCE_TUBE_NOT_GENERAL_SC')


def synthesize(task,support,paths,offset=0,epsilon=.01):
    """Exact DP on certified paths, arbitrary finite deterministic public traces.
    paths: [(world, controls, margin, cost)]. No hidden-world-specific action
    until public histories differ. First maximize bottleneck, then minimize
    worst cost at GLOBAL margin threshold. No continuous optimality claim.
    """
    H=validate_task(task)
    if not support or len(set(support))!=len(support) or not set(support)<=set(task['worlds']) or not math.isfinite(epsilon) or epsilon<0:raise ValueError('support/epsilon')
    table=defaultdict(dict)
    for w,p,m,c in paths:
        p=tuple(tuple(u) for u in p)
        if w not in support or len(p)!=H-offset or not math.isfinite(m) or not math.isfinite(c) or c<0:raise ValueError('path table')
        if p in table[w]:raise ValueError('duplicate certified path')
        table[w][p]=(m,c)
    def solve(threshold=None):
        index=defaultdict(set)
        for w,entries in table.items():
            for p,(m,c) in entries.items():
                if threshold is None or m>=threshold:
                    for j,u in enumerate(p):index[w,p[:j]].add(u)
        @lru_cache(None)
        def rec(group,prefix):
            k=len(prefix)
            if k==H-offset:
                if any(prefix not in table[w] or (threshold is not None and table[w][prefix][0]<threshold) for w in group):return None
                v=min(table[w][prefix][0] for w in group) if threshold is None else max(table[w][prefix][1] for w in group)
                return v,{w:prefix for w in group}
            actions=None
            for w in group:
                a=index[w,prefix]
                actions=a if actions is None else actions&a
            candidates=[]
            for u in sorted(actions):
                branches=defaultdict(list)
                for w in group:branches[task['worlds'][w]['observations'][offset+k]].append(w)
                child=[rec(tuple(ws),prefix+(u,)) for ws in branches.values()]
                if any(v is None for v in child):continue
                value=(min if threshold is None else max)(v[0] for v in child);pol={w:p for v in child for w,p in v[1].items()}
                candidates.append((value,pol))
            if not candidates:return None
            return (max if threshold is None else min)(candidates,key=lambda z:z[0])
        r=rec(tuple(support),());return r,rec.cache_info().currsize
    a,n=solve()
    if a is None:return None
    b,k=solve(a[0]-epsilon)
    return dict(paths=b[1],best_margin=a[0],margin=min(table[w][p][0] for w,p in b[1].items()),cost=b[0],dp_nodes=n+k)


def check_public(task,support,policy,offset):
    if set(policy)!=set(support):raise ValueError('missing policy world')
    H=task['horizon']
    if any(len(p)!=H-offset or any(len(u)!=2 or not all(math.isfinite(x) for x in u) for u in p) for p in policy.values()):raise ValueError('policy shape')
    for i in range(H-offset):
        cells={}
        for w,p in policy.items():
            key=tuple(task['worlds'][w]['observations'][offset:offset+i]);u=tuple(p[i]);old=cells.setdefault(key,u)
            if old!=u:raise ValueError('nonpublic control')


def search(task,initial,support,offset,paths,*,max_checks=None,max_integrations=None,first=True,soft_seconds=None,selector=None,allow_safety_only=False,max_step_s=.03125,cache_aware_selector=None,exact_quality=False,stop_when_no_bundle=False,expand_bank=None,expand_after_seconds=None,expanded_selector=None,memoize_slabs=False):
    start=time.perf_counter();H=validate_task(task);support=tuple(support)
    if max_step_s not in (.03125,.015625,.0078125):raise ValueError("supported integration resolution")
    if selector is not None and cache_aware_selector is not None:raise ValueError("choose one selector")
    if expand_bank is not None and (not first or allow_safety_only or soft_seconds is None):raise ValueError('expansion requires finite first-completion budget')
    if expanded_selector is not None and (expand_bank is None or not callable(expanded_selector)):raise ValueError('expanded selector requires expansion')
    if expand_after_seconds is not None and (expand_bank is None or not math.isfinite(expand_after_seconds) or expand_after_seconds<0):raise ValueError('expansion time')
    if type(stop_when_no_bundle) is not bool or stop_when_no_bundle and (not first or allow_safety_only):raise ValueError('finite stop only for first completion search')
    if type(offset)!=int or not 0<=offset<H or not support or len(set(support))!=len(support) or not set(support)<=set(task['worlds']):raise ValueError('current support')
    # A root call cannot omit worlds. A later call must be issued from the
    # bound execution manager, which verifies history (see run_episode).
    if offset==0 and set(support)!=set(task['worlds']):raise ValueError('root support incomplete')
    if any(v is not None and (type(v)!=int or v<0) for v in (max_checks,max_integrations)):raise ValueError('work budget')
    if soft_seconds is not None and (not math.isfinite(soft_seconds) or soft_seconds<0):raise ValueError('time budget')
    if offset==0:
        f=SweptFootprint(box(initial),geometry_for(task),Q(0),Q(0)).aabb
        if f.x.hi>=resource_specs(task['worlds'][support[0]],task['road'])[0][1][0][0]:raise ValueError('mission initial position already in resource')
    paths=list(dict.fromkeys(tuple(tuple(float(v) for v in u) for u in p) for p in paths))
    if any(len(p)!=H-offset or any(len(u)!=2 or not all(math.isfinite(v) for v in u) for u in p) for p in paths):raise ValueError('candidate shape')
    checks=0;integrations=0;hits=0;records=[];passing=[];cache={():[]};replayed={};chosen=None;remaining=[(w,p) for p in paths for w in support]
    slab_memo=_SlabMemo() if memoize_slabs else None
    timing=dict(preparation_s=time.perf_counter()-start,integration_s=0.,candidate_verify_s=0.,selector_s=0.,synthesis_s=0.,final_verify_s=0.,safety_verify_s=0.)
    def expired():return soft_seconds is not None and time.perf_counter()-start>=soft_seconds
    def room(n):return not expired() and (max_checks is None or checks+n<=max_checks)
    def get(p):
        nonlocal integrations
        for j in range(1,len(p)+1):
            key=p[:j]
            if key in cache:continue
            if expired() or (max_integrations is not None and integrations>=max_integrations):return None
            prior=cache[key[:-1]]
            if prior is None:cache[key]=None;continue
            integrations+=1
            t0=time.perf_counter()
            try:cache[key]=prior+generate(prior[-1]['endpoint'] if prior else initial,[key[-1]],max_step_s=max_step_s)
            except ValueError:cache[key]=None
            finally:timing['integration_s']+=time.perf_counter()-t0
        return cache[p]
    def replay(c):
        nonlocal hits
        key=digest(c)
        if key in replayed:hits+=1
        else:replayed[key]=replay_certificate(c).ok
        return replayed[key]
    stop_reason=None; expansion=None
    def extend_bank(reason):
        nonlocal checks,integrations,expansion,stop_reason
        if expand_bank is None or expansion is not None or not room(1+len(support)):return False
        t0=time.perf_counter();deadline=start+soft_seconds
        proposal=expand_bank(deadline,None if max_checks is None else max_checks-checks,None if max_integrations is None else max_integrations-integrations)
        pc,pi=proposal['checks'],proposal['integrations']
        if any(type(v) is not int or v<0 for v in (pc,pi)) or (max_checks is not None and checks+pc>max_checks) or (max_integrations is not None and integrations+pi>max_integrations):raise ValueError('proposal work budget')
        checks+=pc;integrations+=pi
        new=list(dict.fromkeys(tuple(tuple(float(v) for v in u) for u in p) for p in proposal['paths']))
        if any(len(p)!=H-offset or any(len(u)!=2 or not all(math.isfinite(v) for v in u) for u in p) for p in new):raise ValueError('expanded candidate shape')
        new=[p for p in new if p not in paths]
        expansion=dict(trigger=reason,checks=pc,integrations=pi,seconds=time.perf_counter()-t0,new_paths=len(new),prior_pass_cells=len(passing),prior_candidate_checks=sum('reason' not in r for r in records),status=proposal.get('status','PROPOSAL_ONLY'))
        timing['proposal_s']=expansion['seconds']
        if expired() or not new:return False
        paths.extend(new);remaining.extend((w,p) for p in new for w in support);stop_reason=None
        return True
    while room(1+len(support)):
        if not remaining:
            if extend_bank('BANK_EXHAUSTED'):continue
            break
        if expand_after_seconds is not None and expansion is None and time.perf_counter()-start>=expand_after_seconds:
            extend_bank('FINE_TIME_SLICE')
            if not room(1+len(support)):break
        if stop_when_no_bundle:
            # Optimistically treat every untested cell as PASS; checked non-PASS
            # is unavailable only for this bank and this verifier resolution.
            # No support shrinkage or general physical infeasibility conclusion.
            from .learning.multistage_search_value import minimum_bundle
            t0=time.perf_counter()
            optimistic={(w,p):0. for w,p,_,_ in passing};optimistic.update({c:1. for c in remaining})
            bound=minimum_bundle(task,support,optimistic,offset)
            timing['selector_s']+=time.perf_counter()-t0
            if bound is None:
                stop_reason='NO_OPTIMISTIC_BUNDLE_FIXED_BANK_RESOLUTION'
                if extend_bank(stop_reason):continue
                break
            if max_checks is not None and checks+bound[0]+len(support)>max_checks:
                stop_reason='MINIMUM_MISSING_CHECKS_EXCEED_BUDGET'
                if extend_bank(stop_reason):continue
                break
        if max_integrations is not None and integrations>=max_integrations:
            # Cached full paths may still be independently verified. Do not
            # dispatch every unintegrated path just to manufacture UNKNOWN rows.
            if not any(p in cache and cache[p] is not None for _,p in remaining):break
        observed=tuple((r['world'],r['path'],r['status']) for r in records)
        t0=time.perf_counter()
        if expansion is not None and expansion['new_paths'] and expanded_selector is not None:
            # Explicitly declared selector for the enlarged roster; the old
            # selector may not know the new paths. Only ordering is changed.
            cell=expanded_selector(tuple(remaining),observed)
        elif expansion is not None and expansion['new_paths']:
            # An old selector may only know scores for the original bank.
            # After expansion use observed PASS and a deterministic optimistic
            # bundle order; no score extrapolation to unscored new candidates.
            from .learning.multistage_search_value import minimum_bundle
            costs={(w,p):0. for w,p,_,_ in passing};costs.update({c:1. for c in remaining})
            b=minimum_bundle(task,support,costs,offset)
            choices=[] if b is None else [(w,p) for w,p in b[1].items() if (w,p) in remaining]
            cell=choices[0] if choices else remaining[0]
        elif cache_aware_selector is not None:
            # Only exact generated prefixes, no verification labels or hidden state.
            costs={p:sum(p[:j] not in cache for j in range(1,len(p)+1)) for _,p in remaining}
            cell=cache_aware_selector(tuple(remaining),observed,costs)
        else:cell=remaining[0] if selector is None else selector(tuple(remaining),observed)
        timing['selector_s']+=time.perf_counter()-t0
        if cell not in remaining:raise ValueError('selector must return remaining cell')
        if expired():break
        if max_integrations is not None and integrations>=max_integrations and (cell[1] not in cache or cache[cell[1]] is None):
            cell=next((c for c in remaining if c[1] in cache and cache[c[1]] is not None),None)
            if cell is None:break
        remaining.remove(cell);w,p=cell;work_start=time.perf_counter();prior_integrations=integrations;cached_prefix=sum(p[:j] in cache and cache[p[:j]] is not None for j in range(1,len(p)+1));cert=get(p)
        if cert is None:
            records.append(dict(world=w,path=p,status='UNKNOWN',reason='INTEGRATION_OR_BUDGET',cached_prefix=cached_prefix,new_integrations=integrations-prior_integrations,cell_seconds=time.perf_counter()-work_start));continue
        if not room(1+len(support)):
            remaining.insert(0,cell);break
        t0=time.perf_counter();r=verify_candidate(task,initial,p,cert,w,offset,replay=replay,_slab_memo=slab_memo);checks+=1;timing['candidate_verify_s']+=time.perf_counter()-t0
        records.append(dict(world=w,path=p,status=r['status'],physical_prefix_certified=r['physical_prefix_certified'],terminal_accepted=r['terminal_accepted'],terminal_axes=r['terminal_axes'],margin=r['margin'],margin_scope=r['margin_scope'],margin_components=r['margin_components'],constraint_evidence=r['constraint_evidence'],possible_resource_intervals=r['possible_resource_intervals'],cached_prefix=cached_prefix,new_integrations=integrations-prior_integrations,cell_seconds=time.perf_counter()-work_start))
        if r['status']=='PASS':
            passing.append((w,p,r['margin'],float(suffix_effort({w:{'path':p}})) if exact_quality else sum(u[0]**2+u[1]**2 for u in p)))
            if first and set(w for w,_,_,_ in passing)==set(support):
                t0=time.perf_counter();chosen=synthesize(task,support,passing,offset,epsilon=0. if exact_quality else .01);timing['synthesis_s']+=time.perf_counter()-t0
                if chosen:break
    if not first:
        t0=time.perf_counter();chosen=synthesize(task,support,passing,offset,epsilon=0. if exact_quality else .01) if passing else None;timing['synthesis_s']+=time.perf_counter()-t0
    result=dict(status='UNKNOWN',policy=None,records=records,checks=checks,integrations=integrations,cache_hits=hits,unchecked=len(remaining),completion_certified=False,formal_sc=False,online_allowed=False,finite_stop_reason=stop_reason,expansion=expansion)
    if chosen and room(len(support)):
        check_public(task,support,chosen['paths'],offset);policy={};quality={}
        for w,p in chosen['paths'].items():
            if not room(1):break
            t0=time.perf_counter();cert=cache[p];r=verify_candidate(task,initial,p,cert,w,offset);checks+=1;timing['final_verify_s']+=time.perf_counter()-t0
            if r['status']!='PASS':raise ValueError('fresh replay mismatch')
            policy[w]=dict(path=p,certificates=cert)
            quality[w]=step_margin_evidence(r,z_has_obstacles=bool(task['worlds'][w]['obstacles']),offset=offset,length=len(p))
        if len(policy)==len(support) and not expired():
            result.update(status='CERTIFIED_DECLARED_TASK_SUFFIX',policy=policy,completion_certified=True,selection=chosen,quality_by_world=quality)
    elif allow_safety_only:
        # Only a freshly checked common finite prefix; no implicit relaxation of
        # terminal task, no claim of a recoverable state after this segment.
        for u in dict.fromkeys(p[0] for p in paths):
            if not room(len(support)):break
            cert=get((u,))
            if cert is None or not room(len(support)):continue
            ok=True
            for w in support:
                if not room(1):ok=False;break
                t0=time.perf_counter();r=verify_candidate(task,initial,(u,),cert,w,offset,terminal=False);checks+=1;ok=ok and r['physical_prefix_certified'];timing['safety_verify_s']+=time.perf_counter()-t0
            if ok:
                result.update(status='CERTIFIED_SAFETY_ONLY_1S',safety_control=u,safety_certificate=cert[0],safety_horizon_s=1,completion_certified=False);break
    overrun=soft_seconds is not None and time.perf_counter()-start>soft_seconds
    if overrun and result['status']!='UNKNOWN':
        for key in ('selection','quality_by_world','safety_control','safety_certificate','safety_horizon_s'):result.pop(key,None)
        result.update(status='UNKNOWN',policy=None,completion_certified=False,late_certificate_discarded=True)
    # A certified policy is not a global optimum, even after exhausting the bank:
    # UNKNOWN cells can hide better policies. Report the evaluated domain.
    result.update(bank_exhausted=not remaining,all_cells_verified=not remaining and len(records)==len(paths)*len(support) and all('reason' not in r for r in records),unknown_cells=sum(r['status']=='UNKNOWN' for r in records),checks=checks,integrations=integrations,cache_hits=hits,elapsed_s=time.perf_counter()-start,soft_budget_overrun=overrun,task_digest=digest(task))
    result['slab_memo']=None if slab_memo is None else dict(hits=slab_memo.hits,misses=slab_memo.misses,stored_segments=slab_memo.segments)
    timing['unattributed_s']=max(0.,result['elapsed_s']-sum(timing.values()));result['timing_breakdown']=timing
    return result


def step_margin_evidence(result,*,z_has_obstacles,offset,length):
    """Per-step normalized margin from the already independently replayed rows.
    Scale = 1 m for distances and 1 for friction slack; exclude N/A collision.
    No extra dynamics replay, and no physical interpretation of the aggregate.
    """
    values=[[] for _ in range(length)]
    for r in result['rows']:
        i=int(Q(r['start']))-offset
        if not 0<=i<length or Q(r['end'])>offset+i+1:raise ValueError('margin step clock')
        values[i].append(min(r['road_lower'],1-r['friction_upper'],r['collision_lower'] if z_has_obstacles else math.inf))
    if any(not v for v in values):raise ValueError('missing step margin evidence')
    return [min(v) for v in values]


def suffix_quality(policy,quality):
    if set(policy)!=set(quality) or any(len(quality[w])!=len(x['path']) or not all(math.isfinite(v) for v in quality[w]) for w,x in policy.items()):raise ValueError('quality scope')
    return min(v for q in quality.values() for v in q),-suffix_effort(policy)


def policy_resolution(policy):
    """Compare certificate quality only at one declared integration resolution.
    A tighter enclosure is not evidence of a physically better control.
    """
    steps={c['options']['max_step_s'] for w in policy.values() for c in w['certificates']}
    if len(steps)!=1:raise ValueError('mixed policy integration resolution')
    return next(iter(steps))


def suffix_effort(policy):
    """Exact worst-world normalized control effort, fixed horizon; ranking only.

    No physical-margin or optimality claim. Compare only fully certified policies
    of the same context, initial interval, support and offset.
    """
    if not policy:raise ValueError('empty policy')
    return max(sum((Q(float(u[0]))**2+(Q(float(u[1]))/Q(1,10))**2 for u in x['path']),Q(0)) for x in policy.values())


class ResourceExecution:
    """One finite declared mission, with exact suffix inheritance."""
    def __init__(self,task,initial,point,*,require_commit=False):
        validate_task(task)
        if not box(initial).contains(point):raise ValueError('initial state outside support')
        if task.get('center_reference_straight_only') and (point[2]!=0 or point[5]!=0):raise ValueError('declared straight point invariant')
        self.task=deepcopy(task);self.identity=digest(task);self.initial=deepcopy(initial);self.point=tuple(point);self.support=tuple(task['worlds']);self.offset=0;self.history=[];self._prior=None;self._pending=None;self.failed=False;self.task_preserved=True;self.require_commit=bool(require_commit);self._commit=None;self.revocation=None
    @property
    def pending(self):return deepcopy(self._pending)
    @property
    def prior(self):return deepcopy(self._prior)
    @property
    def has_inherited(self):
        """Presence only, NOT validity; plan() still checks the entire binding."""
        return self._prior is not None
    def inherited_paths(self):
        return tuple(tuple(tuple(u) for u in x['path']) for x in self._prior['policy'].values()) if self._prior else ()
    def _check(self):
        if self.failed or digest(self.task)!=self.identity or not box(self.initial).contains(self.point):raise ValueError('execution context/state invalid')
        expected=tuple(w for w,z in self.task['worlds'].items() if z['observations'][:self.offset]==self.history)
        if expected!=self.support:raise ValueError('public support/history mismatch')
    def revoke_context(self,reason):
        """Fail closed on an unmodelled context change; no implied safe fallback.
        A separately constructed complete new task is required before execution.
        """
        if not isinstance(reason,str) or not reason:raise ValueError('revocation reason')
        self.revocation=reason;self.failed=True;self._prior=None;self._pending=None;self._commit=None;self.task_preserved=False
        return dict(status='UNKNOWN_CONTEXT_REVOKED',reason=reason,control=None,completion_certified=False)
    def commit_pending(self,*,expected_context,expected_offset,deadline=None):
        self._check()
        if self._pending is None or self._commit is not None or expected_context!=self.identity or expected_offset!=self.offset:raise ValueError('commit context/phase')
        prepared=dict(context=self.identity,offset=self.offset,control=list(self._pending['control']),certificate_digest=digest(self._pending['certificate']))
        result=deepcopy(prepared)
        if deadline is not None and (not math.isfinite(deadline) or time.perf_counter()>=deadline):raise ValueError('commit deadline missed')
        self._commit=prepared
        return result
    def plan(self,paths,**kwargs):
        plan_start=time.perf_counter();self._check()
        if self._pending is not None or self.offset>=self.task['horizon']:raise ValueError('execution not ready')
        allow=kwargs.pop('allow_safety_only',False);prefer=kwargs.pop('prefer_inherited',False);old=self._prior;refine=kwargs.pop('refine_inherited',False)
        if type(prefer) is not bool or type(refine) is not bool or (prefer and refine):raise ValueError('inheritance preference')
        if refine and old is not None and (kwargs.get('soft_seconds') is None or not math.isfinite(kwargs['soft_seconds']) or kwargs['soft_seconds']<0):raise ValueError('refinement requires explicit finite soft budget')
        if old is not None:
            if old['offset']!=self.offset or old['context']!=self.identity or old['initial']!=self.initial or old['digest']!=digest(old['policy']) or set(old['policy'])!=set(self.support) or old.get('quality_digest')!=digest(old.get('quality')):raise ValueError('invalid inherited suffix')
            if not prefer: paths=list(paths)+[p['path'] for p in old['policy'].values()]
        if prefer and old is not None:
            r=dict(status='INHERITED_DECLARED_TASK_SUFFIX',policy=deepcopy(old['policy']),completion_certified=True,checks=0,integrations=0,records=[],elapsed_s=0.,formal_sc=False,online_allowed=False,soft_budget_overrun=False,new_certificate=False,inheritance_only=True,quality_by_world=deepcopy(old['quality']))
        else:
            search_kwargs=dict(kwargs)
            if refine and old is not None:
                search_kwargs['soft_seconds']=max(0.,kwargs['soft_seconds']-(time.perf_counter()-plan_start));search_kwargs.setdefault('first',False);search_kwargs['exact_quality']=True
                step=policy_resolution(old['policy'])
                if search_kwargs.get('max_step_s',step)!=step:raise ValueError('refinement quality resolution mismatch')
                search_kwargs['max_step_s']=step
            staged=search_kwargs.pop('staged_refinement',None)
            if staged is not None:
                if allow or refine or not search_kwargs.pop('first',True):raise ValueError('staged first completion only')
                from .budgeted_refinement import refine_under_budget
                seconds=search_kwargs.pop('soft_seconds',None)
                if seconds is None:raise ValueError('staged finite budget required')
                staged_result=refine_under_budget(self.task,self.initial,self.support,self.offset,paths,seconds=max(0.,seconds-(time.perf_counter()-plan_start)),**search_kwargs,**staged)
                r=staged_result['result'] or dict(status='UNKNOWN',policy=None,completion_certified=False,records=[],soft_budget_overrun=staged_result['soft_budget_overrun'])
                r.update(checks=staged_result['checks'],integrations=staged_result['integrations'],elapsed_s=staged_result['elapsed_s'],stages=staged_result['stages'])
            else:r=search(self.task,self.initial,self.support,self.offset,paths,allow_safety_only=allow and old is None,**search_kwargs)
            r['new_certificate']=r['completion_certified']
        if refine and old is not None:
            incumbent=suffix_quality(old['policy'],old['quality']);proposal=r['policy']
            candidate=suffix_quality(proposal,r['quality_by_world']) if proposal is not None else None
            # Search retains full-support authorization. A late, missing or
            # non-improving proposal can never evict the bound incumbent.
            accepted=(proposal is not None and r['completion_certified'] and not r['soft_budget_overrun'] and candidate>incumbent and time.perf_counter()-plan_start<kwargs['soft_seconds'])
            r['refinement']=dict(objective='LEX_MIN_NORMALIZED_MARGIN_THEN_NEG_WORST_NORMALIZED_EFFORT_FIXED_SUFFIX',incumbent=[incumbent[0],str(-incumbent[1])],proposal=None if candidate is None else [candidate[0],str(-candidate[1])],accepted=accepted)
            if not accepted:
                r.update(policy=None,completion_certified=False,new_certificate=False)
                r.pop('selection',None);r.pop('quality_by_world',None)
        if r['policy'] is None and old is not None:
            r.update(status='INHERITED_DECLARED_TASK_SUFFIX',policy=deepcopy(old['policy']),completion_certified=True,new_certificate=False,quality_by_world=deepcopy(old['quality']))
        if r['policy'] is not None:
            p=r['policy'];check_public(self.task,self.support,{w:x['path'] for w,x in p.items()},self.offset)
            first=next(iter(p.values()));c=first['certificates'][0];u=first['path'][0]
            if c['initial']!=self.initial or any(x['certificates'][0]!=c for x in p.values()):raise ValueError('inconsistent shared prefix')
            prepared=dict(policy=deepcopy(p),certificate=deepcopy(c),control=tuple(u),completion=True,quality=deepcopy(r['quality_by_world']))
            if refine and old is not None and r.get('refinement',{}).get('accepted') and time.perf_counter()-plan_start>=kwargs['soft_seconds']:
                r['refinement']['accepted']=False;r['refinement']['late_preparation']=True;r.update(status='INHERITED_DECLARED_TASK_SUFFIX',policy=deepcopy(old['policy']),completion_certified=True,new_certificate=False,quality_by_world=deepcopy(old['quality']));r.pop('selection',None)
                p=r['policy'];first=next(iter(p.values()));prepared=dict(policy=deepcopy(p),certificate=deepcopy(first['certificates'][0]),control=tuple(first['path'][0]),completion=True,quality=deepcopy(old['quality']))
            self._pending=prepared
        elif r['status']=='CERTIFIED_SAFETY_ONLY_1S':
            self._pending=dict(policy=None,certificate=deepcopy(r['safety_certificate']),control=tuple(r['safety_control']),completion=False)
        if self._pending:r.update(control=self._pending['control'],certificate=deepcopy(self._pending['certificate']))
        r['execution_manager_elapsed_s']=time.perf_counter()-plan_start
        return r
    def refine_pending(self,paths,*,soft_seconds,max_checks=None,max_integrations=None):
        """Optional anytime iteration BEFORE committing the common first control.
        Caller must reserve execution time; this is not a hard real-time scheduler.
        The already selected completion policy is never cleared on failed search.
        """
        start=time.perf_counter();self._check();old=self._pending
        if self._commit is not None or old is None or not old['completion'] or not math.isfinite(soft_seconds) or soft_seconds<0:raise ValueError('certified pending policy and finite budget required')
        incumbent=suffix_quality(old['policy'],old['quality'])
        result=search(self.task,self.initial,self.support,self.offset,paths,first=False,exact_quality=True,max_step_s=policy_resolution(old['policy']),soft_seconds=max(0.,soft_seconds-(time.perf_counter()-start)),max_checks=max_checks,max_integrations=max_integrations)
        candidate=suffix_quality(result['policy'],result['quality_by_world']) if result['completion_certified'] else None
        accepted=False
        if candidate is not None and candidate>incumbent and not result['soft_budget_overrun']:
            p=result['policy'];check_public(self.task,self.support,{w:x['path'] for w,x in p.items()},self.offset)
            first=next(iter(p.values()));c=first['certificates'][0]
            if c['initial']!=self.initial or any(x['certificates'][0]!=c for x in p.values()):raise ValueError('inconsistent refinement prefix')
            prepared=dict(policy=deepcopy(p),certificate=deepcopy(c),control=tuple(first['path'][0]),completion=True,quality=deepcopy(result['quality_by_world']))
            if time.perf_counter()-start<soft_seconds:self._pending=prepared;accepted=True
        return dict(accepted=accepted,incumbent=[incumbent[0],str(-incumbent[1])],proposal=None if candidate is None else [candidate[0],str(-candidate[1])],checks=result['checks'],integrations=result['integrations'],elapsed_s=time.perf_counter()-start,scope='DECLARED_FIXED_CONTEXT_LEX_REFINEMENT_NOT_HARD_REALTIME',control=self._pending['control'],certificate=deepcopy(self._pending['certificate']),completion_certified=True)
    def managed_cycle(self,paths,*,soft_seconds,refinement_seconds=0.,execution_reserve_seconds=.01,max_checks=None,max_integrations=None,staged_refinement=None):
        """Synchronous diagnostic scheduler: discover/retain, refine, commit.
        A result without a commit has NO executable control. Reserve is a
        configured admission heuristic, not a worst-case timing guarantee.
        No fallback safety claim on missed deadline. The caller must use the
        accepted token and check the actual post state before the next cycle.
        """
        if any(not math.isfinite(v) or v<0 for v in (soft_seconds,refinement_seconds,execution_reserve_seconds)):raise ValueError('managed budget')
        start=time.perf_counter();deadline=start+soft_seconds;cutoff=deadline-execution_reserve_seconds
        paths=tuple(tuple(tuple(u) for u in p) for p in paths)
        initial=self.plan(paths,prefer_inherited=True,first=True,soft_seconds=max(0.,cutoff-time.perf_counter()),max_checks=max_checks,max_integrations=max_integrations,staged_refinement=staged_refinement)
        counts=dict(checks=initial['checks'],integrations=initial['integrations']);refinement=None
        if not initial['completion_certified']:
            return dict(status='UNKNOWN_NO_COMPLETION_POLICY',control=None,commit=None,completion_certified=False,stages=initial.get('stages',[]),**counts)
        remaining=min(refinement_seconds,max(0.,cutoff-time.perf_counter()))
        # Account for shared work cap, including initial verification/replay.
        if remaining>0 and (max_checks is None or counts['checks']<max_checks) and (max_integrations is None or counts['integrations']<max_integrations):
            refinement=self.refine_pending(paths,soft_seconds=remaining,max_checks=None if max_checks is None else max_checks-counts['checks'],max_integrations=None if max_integrations is None else max_integrations-counts['integrations'])
            counts['checks']+=refinement['checks'];counts['integrations']+=refinement['integrations']
        try:
            token=self.commit_pending(expected_context=self.identity,expected_offset=self.offset,deadline=cutoff)
        except ValueError as exc:
            # A missed deadline alone is not evidence that the fixed-context
            # incumbent became invalid. Keep it for audit, but do not dispatch.
            # A caller advancing the actual context must revoke/revalidate it.
            return dict(status='UNKNOWN_COMMIT_REJECTED',reason=str(exc),control=None,commit=None,completion_certified=False,incumbent_retained=self._pending is not None,elapsed_s=time.perf_counter()-start,**counts)
        pending=self.pending
        # Copying the executable receipt is part of the soft budget too.
        if time.perf_counter()>=deadline:
            self._commit=None
            return dict(status='UNKNOWN_COMMIT_REJECTED',reason='managed result delivery missed deadline',control=None,commit=None,completion_certified=False,incumbent_retained=True,elapsed_s=time.perf_counter()-start,**counts)
        return dict(status='COMMITTED_DECLARED_POLICY',control=token['control'],commit=token,certificate=pending['certificate'],policy=pending['policy'],completion_certified=True,initial_status=initial['status'],stages=initial.get('stages',[]),refinement=None if refinement is None else {k:v for k,v in refinement.items() if k!='certificate'},elapsed_s=time.perf_counter()-start,**counts)
    def observe(self,offset,point,observation,*,commit=None):
        try:
            self._check()
            if self.require_commit or self._commit is not None:
                if self._commit is None or commit!=self._commit or self._pending is None or self._commit['certificate_digest']!=digest(self._pending['certificate']) or self._commit['control']!=list(self._pending['control']):raise ValueError('execution commitment mismatch')
            if self._pending is None or type(offset)!=int or offset!=self.offset+1 or not box(self._pending['certificate']['endpoint']).contains(point):raise ValueError('post state/clock')
            if self.task.get('center_reference_straight_only') and (point[2]!=0 or point[5]!=0):raise ValueError('declared straight point invariant')
            nextsupport=tuple(w for w in self.support if self.task['worlds'][w]['observations'][self.offset]==observation)
            if not nextsupport:raise ValueError('unexpected public observation')
            p=self._pending;self.offset=offset;self.history.append(observation);self.support=nextsupport;self.initial=deepcopy(p['certificate']['endpoint']);self.point=tuple(point);self._pending=None;self._prior=None;self._commit=None
            if not p['completion']:self.task_preserved=False
            elif offset<self.task['horizon']:
                tails={w:dict(path=p['policy'][w]['path'][1:],certificates=p['policy'][w]['certificates'][1:]) for w in nextsupport}
                quality={w:p['quality'][w][1:] for w in nextsupport}
                self._prior=dict(offset=offset,context=self.identity,initial=deepcopy(self.initial),policy=tails,digest=digest(tails),quality=quality,quality_digest=digest(quality))
            return dict(offset=offset,support=list(nextsupport),remaining_steps=self.task['horizon']-offset,completion_certificate_preserved=p['completion'],task_completed=offset==self.task['horizon'] and p['completion'],prior_completion_interrupted=not self.task_preserved)
        except Exception:
            self.failed=True;self._prior=None;self._pending=None;self._commit=None;self.task_preserved=False;raise
