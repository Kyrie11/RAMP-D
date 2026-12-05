"""Restricted continuous receding planner, NOT general SC or CARLA authorization.
The independent declared support and absolute clock are inputs, never inferred
from proposal probabilities. Every accepted path is independently replayed.
"""
from copy import deepcopy
from fractions import Fraction as Q
from .public_prefix_selection import select_prefix_policy
import math
from .curved_branch_reference import INITIAL, PREFIX, WORLDS, generate, verify_path, box, digest, ROAD, RESOURCE, GOAL, PARAMS, DIST, GEOM, CandidateReplayCache


def public_support(worlds, receipt, time, observation, previous):
    """Declared exact message relation. Silence after receipt is inconsistent."""
    if isinstance(previous,(str,bytes)) or not previous or len(set(previous))!=len(previous) or not set(previous)<=set(worlds):raise ValueError('support roster')
    if time<receipt:
        if observation!='SILENCE':raise ValueError('premature observation')
        return tuple(previous)
    if observation not in previous:raise ValueError('inconsistent observation')
    return (observation,)


def margins(report):
    rows=report['rows']
    # Explicit dimensionless proxy scales, not paper continuation value.
    return min(min(r['road_lower']/1.0,r['collision_lower']/1.0,1-r['friction_upper']) for r in rows)


def select_verified(initial,worlds,support,time,receipt,paths,*,priority=(),cell_order=None,cell_ranker=None,epsilon=.01,max_checks=None,max_integrations=None,stop_on_first=False,feedback_selector=None):
    """Enumerate declared suffix candidates, independent full support checks.
    Optimize certified component proxy then worst steering effort within tolerance.
    UNKNOWN cells are not negative labels. Unchecked candidates preclude a claim
    of optimality even in the finite family. No action from a partial policy.
    """
    if type(time)!=int or time not in range(4) or type(receipt)!=int or receipt not in (1,2) or isinstance(support,(str,bytes)) or not support or len(set(support))!=len(support) or not set(support)<=set(worlds) or epsilon<0 or not math.isfinite(epsilon):raise ValueError('planner contract')
    from .continuous_resource_contract import check_roster
    check_roster(worlds,ROAD)
    if type(stop_on_first)!=bool or (feedback_selector is not None and not stop_on_first):raise ValueError('feedback selector for first certificate mode only')
    if cell_order is not None and cell_ranker is not None:raise ValueError('one cell ordering source')
    if any(v is not None and (type(v)!=int or v<0) for v in (max_checks,max_integrations)):raise ValueError('budget')
    paths=tuple(dict.fromkeys(tuple(tuple(float(v) for v in u) for u in p) for p in paths))
    if set(worlds)!=set(WORLDS) or (time<receipt and set(support)!=set(worlds)) or (time>=receipt and len(support)!=1):raise ValueError('public observation must partition full declared support')
    if not paths:return dict(status='UNKNOWN',calls=0,integration_calls=0,records=[],exhausted=False,policy=None)
    if any(len(p)!=4-time or any(len(u)!=2 or not all(math.isfinite(v) for v in u) for u in p) for p in paths):raise ValueError('suffix family')
    if (max_checks is not None and max_checks<=len(support)) or max_integrations==0:return dict(status='UNKNOWN',calls=0,integration_calls=0,records=[],exhausted=True,policy=None)
    order=tuple(dict.fromkeys([w for w in priority if w in support]+list(support)))
    # A ranker may permute cells, never remove an allowed world or candidate.
    default=[(w,p) for p in paths for w in order]
    if cell_ranker is not None:cell_order=cell_ranker(deepcopy(default),deepcopy(worlds))
    cells=default if cell_order is None else [(w,tuple(tuple(u) for u in p)) for w,p in cell_order]
    if len(cells)!=len(default) or set(cells)!=set(default):raise ValueError('cell order must be a complete permutation')
    records=[];checked={};calls=0;generated={};exhausted=False;integration_calls=0
    common=max(0,receipt-time)
    prefix_cache={():[]};replay_cache=CandidateReplayCache()
    integration_exhausted=False
    def get_path(path):
        nonlocal integration_calls,integration_exhausted
        if path in generated:return generated[path]
        for j in range(1,len(path)+1):
            key=path[:j]
            if key in prefix_cache:continue
            prior=prefix_cache[key[:-1]]
            if prior is None:prefix_cache[key]=None;continue
            if max_integrations is not None and integration_calls>=max_integrations:
                integration_exhausted=True;return None
            integration_calls+=1
            try:prefix_cache[key]=prior+generate(prior[-1]['endpoint'] if prior else initial,[key[-1]])
            except ValueError:prefix_cache[key]=None
        generated[path]=prefix_cache[path]
        return generated[path]
    remaining=list(cells);stopped_on_certificate=False
    while remaining:
        if max_checks is not None and calls>=max_checks-len(support):exhausted=True;break
        if feedback_selector is None:c=remaining[0]
        else:
            c=feedback_selector(tuple(remaining),tuple(k for k,r in checked.items() if r['ok']))
            if c not in remaining:raise ValueError('feedback selector must choose remaining cell')
        remaining.remove(c);w,path=c
        certs=get_path(path)
        if integration_exhausted:exhausted=True;break
        if certs is None:continue
        r=replay_cache.verify(initial,certs,path,w,Q(time),True,world_override=worlds[w]);calls+=1
        checked[w,path]=r
        records.append(dict(world=w,path=path,initial=deepcopy(initial),world_definition=deepcopy(worlds[w]),allowed_support=list(support),verdict='PASS' if r['ok'] else 'FAIL' if r['endpoint_collision_proved'] else 'UNKNOWN',margin=margins(r) if r['ok'] else None,component_lower=dict(road=min(z['road_lower'] for z in r['rows']),collision=min(z['collision_lower'] for z in r['rows']),friction=1-max(z['friction_upper'] for z in r['rows'])) if r['ok'] else None))
        if stop_on_first and r['ok']:
            prefix=path[:common]
            if all(any(v==ww and p[:common]==prefix and rr['ok'] for (v,p),rr in checked.items()) for ww in support):
                stopped_on_certificate=True;break
    chosen,selection_work=select_prefix_policy(support,[(w,p,margins(r),sum(u[1]**2+u[0]**2 for u in p)) for (w,p),r in checked.items() if r['ok']],common,epsilon)
    selection_work.update(candidate_dynamics_replays=replay_cache.calls,candidate_dynamics_cache_hits=replay_cache.hits,stopped_on_first_certificate=stopped_on_certificate,unchecked_cells=len(remaining))
    if chosen is None:return dict(status='UNKNOWN',calls=calls,integration_calls=integration_calls,records=records,exhausted=exhausted,policy=None,selection_work=selection_work)
    m,cost,ps,best=chosen['margin'],chosen['cost'],chosen['paths'],chosen['best_certified_margin']
    # Replay against independent full roster; reserve budget for this separately.
    if max_checks is not None and calls+len(support)>max_checks:return dict(status='UNKNOWN',calls=calls,integration_calls=integration_calls,records=records,exhausted=True,policy=None)
    policy={};replay=[]
    for w,p in zip(support,ps):
        r=verify_path(initial,generated[p],p,w,Q(time),True,world_override=worlds[w]);calls+=1
        if not r['ok']:raise AssertionError('independent replay mismatch')
        replay.append(digest(r));policy[w]=dict(path=p,certificates=deepcopy(generated[p]))
    return dict(status='CERTIFIED_RESTRICTED_SUFFIX',policy=policy,calls=calls,integration_calls=integration_calls,records=records,exhausted=exhausted,margin=m,best_certified_margin=best,cost=cost,scope='FIRST_CERTIFIED_CANDIDATE_NOT_OPTIMAL' if stop_on_first else 'LEXICOGRAPHIC_CERTIFIED_CANDIDATE_PROXY_NOT_GLOBAL_OPTIMUM',replay=replay,selection_work=selection_work)


def context_identity(worlds,receipt):
    return digest(dict(worlds=worlds,receipt=receipt,deadline=4,road=ROAD,resource=RESOURCE,goal=GOAL,params=PARAMS.__dict__,dist=DIST,geometry=GEOM.__dict__))


class RollingCurve:
    """Public observations only; actual plant world remains outside this class.
    Replanning retains the absolute 4 s deadline and certified state enclosure.
    A point observation checks containment, never shrinks uncertainty by fiat.
    """
    def __init__(self,worlds,receipt,initial_point):
        if set(worlds)!=set(WORLDS) or type(receipt)!=int or receipt not in (1,2) or not box(INITIAL).contains(initial_point):raise ValueError('initial contract')
        from .continuous_resource_contract import check_roster
        check_roster(worlds,ROAD)
        self.worlds=deepcopy(worlds);self.receipt=receipt;self.support=tuple(worlds);self.time=0;self.enclosure=deepcopy(INITIAL);self.current=tuple(initial_point);self._pending=None;self.failed=False;self._inherited=None;self.context=context_identity(worlds,receipt)
    @property
    def pending(self):return deepcopy(self._pending)
    def _check(self):
        if self.context!=context_identity(self.worlds,self.receipt):self.failed=True;raise ValueError('context changed')
        if not box(self.enclosure).contains(self.current):self.failed=True;raise ValueError('state outside envelope')
    def _authorize(self,result):
        pol=result['policy'];first={tuple(v['path'][0]) for v in pol.values()}
        if set(pol)!=set(self.support) or len(first)!=1:raise AssertionError('nonpublic control')
        cert=next(iter(pol.values()))['certificates'][0]
        if any(v['certificates'][0]!=cert for v in pol.values()) or cert['initial']!=self.enclosure:raise AssertionError('inconsistent public tube')
        self._pending=(deepcopy(cert),deepcopy(pol));return dict(result,control=next(iter(first)),certificate=deepcopy(cert),remaining_rank=4-self.time,context=self.context)
    def _prior(self):
        z=self._inherited
        if z is None:return None
        if z['time']!=self.time or z['context']!=self.context or z['enclosure']!=self.enclosure or set(z['policy'])!=set(self.support) or digest(z['policy'])!=z['policy_digest']:return None
        common=max(0,self.receipt-self.time);pol=z['policy'];paths=[v['path'] for v in pol.values()]
        if any(len(v['path'])!=4-self.time or len(v['certificates'])!=4-self.time or v['certificates'][0]['initial']!=self.enclosure or v['path'][:common]!=paths[0][:common] for v in pol.values()):return None
        return pol
    def plan(self,paths,*,allow_inherited=True,**kwargs):
        if self.failed or self._pending is not None or self.time>=4:raise ValueError('not ready')
        self._check();old=self._prior()
        paths=list(paths)+([v['path'] for v in old.values()] if old else [])
        result=select_verified(self.enclosure,self.worlds,self.support,self.time,self.receipt,paths,**kwargs)
        if result['policy'] is not None:return self._authorize(result)
        if allow_inherited and old is not None:
            # Previously independently verified whole path; same context, exact
            # inherited enclosure, reduced public support and absolute deadline.
            # No new optimization claim or newly fabricated safety proof.
            return self._authorize(dict(result,status='INHERITED_RESTRICTED_SUFFIX',policy=deepcopy(old),margin=None,cost=None,replay=[],scope='PREVIOUSLY_REPLAYED_UNCHANGED_CONTEXT_SUFFIX'))
        return result
    def observe(self,time,state,observation):
        try:
            if self.failed or self._pending is None or type(time)!=int or time!=self.time+1:raise ValueError('clock or execution state')
            self._check();cert,pol=self._pending
            if not box(cert['endpoint']).contains(state):raise ValueError('state outside certified post')
            support=public_support(self.worlds,self.receipt,time,observation,self.support)
            self.time=time;self.current=tuple(state);self.enclosure=deepcopy(cert['endpoint']);self.support=support;self._pending=None
            tails={w:dict(path=pol[w]['path'][1:],certificates=pol[w]['certificates'][1:]) for w in support}
            self._inherited=None if time==4 else dict(time=time,context=self.context,enclosure=deepcopy(self.enclosure),policy=tails,policy_digest=digest(tails))
            return dict(time=time,support=support,remaining_rank=4-time,done=time==4)
        except Exception:
            self.failed=True;raise
