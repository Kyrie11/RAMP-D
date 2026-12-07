"""Finite-table diagnostics, NOT online labels or proof of continuous infeasibility.
The full PASS table is oracle-only. Work replay uses recorded outcomes, not time.
"""
from itertools import product
from .multistage_search_value import minimum_bundle, budget_selector
import math


def compatible_bundles(task, support, paths, *, max_combinations=100000):
    support=tuple(support); paths=tuple(tuple(tuple(u) for u in p) for p in paths)
    H=task['horizon']; n=len(paths)**len(support)
    if not support or len(set(support))!=len(support) or not paths or len(set(paths))!=len(paths) or not set(support)<=set(task['worlds']) or any(len(p)!=H for p in paths):raise ValueError('finite roster')
    if n>max_combinations:raise ValueError('finite enumeration cap')
    result=[]
    for ps in product(paths,repeat=len(support)):
        if all(ps[i][k]==ps[j][k] or task['worlds'][w]['observations'][:k]!=task['worlds'][q]['observations'][:k] for i,w in enumerate(support) for j,q in enumerate(support[:i]) for k in range(H)):
            result.append(frozenset(zip(support,ps)))
    return result


def audit_replay(task,support,paths,verdicts,penalties=None,*,max_checks=None):
    """Replay only the selector and PASS bundle logic, count final W rechecks.
    Not a replay of Native, wall time, integration failure or exact policy quality.
    """
    support=tuple(support);paths=tuple(tuple(tuple(u) for u in p) for p in paths)
    remaining=[(w,p) for p in paths for w in support]
    if set(remaining)!=set(verdicts) or any(v not in ('PASS','FAIL','UNKNOWN') for v in verdicts.values()):raise ValueError('incomplete table')
    if max_checks is not None and (type(max_checks)!=int or max_checks<0):raise ValueError('budget')
    if penalties is not None and (set(penalties)!=set(remaining) or any(not math.isfinite(x) or x<0 for x in penalties.values())):raise ValueError('penalties')
    selector=None if penalties is None else budget_selector(task,support,penalties)
    obs=[];cache=set();found=False
    while remaining and (max_checks is None or len(obs)+1+len(support)<=max_checks):
        c=remaining[0] if selector is None else selector(tuple(remaining),tuple(obs));remaining.remove(c)
        w,p=c;cache.update(p[:j] for j in range(1,len(p)+1));obs.append((w,p,verdicts[c]))
        passed={(w,p):0. for w,p,v in obs if v=='PASS'}
        if minimum_bundle(task,support,passed) is not None:found=True;break
    return dict(bundle_found=found,checks=len(obs)+(len(support) if found else 0),candidate_checks=len(obs),unique_prefixes=len(cache),order=[dict(world=w,path=p,status=v) for w,p,v in obs],scope='FINITE_TABLE_REPLAY_NO_WALL_TIME_OR_AUTHORIZATION')


def exclusion_targets(task,support,paths,verdicts,observed):
    """Count finite *search* alternatives retired by an observation. UNKNOWN
    retires a cell only at this verifier/resolution, never a physical strategy.
    Count certified policies separately from optimistic untested alternatives.
    """
    bundles=compatible_bundles(task,support,paths);cells={(w,tuple(tuple(u) for u in p)) for w in support for p in paths}
    if cells!=set(verdicts) or not set(observed)<=cells or any(v not in ('PASS','FAIL','UNKNOWN') for v in verdicts.values()):raise ValueError('table')
    observed=set(observed);bad={c for c in observed if verdicts[c]!='PASS'};optimistic=[b for b in bundles if not b&bad];actual=[b for b in bundles if all(verdicts[c]=='PASS' for c in b)]
    passed={c for c in observed if verdicts[c]=='PASS'}
    base=min((len(b-passed) for b in actual),default=None)
    out=[]
    for c in sorted(cells-observed):
        v=verdicts[c];retired=sum(c in b for b in optimistic) if v!='PASS' else 0
        after=min((len(b-(passed|{c} if v=='PASS' else passed)) for b in actual),default=None)
        out.append(dict(world=c[0],path=c[1],status=v,optimistic_before=len(optimistic),retired_at_fixed_resolution=retired,physical_fail_witness_retired=retired if v=='FAIL' else 0,unknown_retired=retired if v=='UNKNOWN' else 0,discovery_before=base,discovery_after=after,discovery_progress=None if base is None else base-after,training_allowed=False))
    return out


class DeferredSelector:
    """Run cheap first; lazily request prediction once on the same search state.
    No re-search, no loss of remaining cells, no use of oracle outcomes.
    A non-finite or missing returned score is rejected, not converted to certainty.
    """
    def __init__(self,task,support,cheap,produce,*,cheap_checks=4,offset=0):
        if type(cheap_checks)!=int or cheap_checks<0:raise ValueError('cheap checks')
        self.task=task;self.support=tuple(support);self.cheap=dict(cheap);self.produce=produce;self.cheap_checks=cheap_checks;self.offset=offset;self.triggered=False;self.selector=budget_selector(task,support,self.cheap,offset)
    def __call__(self,remaining,observed):
        if not self.triggered and len(observed)>=self.cheap_checks:
            self.triggered=True;extra=self.produce(tuple(remaining),tuple(observed))
            if not set(extra)<=set(self.cheap) or any(not math.isfinite(v) or v<0 for v in extra.values()):raise ValueError('prediction penalties')
            self.selector=budget_selector(self.task,self.support,{c:v+extra.get(c,0.) for c,v in self.cheap.items()},self.offset)
        return self.selector(remaining,observed)
