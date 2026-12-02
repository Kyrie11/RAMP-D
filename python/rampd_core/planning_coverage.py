"""Exact, finite candidate-family coverage; NOT reduction of verifier support.
Rows must be produced by independent replay. Each candidate is a public policy
map, not a per-world choice. Unknown is neither failure proof nor safe.
"""
from itertools import combinations,product
from math import isfinite

VERDICTS={'PASS','FAIL','UNKNOWN'}

def signature(rows,selected):
    ids=tuple(selected)
    if not ids or len(set(ids))!=len(ids) or not set(ids)<=set(rows):raise ValueError('world roster')
    policies=set(rows[ids[0]]['policies']);out={}
    if not policies:raise ValueError('empty policy family')
    histories=set()
    for w in ids:
        r=rows[w]
        if set(r['policies'])!=policies or not r['history']:raise ValueError('incomplete policy/history roster')
        histories.add(tuple(r['history']))
    for p in sorted(policies):
        cells=[rows[w]['policies'][p] for w in ids];v={c['verdict'] for c in cells}
        if not v<=VERDICTS:raise ValueError('verdict')
        # Validate each positive cell, even if another world already FAILs.
        for c in cells:
            if c['verdict']=='PASS' and (type(c.get('margin')) not in (int,float) or not isfinite(c['margin']) or c['margin']<0 or type(c.get('completion')) not in (int,float) or not isfinite(c['completion']) or c['completion']<0):raise ValueError('invalid positive cell')
        # Preserve proven negative and unresolved evidence separately, even
        # when a different world already proves failure.
        verdict='FAIL' if 'FAIL' in v else 'UNKNOWN' if 'UNKNOWN' in v else 'PASS'
        margins=[c['margin'] for c in cells];times=[c['completion'] for c in cells]
        if any(x is not None and (not isinstance(x,(int,float)) or not isfinite(x)) for x in margins+times):raise ValueError('nonfinite witness')
        if verdict=='PASS' and any(x is None for x in margins+times):raise ValueError('missing positive witness')
        out[p]=(verdict,tuple(sorted(v)),min(margins) if verdict=='PASS' else None,max(times) if verdict=='PASS' else None)
    # Preserve every public-prefix cell, not just the aggregate root.
    prefixes={h[:k] for h in histories for k in range(1,len(h)+1)}
    by_prefix=[]
    for h in sorted(prefixes):
        subset=[w for w in ids if tuple(rows[w]['history'])[:len(h)]==h]
        cells={}
        for p in sorted(policies):
            cs=[rows[w]['policies'][p] for w in subset];vs={c['verdict'] for c in cs};v='FAIL' if 'FAIL' in vs else 'UNKNOWN' if 'UNKNOWN' in vs else 'PASS'
            cells[p]=(v,tuple(sorted(vs)),min(c['margin'] for c in cs) if v=='PASS' else None,max(c['completion'] for c in cs) if v=='PASS' else None)
        by_prefix.append((h,cells))
    return (tuple(sorted(histories)),out,by_prefix)

def opportunity_signature(rows,selected):
    """Additional extrema of *certified PASS cells*, even in mixed histories.
    Exact finite table only; no claim about unseen controls or continuous worlds.
    """
    ids=tuple(selected);base=signature(rows,ids);out=[]
    for h,_ in base[2]:
        subset=[w for w in ids if tuple(rows[w]['history'])[:len(h)]==h]
        cells={}
        for p in base[1]:
            good=[rows[w]['policies'][p] for w in subset if rows[w]['policies'][p]['verdict']=='PASS']
            cells[p]=None if not good else (min(c['margin'] for c in good),max(c['margin'] for c in good),min(c['completion'] for c in good),max(c['completion'] for c in good))
        out.append((h,cells))
    return base,out

def minimum_cover(rows,order=None,*,max_exact=12,preserve_opportunities=False):
    ids=tuple(rows) if order is None else tuple(order)
    if len(set(ids))!=len(ids) or set(ids)!=set(rows):raise ValueError('priority roster')
    sig=opportunity_signature if preserve_opportunities else signature
    target=sig(rows,ids);checks=0
    def same(s):
        nonlocal checks
        checks+=1;return sig(rows,s)==target
    if len(ids)<=max_exact:
        for n in range(1,len(ids)+1):
            for s in combinations(ids,n):
                if same(s):return dict(selected=list(s),checks=checks,minimum=True,signature=target,full_support=list(ids),formal_sc=False)
    # Bounded deletion search. Full set always remains a valid fallback.
    s=list(ids)
    for w in reversed(ids):
        q=[i for i in s if i!=w]
        if q and same(q):s=q
    if not same(s):raise AssertionError('coverage mismatch')
    return dict(selected=s,checks=checks,minimum=False,signature=target,full_support=list(ids),formal_sc=False)

def select_verified(rows,order,policy_priority,*,budget=None):
    """Counterexample-guided proposal; NEVER authorize from reduced support.
    Return only after full candidate-table replay; unknown on budget exhaustion.
    """
    ids=tuple(order)
    if set(ids)!=set(rows) or len(ids)!=len(rows):raise ValueError('world ranking')
    allsig=signature(rows,ids)[1];pp=tuple(policy_priority)
    if set(pp)!=set(allsig) or len(pp)!=len(allsig):raise ValueError('policy ranking')
    if budget is None:budget=len(ids)
    if type(budget) is not int or budget<1:raise ValueError('budget')
    s=[ids[0]];trace=[]
    for _ in range(budget):
        sub=signature(rows,s)[1];p=next((q for q in pp if sub[q][0]=='PASS'),None)
        if p is None:
            # No safe proposal does NOT imply full infeasibility unless every
            # candidate has an actual counterexample on the full support.
            return dict(status='INFEASIBLE_FINITE' if all(v[0]=='FAIL' for v in allsig.values()) else 'UNKNOWN',policy=None,trace=trace,selected=s,formal_sc=False)
        fail=[w for w in ids if rows[w]['policies'][p]['verdict']!='PASS'];trace.append(dict(selected=list(s),proposal=p,not_proved=fail))
        if not fail:return dict(status='VERIFIED_FINITE_CANDIDATE_POLICY',policy=p,trace=trace,selected=s,formal_sc=False)
        if _+1<budget:s.append(next(w for w in ids if w in fail and w not in s))
    return dict(status='UNKNOWN_BUDGET',policy=None,trace=trace,selected=s,formal_sc=False)

def curved_rows(certs,receipt=1,*,copies=0):
    """Replay actual Native certificates first; copies are explicit equivalent
    hypotheses for reduction QA, not extra independent traffic scenes."""
    from .curved_branch_reference import solve,WORLDS
    from fractions import Fraction as Q
    r=solve(certs,Q(receipt));hist={w:(('SILENCE',w) if receipt==1 else ('SILENCE','SILENCE',w)) for w in WORLDS}
    # Enumerate *complete* policy maps before any reduction. Early = four maps,
    # late = two common tails. Choices are functions of observation only.
    keys=tuple(WORLDS) if receipt==1 else ('SILENCE',)
    policies={','.join(f'{k}={o}' for k,o in zip(keys,os)):dict(zip(keys,os)) for os in product(WORLDS,repeat=len(keys))}
    rows={}
    for w in WORLDS:
        table={}
        for p,m in policies.items():
            c=r['checks'][m[w if receipt==1 else 'SILENCE']][w];pre=r['prefix'][w];v='PASS' if pre['ok'] and c['ok'] else 'FAIL' if c['endpoint_collision_proved'] else 'UNKNOWN';slabs=pre['rows']+c['rows'];table[p]=dict(verdict=v,margin=min(min(z['road_lower'],z['collision_lower']) for z in slabs) if v=='PASS' else None,completion=4 if v=='PASS' else None)
        rows[w]=dict(history=hist[w],policies=table)
    from copy import deepcopy
    for i in range(copies):rows[f'upper_copy_{i}']=deepcopy(rows['upper'])
    return rows,policies,r


def lazy_verified(worlds,policies,verify,*,budget=None):
    """Ranked finite PUBLIC policy family, lazy cell oracle.

    The caller must independently establish full support and nonanticipativity
    of every policy. No precomputed all-pairs table needed. FAIL requires a
    certified counterexample, UNKNOWN cannot eliminate a policy as infeasible.
    Early rejection only prunes the current complete policy, never the world.
    Budget counts actual oracle calls, not probability/score cutoffs.
    """
    worlds,policies=tuple(worlds),tuple(policies)
    if not worlds or not policies or len(set(worlds))!=len(worlds) or len(set(policies))!=len(policies):raise ValueError('complete unique rosters required')
    if budget is None:budget=len(worlds)*len(policies)
    if type(budget) is not int or budget<1:raise ValueError('cell budget')
    cells={};trace=[];rejected=[];unresolved=[];priority=list(worlds)
    def result(status,policy=None):
        return dict(status=status,policy=policy,checks=len(cells),full_cell_count=len(worlds)*len(policies),trace=trace,proven_rejected=rejected,unresolved=unresolved,full_support=list(worlds),formal_sc=False)
    for p in policies:
        unknown=False;fail=False;witness=[]
        for w in list(priority):
            if len(cells)>=budget:return result('UNKNOWN_BUDGET')
            c=verify(w,p);v=c['verdict']
            if v not in VERDICTS:raise ValueError('invalid oracle verdict')
            if v=='PASS':
                # Preserve the components, not just the worst scalar. No
                # learned score may replace an independent oracle witness.
                if not isinstance(c.get('margins'),dict) or not c['margins'] or not all(type(x) in (float,int) and isfinite(x) for x in c['margins'].values()) or type(c.get('completion')) not in (float,int) or not isfinite(c['completion']) or c['completion']<0:raise ValueError('missing positive witness')
                if c['margins'].get('road',0)<0 or 'collision' in c['margins'] and c['margins']['collision']<=0:raise ValueError('contradictory PASS margin witness')
                witness.append(c)
            cells[w,p]=c;trace.append(dict(world=w,policy=p,verdict=v))
            if v=='FAIL':
                rejected.append(p);priority.remove(w);priority.insert(0,w);fail=True;break
            if v=='UNKNOWN':unknown=True
        if fail:continue
        if unknown:unresolved.append(p);continue
        if len(witness)!=len(worlds):raise AssertionError('incomplete verifier support')
        keys=set(witness[0]['margins'])
        if any(set(c['margins'])!=keys for c in witness):raise ValueError('incompatible margin components')
        r=result('VERIFIED_FINITE_CANDIDATE_POLICY',p);r['certified_component_minima']={k:min(c['margins'][k] for c in witness) for k in sorted(keys)};r['worst_completion']=max(c['completion'] for c in witness);return r
    return result('INFEASIBLE_FINITE' if len(rejected)==len(policies) else 'UNKNOWN')
