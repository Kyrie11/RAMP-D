#!/usr/bin/env python3
"""Restricted physically linked irreversible timing decision teacher.
Use the existing exact straight rest-WAIT then fixed 8s GO profile, with
world-dependent closed resource permission windows and complete message worlds.
GO is irreversible IN THIS OPTION CLASS (no interruption or alternate route).
Enumerate the original half-second decision grid. PASS witnesses use existing
continuous proof; FAIL requires a deadline or exact contact counterexample.
Never infer unrestricted continuous deferral or unsafe behavior from UNKNOWN.
"""
import argparse,json,sys
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
from functools import lru_cache
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.continuous_corridor_reference import CorridorWorld,verify,state
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha

TICK=Q(1,2);MANEUVER=Q(8)

def cell(world,close,start,deadline):
    if start+MANEUVER>deadline:return dict(status='FAIL',reason='FIXED_MANEUVER_COMPLETION_AFTER_DEADLINE')
    # Exact contact witness: rear axle x, body [x-1,x+3], resource [6,10].
    # This grid is used only for sufficient counterexamples, not for proving
    # clearance. The old continuous verifier proves the positive outer tube.
    for j in range(65):
        t=Q(j,8);x=state(t)[0];abs_t=start+t
        if x-1<=10 and x+3>=6 and not world.opens<=abs_t<=close:
            return dict(status='FAIL',reason='EXACT_SAMPLED_CONTACT_OUTSIDE_PERMISSION',witness=dict(time_s=str(abs_t),rear_axle_m=str(x),footprint_x_m=[str(x-1),str(x+3)]))
    proof=verify(world,start,deadline,substep=Q(1,8))
    if proof['ok']:
        a,b=map(Q,proof['resource_contact_outer'])
        if world.opens<=a<=b<=close:
            return dict(status='PASS',reason='EXACT_RESTRICTED_CONTINUOUS_TUBE_AND_PERMISSION_WINDOW',proof=proof)
    return dict(status='UNKNOWN',reason='OUTER_TUBE_OR_PERMISSION_NOT_PROVED',proof_reason=proof['reason'])

def build(worlds,closes,deadline):
    deadline=Q(deadline);closes=tuple(map(Q,closes));worlds=tuple(worlds)
    if len(worlds)!=2 or len(worlds)!=len(closes) or len({w.name for w in worlds})!=len(worlds) or deadline%TICK or any(not w.opens<c<=deadline for w,c in zip(worlds,closes)):raise ValueError('finite permission roster')
    times=tuple(i*TICK for i in range(int(deadline/TICK)+1));N=len(times);ids=tuple(range(len(worlds)));table={(i,k):cell(w,closes[i],t,deadline) for i,w in enumerate(worlds) for k,t in enumerate(times)}
    # Full observation history under the fixed WAIT prefix; no future delivery
    # times are revealed during silence. The WAIT tube is safe by original
    # reference: ego fixed [-1,3], resource starts 6, other rear >=7.
    histories={i:tuple(w.observed(t) for t in times) for i,w in enumerate(worlds)}
    def groups(B,k):
        g={}
        for i in B:g.setdefault(histories[i][:k+1],[]).append(i)
        return tuple(tuple(x) for x in g.values())
    @lru_cache(None)
    def solve(B,k,optimistic):
        statuses=[table[i,k]['status'] for i in B]
        if all(v!='FAIL' if optimistic else v=='PASS' for v in statuses):return dict(decision='GO',time_s=str(times[k]),worlds=[worlds[i].name for i in B])
        if k==N-1:return None
        children=[solve(C,k+1,optimistic) for C in groups(B,k+1)]
        if any(c is None for c in children):return None
        return dict(decision='WAIT',time_s=str(times[k]),worlds=[worlds[i].name for i in B],children=children)
    def forced(k,optimistic):
        nodes=[solve(C,k,optimistic) for C in groups(ids,k)]
        return None if any(x is None for x in nodes) else nodes
    lo=[k for k in range(N) if forced(k,False) is not None];hi=[k for k in range(N) if forced(k,True) is not None]
    # Monotone forced WAIT feasibility for this exact class; not assumed for
    # general temporal subproblems. Check both tables directly.
    if lo!=list(range(len(lo))) or hi!=list(range(len(hi))) or not set(lo)<=set(hi):raise ValueError('forced-wait support')
    possible=[{k for k in range(N) if table[i,k]['status']!='FAIL'} for i in ids]
    pair_relevant=all(possible) and not set.intersection(*possible)
    witness=None if not lo else forced(max(lo),False)
    if witness is not None:
        def replay(i,nodes):
            hits=[n for n in nodes if worlds[i].name in n['worlds']]
            if len(hits)!=1:raise ValueError('public witness coverage')
            n=hits[0];k=times.index(Q(n['time_s']))
            if n['decision']=='GO':
                if k<max(lo) or cell(worlds[i],closes[i],times[k],deadline)['status']!='PASS':raise ValueError('witness replay')
                return
            return replay(i,n['children'])
        for i in ids:replay(i,witness)
    # If no decision relevance (common possible GO), report timing bound but
    # don't claim information-dependent branch deferral.
    return dict(worlds=[dict(name=w.name,opens=str(w.opens),closes=str(c),receipt=str(w.receipt),actor_delay=str(w.actor_delay)) for w,c in zip(worlds,closes)],deadline_s=str(deadline),decision_grid_s=list(map(str,times)),wait_prefix='EXACT_REST_STAGING',fixed_maneuver_duration_s='8',cells=[dict(world=worlds[i].name,start_s=str(times[k]),**v) for (i,k),v in table.items()],disjoint_possible_start_sets=bool(pair_relevant),positive_policy=witness,restricted_viability=1 if lo else -1 if hi else 0,forced_wait_lower_s=str(times[max(lo)]) if lo else None,forced_wait_upper_s=str(times[max(hi)]) if hi else None,restricted_irreversible_deferral_lower_s=str(times[max(lo)]) if lo and pair_relevant else None,restricted_irreversible_deferral_upper_s=str(times[max(hi)]) if hi and pair_relevant else None,general_deferral=None,scope='FIXED_WAIT_THEN_IRREVERSIBLE_GO_TIME_CLASS_CONTINUOUS_TUBE_FINITE_DECISION_GRID',training_allowed=False,online_allowed=False,formal_sc=False)

def run(out):
    out=Path(out);rows=[];counts=Counter()
    # Distinct permission windows; all worlds and decision grid fixed before
    # checking any verdict. No selecting only successful tasks.
    configs=[(0,7,1,8,16,9,18),(0,7,3,8,16,9,18),(1,8,2,9,17,10,19),(1,8,4,9,17,10,19),(0,8,2,9,18,10,20),(0,7,4,8,17,10,19)]
    for j,(o1,c1,r1,o2,c2,r2,d) in enumerate(configs):
        worlds=[CorridorWorld('early',o1,r1,0),CorridorWorld('late',o2,r2,1)];z=build(worlds,[c1,c2],d);split='training' if j<4 else 'validation';z.update(family='restricted_irreversible_time_v7_'+str(j),split=split);z['digest']=canonical_digest(z);rows.append(z);counts[split+':families']+=1;counts[split+':viability:'+str(z['restricted_viability'])]+=1;counts[split+':decision_relevant']+=z['disjoint_possible_start_sets'];counts[split+':exact_restricted_deferral']+=z['restricted_irreversible_deferral_lower_s'] is not None and z['restricted_irreversible_deferral_lower_s']==z['restricted_irreversible_deferral_upper_s']
    out.mkdir(parents=True,exist_ok=False);p=out/'rows.jsonl';p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));s=dict(scope='EXISTING_CONTINUOUS_REFERENCE_WITH_FINITE_IRREVERSIBLE_TIMING_OPTIONS',rows=len(rows),counts=dict(counts),general_deferral_labels=0,files={p.name:file_sha(p)},training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(s,indent=2));return s
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.output),indent=2))
