#!/usr/bin/env python3
"""Full declared mechanism roster, same-world paths, exact affine geometry.
No human response, native physical margin, or general task viability claim.
"""
import argparse,json,sys,tempfile,shutil
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.response_four_layer import configs,IDS,DT,split
from rampd_core.datasets.joint_response_reference import rollout
from rampd_core.datasets.shared_resource_scenario import ROSTER,RESOURCE,rectangle
from rampd_core.datasets.response_episode_views import risk_windows
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.finite_joint_reference import contact
from rampd_core.affine_margin_teacher import affine_separating_margin
from functools import lru_cache
MECHANISMS=('reference','long_wait','no_move','pause_restart','blocked_after_release','entry_gate_wait')
@lru_cache(maxsize=16384)
def pair_margin(a,b,c,d):
    m,t=affine_separating_margin(a,b,c,d)
    if (m<=0)!=(contact(a,b,c,d) is not None):raise ValueError('exact margin/contact mismatch')
    return m,t

def simulate(f,wait,mechanism):
    c=dict(configs(f)[0]);tick=0
    if mechanism=='long_wait':c['reaction']=[0,12,16,22]
    def policy(fs):
        nonlocal tick
        k=tick;tick+=1
        if mechanism=='no_move':return [True,False,False,False]
        if mechanism=='entry_gate_wait':return [True]+[not bool(x[7]) for x in fs[1:]]
        if mechanism=='pause_restart':return [True,k%14<7,k%11<6,k%17<7]
        return [True,k%16<8,True,k%23>=18]
    return rollout(**c,wait=wait,policy=None if mechanism in ('reference','long_wait') else policy)

def arm(f,wait,mechanism):
    r=simulate(f,wait,mechanism);fr=r['frames'];states=[x['state'] for x in fr]+[fr[-1]['next_state']];H=len(fr);times=[k*DT for k in range(H+1)];steps=[];margins=[];counts=Counter();eps=[]
    for k,x in enumerate(fr):
        if x['tick']!=k or x['next_state']!=states[k+1] or any(states[k+1][i]-states[k][i]!=x['actions'][i] for i in IDS):raise ValueError('declared handoff')
        a={i:rectangle(ROSTER[i],Q(states[k][i])) for i in IDS};b={i:rectangle(ROSTER[i],Q(states[k+1][i])) for i in IDS};occ0=[];occ1=[];spans=[];ms=[]
        for i in IDS:
            o0=contact(a[i],a[i],RESOURCE,RESOURCE) is not None;o1=contact(b[i],b[i],RESOURCE,RESOURCE) is not None;span=contact(a[i],b[i],RESOURCE,RESOURCE);target=None if span is None else [str(z) for z in span]
            if o0!=x['occupancy'][i] or target!=x['spans'][i]:raise ValueError('declared geometry')
            occ0.append(o0);occ1.append(o1);spans.append(target)
            if i!='e':counts['entry']+=not o0 and span is not None;counts['exit']+=span is not None and not o1
        for i,j in combinations(IDS,2):
            m,t=pair_margin(a[i],b[i],a[j],b[j]);ms.append((m,i,j,t));counts['pair_slabs']+=1;counts['contact_slabs']+=m<=0
        # Keep all pair components and witnesses. Signed axis separation is NOT Euclidean penetration distance.
        margins.append([[i,j,str(m),str(t)] for m,i,j,t in ms]);counts['ego_contact_slabs']+=sum(m<=0 and 'e' in (i,j) for m,i,j,t in ms)
        steps.append(dict(tick=k,progress=[states[k][i] for i in IDS],next_progress=[states[k+1][i] for i in IDS],move=[x['actions'][i] for i in IDS],eligible=x['eligible'],observed=[x['observed'][i] for i in IDS],command=x['command'],permit=x['permit'],occupancy=occ0,next_occupancy=occ1,contact_fractions=spans,axis_margin=margins[-1]))
    for j,i in enumerate(IDS[1:],1):
        risk=[bool(x['eligible'][j] and not x['features'][j][1]) for x in fr];event=[bool(x['actions'][i]) for x in fr]
        for ep in risk_windows(times,risk,event,previous_condition=False):
            eps.append(dict(actor=i,**ep));counts[ep['termination']]+=1;counts['risk_steps']+=len(ep['outcomes']);counts['long_wait_episodes']+=len(ep['outcomes'])>10
        counts['moving_to_stopped']+=sum(a and not b for a,b in zip(event,event[1:]))
    return dict(wait_ticks=wait,source_digest=r['digest'],initial_progress=[states[0][i] for i in IDS],steps=steps,episodes=eps,counts=dict(counts))

def run(out):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent));counts=Counter()
    try:
        with (tmp/'pairs.jsonl').open('x') as p:
            for f in range(9):
                for mech in MECHANISMS:
                    a,b=[arm(f,w,mech) for w in (0,8)];s=split(f)
                    if a['initial_progress']!=b['initial_progress']:raise ValueError('paired initial state')
                    delta=[[y-x for x,y in zip(u['next_progress'][1:],v['next_progress'][1:])] for u,v in zip(a['steps'],b['steps'])];row=dict(schema='rampd.declared_mechanism_views.v1',family=f,split=s,mechanism=mech,dt_s=DT,actors=list(IDS),resource=list(RESOURCE),arms=[a,b],paired_non_ego_progress_delta=delta,external_event_invariance=None,physical_margin=None,general_deferral=None,scope='DECLARED_AFFINE_MOTION_AND_AXIS_SEPARATION_NOT_NATIVE',training_allowed=False,online_allowed=False,formal_sc=False);row['digest']=canonical_digest(row);p.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');counts[s+':pairs']+=1;counts[s+':effect_pairs']+=any(any(x) for x in delta)
                    for z in (a,b):
                        counts[s+':runs']+=1;counts[s+':intervals']+=len(z['steps']);counts.update({s+':'+k:v for k,v in z['counts'].items()});counts.update({mech+':'+k:v for k,v in z['counts'].items()})
        z=dict(scope='FULL_DECLARED_MECHANISM_ROSTER_NOT_REAL_OR_NATIVE',counts=dict(counts),files={'pairs.jsonl':file_sha(tmp/'pairs.jsonl')},families=9,mechanisms=list(MECHANISMS),training_allowed=False,online_allowed=False,formal_sc=False);(tmp/'summary.json').write_text(json.dumps(z,indent=2));tmp.rename(out);return z
    except BaseException:shutil.rmtree(tmp);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.output))
