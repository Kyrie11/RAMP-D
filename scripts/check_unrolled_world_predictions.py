#!/usr/bin/env python3
"""Exact finite hypothesis posterior for event/observation/occupancy.
Worlds are generated before matching public prefixes, not selected by truth.
Reference ceiling under known declared transition model; no learned claim.
"""
import argparse,json,sys,math
from collections import defaultdict,Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.joint_response_reference import IDS,supervision

def first(frames,k,H,head):
    def state(f):return (f['command']['version'],f['command']['direction']) if head=='event' else f['observed']['e']
    before=state(frames[k]);mark={None:0,'RED':0,'A':1,'B':2}
    for j in range(1,H+1):
        q=state(frames[k+j])
        if q!=before:return 1+3*(j-1)+mark[q[1] if head=='event' else q]
    return 0

def run(source,out,H=8):
    if type(H) is not int or not 1<=H<=32:raise ValueError('horizon')
    groups=defaultdict(list)
    for line in source.open():
        r=json.loads(line);list(supervision(r,'validation' if r['family']>=6 else 'training'))
        if r['family']>=6:groups[(r['family'],r['wait'],r['green'])].append(r)
    stats={m:dict(windows=0,ambiguous_event=0,ambiguous_observation=0,event_NLL=0.,observation_NLL=0.,event_time_NLL=0.,observation_time_NLL=0.,occupancy_Brier=0.,occupancy_knots=0,support_sum=0) for m in ('prior','current_signal','public_prefix')}
    for runs in groups.values():
        classes=[list(range(len(runs)))];T=runs[0]['steps'];all_worlds=classes[0]
        for k in range(T-H):
            def signature(w):
                f=runs[w]['frames'][k];return (tuple(f['state'][i] for i in IDS),f['observed']['e'])
            def partition(cs,key):
                new=[]
                for c in cs:
                    p=defaultdict(list)
                    for w in c:p[key(w)].append(w)
                    new.extend(p.values())
                return new
            classes=partition(classes,signature)
            for method,cs in [('prior',[all_worlds]),('current_signal',partition([all_worlds],lambda w:signature(w)[1])),('public_prefix',classes)]:
                for c in cs:
                    n=len(c);s=stats[method];s['windows']+=n;s['support_sum']+=n*n
                    for head in ('event','observation'):
                        ys=[first(runs[w]['frames'],k,H,head) for w in c];counts=Counter(ys);tc=Counter(0 if y==0 else 1+(y-1)//3 for y in ys)
                        s[head+'_NLL']-=sum(v*math.log(v/n) for v in counts.values());s[head+'_time_NLL']-=sum(v*math.log(v/n) for v in tc.values());s['ambiguous_'+head]+=n if len(counts)>1 else 0
                    for j in range(1,H+1):
                        for i in IDS:
                            count=sum(runs[w]['frames'][k+j]['occupancy'][i] for w in c);p=count/n;s['occupancy_Brier']+=count*(1-p)**2+(n-count)*p*p;s['occupancy_knots']+=n
    for s in stats.values():
        n=s['windows'];s['mean_support']=s['support_sum']/n
        for key in ('event_NLL','observation_NLL','event_time_NLL','observation_time_NLL'):s[key]/=n
        s['occupancy_Brier']/=s['occupancy_knots']
    out.mkdir(parents=True,exist_ok=False);r=dict(scope='EXACT_DECLARED_JOINT_HYPOTHESIS_REFERENCE',horizon=H,groups=len(groups),results=stats,formal_sc=False);(out/'summary.json').write_text(json.dumps(r,indent=2));print(r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--horizon',type=int,default=8);a=p.parse_args();run(a.source,a.output,a.horizon)
