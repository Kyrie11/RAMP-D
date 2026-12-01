#!/usr/bin/env python3
"""Learn a scene-persistent reaction distribution from eligible response evidence.
No selected-world identity online. Finite exact domain; Cartesian support is a
stress envelope, NOT a real-world completeness certificate.
"""
import argparse,json,sys,math
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.joint_response_reference import rollout,IDS
from rampd_core.datasets.world_distribution import public_frame,first_mark
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha

PROFILES=((0,0,1,2),(0,2,0,1),(0,3,2,0))
# New compositions chosen from the same per-actor delay supports, not new delays.
UNSEEN=((0,0,0,0),(0,2,2,2),(0,3,1,1))

def fit(runs):
    counts=Counter();unresolved=0
    for r in runs:
        if r['family']>=6:raise ValueError('training split')
        possible=[]
        for j,i in enumerate(IDS[1:],1):
            support=set(range(4))
            for f in r['frames']:
                if f['eligible'][j]:
                    age=round(f['features'][j][0]*10);move=bool(f['actions'][i]);support={d for d in support if (age>d)==move}
            if not support:raise ValueError('reaction evidence inconsistent')
            possible.append(support)
        if any(len(s)!=1 for s in possible):unresolved+=1;continue
        counts[(0,*[next(iter(s)) for s in possible])]+=1
    if not counts:raise ValueError('no identified profiles')
    return counts,unresolved

def run(source,out):
    gate=json.loads((source/'transition_audit/summary.json').read_text());root=source/'transition_labels';assert gate['status']=='DECLARED_LABEL_REPLAY_PASS' and gate['files']=={n:file_sha(root/n) for n in ('source_runs.jsonl','training.jsonl','validation.jsonl')}
    train=[]
    for l in (root/'source_runs.jsonl').open():
        r=json.loads(l)
        if r['family']<6:
            if r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}):raise ValueError('run digest')
            train.append(r)
    cnt,unresolved=fit(train);supports=[sorted({p[j] for p in cnt}) for j in range(1,4)];cart=[(0,*p) for p in product(*supports)];total=sum(cnt.values());marg=[Counter() for _ in range(3)]
    for p,n in cnt.items():
        for j in range(3):marg[j][p[j+1]]+=n
    def prior(p,method):
        joint=cnt[p]/total;ind=math.prod(marg[j][p[j+1]]/total for j in range(3))
        return joint if method=='joint_empirical' else ind if method=='factorized_persistent' else .5*joint+.5*ind
    methods=('joint_empirical','factorized_persistent','mixed_persistent');stats={(m,kind):Counter() for m in methods for kind in ('seen','unseen')};h=8;groups=0
    # Six held-out initial/candidate groups, two independent initial ACKs.
    for f,w in product(range(6,9),(0,8)):
        rr=[rollout(family=f,wait=w,ack=1,initial_ack=a,release=(0,2,0,1),reaction=p,green=19,steps=120) for a,p in product((0,5),cart)];groups+=1
        profiles=[tuple(r['reaction']) for r in rr];truth={i:('seen' if p in PROFILES else 'unseen') for i,p in enumerate(profiles) if p in (*PROFILES,*UNSEEN)};cells=[list(range(len(rr)))];fr=[r['frames'] for r in rr]
        for k in range(120-h):
            new=[]
            for cell in cells:
                part=defaultdict(list)
                for i in cell:part[public_frame(fr[i][k])].append(i)
                new.extend(part.values())
            cells=new
            for cell in cells:
                truths=[i for i in cell if i in truth]
                if not truths:continue
                ev={i:first_mark(fr[i],k,h,'event') for i in cell};ob={i:first_mark(fr[i],k,h,'observation') for i in cell}
                for m in methods:
                    weights={i:prior(profiles[i],m) for i in cell};z=sum(weights.values())
                    for i in truths:
                        s=stats[m,truth[i]];s['windows']+=1;s['prior_positive_truth']+=weights[i]>0;s['zero_compatible_mass']+=z==0
                        if not z:continue
                        s['resolved_windows']+=1;s['soft_truth_positive']+=weights[i]>0
                        for name,labels in [('event',ev),('observation',ob)]:
                            q=sum(v for j,v in weights.items() if labels[j]==labels[i])/z;s[name+'_NLL']-=math.log(max(q,1e-12))
                        for u in range(1,h+1):
                            for a in IDS:
                                p=sum(v*fr[j][k+u]['occupancy'][a] for j,v in weights.items())/z;s['occ_Brier']+=(p-fr[i][k+u]['occupancy'][a])**2
                            for a in IDS[1:]:
                                mu=sum(v*fr[j][k+u]['state'][a] for j,v in weights.items())/z;s['mean_progress_ADE']+=abs(mu-fr[i][k+u]['state'][a])
    report={}
    for (m,kind),s in stats.items():
        n=s['resolved_windows'];w=s['windows'];report.setdefault(m,{})[kind]=dict(windows=w,zero_compatible_mass=s['zero_compatible_mass'],prior_positive_truth=s['prior_positive_truth']/w,hard_cartesian_truth_retained=1.0,soft_true_positive=s['soft_truth_positive']/w,resolved=n,event_NLL=s['event_NLL']/n if n else None,observation_NLL=s['observation_NLL']/n if n else None,occupancy_Brier=s['occ_Brier']/(n*h*4) if n else None,mean_progress_ADE=s['mean_progress_ADE']/(n*h*3) if n else None)
    out.mkdir(parents=True,exist_ok=False);q=dict(scope='DECLARED_PERSISTENT_DELAY_COMPOSITION_STRESS_NOT_REAL_SUPPORT',training_runs=len(train),unresolved_training_runs=unresolved,profile_counts={str(k):v for k,v in cnt.items()},cartesian_profiles=len(cart),groups=groups,generated_runs=groups*2*len(cart),hard_support_semantics='ALL_CARTESIAN_WORLDS_RETAINED_UNTIL_EXACT_PUBLIC_INCOMPATIBILITY; ZERO_PRIOR_MASS_IS_NOT_EXCLUSION',results=report,formal_sc=False);(out/'summary.json').write_text(json.dumps(q,indent=2));print(q)
if __name__=='__main__':
 if not __debug__:raise RuntimeError('audit must run without -O')
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
