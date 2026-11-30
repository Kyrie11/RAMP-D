#!/usr/bin/env python3
"""Posterior over simulator response reasons; no private cause input to filter.
Uniform enumerated prior, exact declared observations, not real human awareness.
"""
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.joint_response_reference import IDS,supervision

def run(source,out):
    groups=defaultdict(list)
    for line in source.open():
        r=json.loads(line);list(supervision(r,'validation' if r['family']>=6 else 'training'))
        if r['family']>=6:groups[(r['family'],r['wait'],r['green'])].append(r)
    n=amb=0;stats=defaultdict(lambda:dict(n=0,positives=0,prior_brier=0.,posterior_brier=0.,ambiguous=0))
    for runs in groups.values():
        # Prefix classes refine only from current public Ego signal/actor centers.
        classes=[list(range(len(runs)))];T=runs[0]['steps']
        for k in range(T):
            new=[]
            for c in classes:
                partition=defaultdict(list)
                for w in c:
                    f=runs[w]['frames'][k];key=(tuple(f['state'][i] for i in IDS),f['observed']['e']);partition[key].append(w)
                new.extend(partition.values())
            classes=new
            for c in classes:
                n+=len(c);amb+=len(c) if len(c)>1 else 0
                for i in IDS[1:]:
                    for reason in runs[0]['frames'][k]['cause_flags'][i]:
                        all_values=[int(r['frames'][k]['cause_flags'][i][reason]) for r in runs];ys=[all_values[w] for w in c];prior=sum(all_values)/len(all_values);p=sum(ys)/len(ys);s=stats[reason];s['n']+=len(ys);s['positives']+=sum(ys);s['prior_brier']+=sum((v-prior)**2 for v in ys);s['posterior_brier']+=sum((v-p)**2 for v in ys);s['ambiguous']+=len(ys) if len(set(ys))>1 else 0
    for s in stats.values():
        s['prior_brier']/=s['n'];s['posterior_brier']/=s['n']
    out.mkdir(parents=True,exist_ok=False);r=dict(scope='FINITE_EXACT_MODEL_CAUSE_POSTERIOR_NOT_REAL_AWARENESS',groups=len(groups),windows=n,multiple_world_windows=amb,causes=dict(stats),formal_sc=False);(out/'summary.json').write_text(json.dumps(r,indent=2));print(r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
