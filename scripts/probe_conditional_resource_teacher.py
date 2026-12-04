#!/usr/bin/env python3
"""Generate diverse scoped multi-resource decision labels and replay policy witnesses."""
import argparse,json,sys,random,hashlib
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.conditional_resource_teacher import solve_resource_game
from rampd_core.datasets.split_manifest import canonical_digest

def task(seed):
    r=random.Random(seed);H=12;common=r.choice([True,False]);ws=[]
    for branch in ('A','B'):
        for variant in range(2):
            # Contingent receipt variants are separate hypotheses with identical
            # observations before receipt; no actual branch enters the controller.
            receipt=r.choice([1,2,3,5,7,9,None]);routes={}
            for a in [branch]+(['C'] if common else []):
                o=r.randrange(0,4);d=r.randrange(1,4);transfer=r.randrange(0,2);n=r.randrange(1,3);off=d+transfer;close=r.randrange(5,13)
                routes[a]=[dict(resource=a+':entry',open=o,close=close,offset=0,duration=d),dict(resource=a+':exit',open=r.randrange(0,5),close=r.randrange(6,14),offset=off,duration=n)]
            ws.append(dict(id=branch+str(variant),routes=routes,observations=[branch if receipt is not None and t>=receipt else 'SILENCE' for t in range(H+1)]))
    return ws,H

def run(out,count):
    out.mkdir(parents=True,exist_ok=False);rows=[];stats=Counter();hist=Counter();counter=0
    for k in range(count):
        W,H=task(74000+k);full=solve_resource_game(W,H);subset=solve_resource_game(W,H,selected=[W[0]['id']]);split='validation' if k%4==0 else 'training';stats[split+'_viable_'+str(full['viability'])]+=1
        if full['deferral_grid'] is not None:hist[str(full['deferral_grid'])]+=1
        if subset['viability']<full['viability'] or subset['viability'] and full['viability'] and subset['earliest_robust_completion']>full['earliest_robust_completion']:raise AssertionError('relaxation')
        counter+=int(subset['viability'] and not full['viability'] or full['viability'] and subset['earliest_robust_completion']<full['earliest_robust_completion'])
        row=dict(family=f'resource_grid:{74000+k}',split=split,inputs=dict(worlds=W,horizon=H),targets=full,single_world_relaxation=dict(viability=subset['viability'],completion=subset['earliest_robust_completion']),training_allowed=False,formal_sc=False,online_allowed=False);row['digest']=canonical_digest(row);rows.append(row)
    p=out/'rows.jsonl';p.write_text(''.join(json.dumps(x)+'\n' for x in rows));s=dict(scope='DECLARED_MULTI_RESOURCE_GRID_SMOKE',families=count,grid_queries=13*count,counts=dict(stats),deferral_histogram=dict(hist),single_world_optimistic_tasks=counter,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),general_continuous_deferral_labels=0,full_sc_labels=0,training_allowed=False,online_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(s,indent=2));print(s)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--tasks',type=int,default=96);a=p.parse_args();run(a.output,a.tasks)
