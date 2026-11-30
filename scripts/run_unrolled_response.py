#!/usr/bin/env python3
"""Train small conditional response head and measure teacher-forced + free rollout.
Physical gate is a declared model assumption, NOT a safety filter for real actors."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.joint_response_reference import rollout,supervision,IDS

def run(out,seed=7,factorial=False):
    torch.manual_seed(seed);torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False)
    configs=[dict(family=f,wait=w,ack=a,release=(0,2,0,1),reaction=(0,*r),steps=120,green=16 if f<6 else 19) for f in range(9) for w in (0,8) for a,r in ((1,(0,1,2)),(3,(2,0,1)),(1,(3,2,0)))]
    if factorial:
        from itertools import product
        configs=[dict(family=f,wait=w,ack=a,release=l,reaction=(0,*r),steps=120,green=16 if f<6 else 19) for f,w,a,l,r in product(range(9),(0,8),(1,3),((0,0,0,0),(0,2,0,1)),((0,1,2),(2,0,1),(3,2,0)))]
    train=[];test=[];truth=[];counts={};paths={s:(out/(s+'.jsonl')).open('w') for s in ('training','validation')}
    raw=(out/'source_runs.jsonl').open('w')
    for c in configs:
        r=rollout(**c);raw.write(json.dumps(r,separators=(',',':'))+'\n');s='training' if c['family']<6 else 'validation';rows=list(supervision(r,s));(train if s=='training' else test).extend(rows)
        if s=='validation':truth.append((c,r))
        for row in rows:
            paths[s].write(json.dumps(row,separators=(',',':'))+'\n')
            for reason in row['targets']['response_reason'][1:]:counts[reason]=counts.get(reason,0)+1
    raw.close()
    for p in paths.values():p.close()
    def xy(rows):
        return torch.tensor([x for r in rows for x,v in zip(r['hypothesis_features'][1:],r['eligible'][1:]) if v]),torch.tensor([y for r in rows for y,v in zip(r['targets']['move'][1:],r['eligible'][1:]) if v],dtype=torch.float32)
    x,y=xy(train);v,t=xy(test);models={};p_age=torch.stack([(y[(x[:,0]*10).round()==i].sum()+1)/(((x[:,0]*10).round()==i).sum()+2) for i in range(11)])
    def age(x):return p_age[(x[:,0]*10).round().long()]
    def immediate(x):return torch.ones(len(x))
    def fixed(x):return (x[:,0]>=.2).float()
    for name,cols in [('age_mlp',[0,1]),('physical_mlp',list(range(10)))]:
        m=torch.nn.Sequential(torch.nn.Linear(len(cols),24),torch.nn.SiLU(),torch.nn.Linear(24,1));opt=torch.optim.AdamW(m.parameters(),lr=.005)
        for ep in range(12):
            for ix in torch.randperm(len(x)).split(256):
                loss=torch.nn.functional.binary_cross_entropy_with_logits(m(x[ix][:,cols]).squeeze(-1),y[ix]);opt.zero_grad();loss.backward();opt.step()
        m.eval();torch.save(m.state_dict(),out/(name+'.pt'));models[name]=(lambda z,m=m,cols=cols:m(z[:,cols]).squeeze(-1).sigmoid())
    report={};comparators=dict(immediate=immediate,fixed_delay=fixed,age_empirical=age,**models)
    with torch.no_grad():
      for name,fn in comparators.items():
        p=fn(v);res=dict(step_Brier=float((p-t).square().mean()),step_BCE=float(torch.nn.functional.binary_cross_entropy(p.clamp(1e-6,1-1e-6),t)),step_examples=len(t));e=occ=cmd=obs=n=0;starts=[];future=[]
        for c,r in truth:
            q=rollout(**c,policy=lambda f:fn(torch.tensor(f)).ge(.5).tolist())
            for f,g in zip(q['frames'],r['frames']):
                e+=sum(abs(f['next_state'][i]-g['next_state'][i]) for i in IDS[1:]);n+=3;occ+=sum(f['occupancy'][i]!=g['occupancy'][i] for i in IDS[1:]);cmd+=f['command']['direction']!=g['command']['direction'];obs+=f['observed']['e']!=g['observed']['e']
            for i in IDS[1:]:
                a=next((f['tick'] for f in r['frames'] if f['actions'][i]),c['steps']);b=next((f['tick'] for f in q['frames'] if f['actions'][i]),c['steps']);starts.append(abs(a-b)*.5)
            if len(future)==0:future=[dict(tick=f['tick'],truth=g['next_state'],prediction=f['next_state']) for f,g in zip(q['frames'],r['frames'])]
        res.update(rollout_ADE=e/n,occupancy_error=occ/n,event_state_error=cmd/(len(truth)*120),observation_state_error=obs/(len(truth)*120),first_motion_MAE_s=sum(starts)/len(starts));report[name]=res;(out/(name+'_example.json')).write_text(json.dumps(future))
    # Paired candidate intervention: same hidden config, different explicit ego wait.
    a=rollout(**configs[0]);b=rollout(**dict(configs[0],wait=8));paired=sum(any(f['state'][i]!=g['state'][i] for i in IDS[1:]) for f,g in zip(a['frames'],b['frames']))
    summary=dict(factorial=factorial,scope='DECLARED_COMPLIANT_UNIT_STEP_MODEL_ONLY',seed=seed,runs=len(configs),train_rows=len(train),validation_rows=len(test),eligible_train=len(y),eligible_validation=len(t),reason_counts=counts,paired_other_state_difference_ticks=paired,results=report,formal_sc=False,real_world_training_allowed=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=7);p.add_argument('--factorial',action='store_true');a=p.parse_args();run(a.output,a.seed,a.factorial)
