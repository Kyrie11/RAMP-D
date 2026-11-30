#!/usr/bin/env python3
"""Declared-only residual response and persistent joint-world diagnostics."""
import argparse,json,sys,math,time
from pathlib import Path
from collections import defaultdict
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.joint_response_reference import rollout,supervision,IDS
from rampd_core.datasets.world_distribution import first_mark,public_frame,marginalize,reaction_prior
PROFILES=((0,0,1,2),(0,2,0,1),(0,3,2,0))
def run(source,out,seed):
    torch.set_num_threads(1);torch.manual_seed(seed);out.mkdir(parents=True,exist_ok=False)
    runs=[json.loads(l) for l in source.open()];train=[];test=[];truth=[]
    for r in runs:
        s='training' if r['family']<6 else 'validation';rows=list(supervision(r,s));(train if s=='training' else test).extend(rows)
        if s=='validation':truth.append(r)
    def xy(rows):
        return torch.tensor([x for r in rows for x,v in zip(r['hypothesis_features'][1:],r['eligible'][1:]) if v]),torch.tensor([y for r in rows for y,v in zip(r['targets']['move'][1:],r['eligible'][1:]) if v],dtype=torch.float32)
    x,y=xy(train);v,t=xy(test);p_age=torch.stack([(y[(x[:,0]*10).round()==i].sum()+1)/(((x[:,0]*10).round()==i).sum()+2) for i in range(11)])
    def prior(z):return p_age[(z[:,0]*10).round().long()]
    m=torch.nn.Sequential(torch.nn.Linear(10,16),torch.nn.SiLU(),torch.nn.Linear(16,1));torch.nn.init.zeros_(m[-1].weight);torch.nn.init.zeros_(m[-1].bias)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    def logits(z):return torch.logit(prior(z))+m(z).squeeze(-1)
    for _ in range(8):
        for ix in torch.randperm(len(x)).split(256):
            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits(x[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
    torch.save(dict(model=m.state_dict(),p_age=p_age),out/'residual.pt');report={}
    with torch.no_grad():
        for name,fn in [('age',prior),('residual',lambda z:logits(z).sigmoid())]:
            start=time.perf_counter();p=fn(v);err=n=cmd=obs=occ=0
            for r in truth:
                c={k:r[k] for k in ('family','wait','ack','release','reaction','green','steps')};q=rollout(**c,policy=lambda f:fn(torch.tensor(f)).ge(.5).tolist())
                for a,b in zip(q['frames'],r['frames']):
                    err+=sum(abs(a['next_state'][i]-b['next_state'][i]) for i in IDS[1:]);n+=3;occ+=sum(a['occupancy'][i]!=b['occupancy'][i] for i in IDS[1:]);cmd+=a['command']!=b['command'];obs+=a['observed']['e']!=b['observed']['e']
            report[name]=dict(step_BCE=float(torch.nn.functional.binary_cross_entropy(p.clamp(1e-6,1-1e-6),t)),rollout_ADE=err/n,occupancy_error=occ/n,event_error=cmd/(n/3),observation_error=obs/(n/3),elapsed_s=time.perf_counter()-start)
    rp=reaction_prior([r for r in runs if r['family']<6],PROFILES)
    groups=[]
    with (out/'challenge_runs.jsonl').open('w') as raw:
        for f,w in product(range(6,9),(0,8)):
            rr=[rollout(family=f,wait=w,ack=a,initial_ack=i,release=l,reaction=p,green=19,steps=120) for a,i,l,p in product((1,3),(0,5),((0,0,0,0),(0,2,0,1)),PROFILES)]
            for r in rr:raw.write(json.dumps(r,separators=(',',':'))+'\n')
            groups.append(rr)
    stats={}
    for h in (4,8):
        s=dict(windows=0,event_ambiguous=0,observation_ambiguous=0,event_NLL=0.,observation_NLL=0.,occupancy_Brier=0.,mean_support=0.,map_event_accuracy=0.,map_observation_accuracy=0.,map_occupancy_Brier=0.,mixture_mean_ADE=0.,map_ADE=0.,all_truth_retained=True)
        for rr in groups:
            cls=[list(range(len(rr)))];n=len(rr)
            for k in range(rr[0]['steps']-h):
                new=[]
                for c in cls:
                    part=defaultdict(list)
                    for i in c:part[public_frame(rr[i]['frames'][k])].append(i)
                    new.extend(part.values())
                cls=new
                for c in cls:
                    z=sum(rp[tuple(rr[i]['reaction'])] for i in c);weights={i:rp[tuple(rr[i]['reaction'])]/z for i in c};p=marginalize(rr,k,h,weights);best=max(c,key=lambda i:weights[i]);s['windows']+=len(c);s['mean_support']+=len(c)**2
                    for head in ('event','observation'):
                        labels=[first_mark(rr[i]['frames'],k,h,head) for i in c];s[head+'_ambiguous']+=len(c) if len(set(labels))>1 else 0;bm=first_mark(rr[best]['frames'],k,h,head)
                        s[head+'_NLL']-=sum(math.log(float(p[head][j])) for j in labels);s['map_'+head+'_accuracy']+=sum(j==bm for j in labels)
                    for j in range(h):
                        for a,i in enumerate(IDS):
                            q=float(p['occupancy'][j][a]);ys=[rr[w]['frames'][k+j+1]['occupancy'][i] for w in c];b=rr[best]['frames'][k+j+1]['occupancy'][i];s['occupancy_Brier']+=sum((q-y)**2 for y in ys);s['map_occupancy_Brier']+=sum(b!=y for y in ys)
                        for i in IDS[1:]:
                            ys=[rr[w]['frames'][k+j+1]['state'][i] for w in c];mu=sum(float(weights[w])*rr[w]['frames'][k+j+1]['state'][i] for w in c);b=rr[best]['frames'][k+j+1]['state'][i];s['mixture_mean_ADE']+=sum(abs(mu-y) for y in ys);s['map_ADE']+=sum(abs(b-y) for y in ys)
        n=s['windows']
        for key in ('event_NLL','observation_NLL','mean_support','map_event_accuracy','map_observation_accuracy'):s[key]/=n
        for key in ('occupancy_Brier','map_occupancy_Brier'):s[key]/=n*h*len(IDS)
        for key in ('mixture_mean_ADE','map_ADE'):s[key]/=n*h*3
        stats[str(h)]=s
    result=dict(seed=seed,conditional_response=report,profile_prior={str(k):str(v) for k,v in rp.items()},challenge_runs=sum(map(len,groups)),joint_prediction=stats,scope='DECLARED_FINITE_COMPLIANT_REFERENCE_ONLY',formal_sc=False,real_world_training_allowed=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=7);a=p.parse_args();run(a.source,a.output,a.seed)
