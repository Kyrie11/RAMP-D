#!/usr/bin/env python3
"""Leave-one-constructed-family-out SC cost/progress smoke; not real generalization.
Labels use complete offline certificate tables, features use only available
candidate geometry, observed outcomes, and actual cached-prefix counts.
"""
import argparse,hashlib,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import numpy as np
import torch
from rampd_core.learning.multistage_search_value import cache_budget_selector,minimum_bundle
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.multistage_resource_planner import search
from rampd_core.curved_branch_reference import INITIAL
from probe_multistage_search_value import nominal_penalty

def path(p):return tuple(tuple(u) for u in p)
def features(t,w,p,observed,cached_prefix,penalty):
    same=[s for v,q,s in observed if q==p];ww=[s for v,q,s in observed if v==w];n=len(t['worlds']);H=len(p)
    return [math.log1p(penalty),cached_prefix/H,(H-cached_prefix)/H,len(observed)/(n*5),sum(s=='PASS' for s in same)/n,sum(s=='UNKNOWN' for s in same)/n,sum(s=='FAIL' for s in same)/n,sum(s=='PASS' for s in ww)/5,sum(s=='UNKNOWN' for s in ww)/5,sum(s=='FAIL' for s in ww)/5, sum(abs(u[0]) for u in p)/H]

def ap(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p);order=np.argsort(-p,kind='stable');a=0.;seen=0;tp=0
    # tie-aware threshold AP
    for v in np.unique(p)[::-1]:
        z=y[p==v];seen+=len(z);tp+=int(z.sum());a+=int(z.sum())*tp/seen
    return a/int(y.sum()) if y.sum() else None

def fit(train):
    torch.manual_seed(7);X=torch.tensor([x for x,y,c in train],dtype=torch.float32);Y=torch.tensor([0 if y is None else y for x,y,c in train],dtype=torch.float32);mask=torch.tensor([y is not None for x,y,c in train]);C=torch.tensor([math.log1p(c) for x,y,c in train],dtype=torch.float32);mu=X.mean(0);sd=X.std(0,unbiased=False).clamp_min(.05);X=(X-mu)/sd
    net=torch.nn.Linear(X.shape[1],2);opt=torch.optim.AdamW(net.parameters(),lr=.03,weight_decay=.01)
    for _ in range(120):
        v=net(X);loss=torch.nn.functional.binary_cross_entropy_with_logits(v[mask,0],Y[mask])+torch.nn.functional.smooth_l1_loss(v[:,1],C);opt.zero_grad();loss.backward();opt.step()
    @torch.no_grad()
    def predict(x):
        z=net((torch.tensor(x,dtype=torch.float32)-mu)/sd);return z[...,0].sigmoid().numpy(),z[...,1].clamp(0,5).expm1().numpy()
    return predict

def run(source,work,out,actual):
    p=source/'families.json';fs=json.loads(p.read_text());table={f['family']:f for f in fs};summary=json.loads((work/'summary.json').read_text());raw=(work/'rows.jsonl').read_bytes();h=hashlib.sha256(p.read_bytes()).hexdigest()
    if hashlib.sha256(raw).hexdigest()!=summary['rows_sha256']:raise ValueError('work digest')
    torch.set_num_threads(1);allrows=[]
    for line in raw.splitlines():
        r=json.loads(line);z=dict(r);d=z.pop('digest');f=table[r['family']];i=r['inputs'];tar=r['targets'];w=i['world'];p=path(i['path']);obs=[(x['world'],path(x['path']),x['status']) for x in i['observed']]
        if canonical_digest(z)!=d or r['source_sha256']!=h or r['task_digest']!=canonical_digest(f['task']):raise ValueError('receipt')
        x=features(f['task'],w,p,obs,i['cached_prefix'],nominal_penalty(f['task'],w,p));allrows.append((r['family'],x,tar['discovery_progress'],tar['cell_seconds']))
    folds=[];all_y=[];all_p=[];all_cost=[];all_cost_pred=[]
    for k,f in table.items():
        train=[(x,y,c) for j,x,y,c in allrows if j!=k];test=[(x,y,c) for j,x,y,c in allrows if j==k];predict=fit(train);pr,co=predict([x for x,y,c in test]);ys=[y for x,y,c in test if y is not None];ps=[float(v) for v,(_,y,_) in zip(pr,test) if y is not None];all_y+=ys;all_p+=ps;all_cost += [c for x,y,c in test];all_cost_pred += co.tolist();rec=dict(family=k,train_rows=len(train),test_rows=len(test),known=len(ys),positive=sum(ys),AP=ap(ys,ps),brier=float(np.mean((np.array(ys)-ps)**2)) if ys else None)
        if actual:
            t=f['task'];bank=[path(x) for x in f['bank']];support=tuple(t['worlds']);pen={(w,p):nominal_penalty(t,w,p) for w in support for p in bank};results=[]
            for mode in ('cheap','cache_aware','gated_learned'):
                def choose(remaining,observed,new_integrations):
                    if mode=='cache_aware':return base(remaining,observed,new_integrations)
                    if mode=='cheap' or len(observed)<4:return min(remaining,key=lambda c:pen[c])
                    x=[features(t,w,p,observed,len(p)-new_integrations[p],pen[w,p]) for w,p in remaining];g,c=predict(x);score={z:float(a/(b+.05)) for z,a,b in zip(remaining,g,c)}
                    # Keep the structural bundle prior. Scores are heuristics,
                    # never support deletion or a safety probability.
                    passed={(w,p):0. for w,p,s in observed if s=='PASS'};costs={**passed,**{z:1./(.05+score[z]) for z in remaining}};b=minimum_bundle(t,support,costs)
                    selected=[(w,p) for w,p in b[1].items() if (w,p) in score] if b else []
                    return max(selected or list(remaining),key=lambda z:score[z])
                base=cache_budget_selector(t,support,pen);start=time.perf_counter();r=search(t,INITIAL,support,0,bank,max_checks=12,cache_aware_selector=choose);results.append(dict(mode=mode,certified=r['completion_certified'],checks=r['checks'],integrations=r['integrations'],seconds=time.perf_counter()-start))
            rec['search']=results
        folds.append(rec)
    report=dict(scope='LEAVE_ONE_RELATED_DECLARED_FAMILY_OUT_NOT_PRODUCTION_OR_INDEPENDENT_REAL_VALIDATION',folds=folds,known=len(all_y),positive=sum(all_y),AP=ap(all_y,all_p),brier=float(np.mean((np.array(all_y)-all_p)**2)),cost_mae_s=float(np.mean(np.abs(np.array(all_cost)-all_cost_pred))),training_allowed=False,formal_sc=False)
    if actual:report['methods']={m:dict(certified=sum(z['certified'] for f in folds for z in f['search'] if z['mode']==m),**{k:sum(z[k] for f in folds for z in f['search'] if z['mode']==m)/len(folds) for k in ('checks','integrations','seconds')}) for m in ('cheap','cache_aware','gated_learned')}
    out.write_text(json.dumps(report,indent=2,allow_nan=False));print({k:v for k,v in report.items() if k!='folds'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--actual',action='store_true');a=p.parse_args();run(a.source,a.work,a.output,a.actual)
