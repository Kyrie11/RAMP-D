#!/usr/bin/env python3
"""Review-only diagnostic; realized conditions never online inputs."""
import argparse,json,sys,math,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.response_evidence import SCHEMA,support_outcome,event_before
from rampd_core.learning.response_hazard import ResponseHazard,support_nll,hazard_log_mass

def load(path,expected,max_scenes=None,max_rows=60000):
    if file_sha(path)!=expected:raise ValueError('label file hash mismatch')
    ids=set();sources={};digests={};rows=[];schemas=set()
    for line in path.open():
        r=json.loads(line);dg=r.pop('digest')
        if canonical_digest(r)!=dg:raise ValueError('label digest mismatch')
        split=r['split'];sid=r['scenario_id'];sd=r['source_digest'];key=(sid,r['actor_id'],r['cutoff'])
        if split not in ('training','validation') or key in ids or sources.get(sid,(split,sd))!=(split,sd) or digests.get(sd,sid)!=sid or r['training_allowed'] is not False:raise ValueError('source overlap / scope')
        ids.add(key);sources[sid]=(split,sd);digests[sd]=sid;schemas.add(r.get('schema','v1'))
        if max_scenes is None:
            if len(rows)>=max_rows:raise ValueError('audit row cap: use --max-scenes-per-split or a smaller manifest')
            rows.append(r)
    if max_scenes is not None:
        if max_scenes<1:raise ValueError('positive scene cap')
        chosen=set()
        for split in ('training','validation'):
            roster=[sid for sid,(s,_) in sources.items() if s==split];chosen.update(sorted(roster,key=lambda x:hashlib.sha256(('response-audit-v2:'+x).encode()).hexdigest())[:max_scenes])
        for line in path.open():
            r=json.loads(line)
            if r['scenario_id'] not in chosen:continue
            r.pop('digest')
            if len(rows)>=max_rows:raise ValueError('audit row cap: reduce --max-scenes-per-split')
            rows.append(r)
        if file_sha(path)!=expected:raise ValueError('label file changed during audit')
    if len(schemas)!=1 or not rows:raise ValueError('mixed/empty row schema')
    return rows,schemas.pop()

def features(r):
    v2=r.get('schema')==SCHEMA;z=r['inputs'] if v2 else r;ref=r['offline_reference'] if v2 else r;tar=ref['targets'];a=tar['first_sampled_start'];y=support_outcome(a);t=r['sample_times'];H=len(t)-1
    if len(a['allowed'])!=H+1 or t[0]!=r['cutoff'] or any(not math.isfinite(x) for x in t) or any(b<=a for a,b in zip(t,t[1:])):raise ValueError('target clock')
    leads=z['leader_candidates'];q=leads[0] if leads else {};shared=bool(q.get('shared_lane_hypotheses'));sig=ref['recorded_signal_hypotheses'];hist=z.get('history',{});lh=q.get('history',{})
    def scaled(x,scale):return [0.,0.] if x is None else [float(np.clip(x/scale,-3,3)),1.]
    public=[float(bool(leads)),float(shared),min(len(leads),4)/4,float(z['leader_candidates_truncated']),min(len(z['lane_hypotheses']),4)/4,float(z['lane_candidates_truncated'])]+scaled(q.get('projected_gap_m',q.get('gap_m')),35)+scaled(q.get('relative_speed_mps'),10)+scaled(hist.get('stationary_age_lower_s'),3)+[float(hist.get('age_left_censored',False))]+scaled(hist.get('speed_mps'),.3)+scaled(hist.get('accel_proxy_mps2'),2)+scaled(hist.get('history_motion_m'),.5)+scaled(lh.get('speed_mps'),5)+scaled(lh.get('accel_proxy_mps2'),2)+scaled(lh.get('history_motion_m'),1)
    stopped=lambda s:s['current_recorded_state'] in ('LANE_STATE_STOP','LANE_STATE_ARROW_STOP')
    sg=[float(bool(sig)),float(any(stopped(s) for s in sig)),float(any(s['current_recorded_state'] in ('LANE_STATE_GO','LANE_STATE_ARROW_GO') for s in sig))]
    l=[a['first_sampled_start'] for a in tar['leader_starts'] if a['actor_id']==q.get('actor_id')];s=[a['first_sampled_change'] for a in tar['signal_changes'] if a['lane_id'] in {x['lane_id'] for x in sig if stopped(x)}]
    if v2:
        l=[a['first_sampled_gap_opening'] for a in tar['leader_gap_opening'] if a['actor_id']==q.get('actor_id')]
        s=[a['first_sampled_go'] for a in tar['signal_go_proxy']]
    for a2 in l+s:
        if len(a2['allowed'])!=H+1:raise ValueError('condition clock')
    def evidence(ls,j):
        v=[event_before(a,j) for a in ls];return [float(1 in v),float(bool(v) and all(x==0 for x in v)),float(bool(v))]
    # Nominal decision grid is known at cutoff; actual future timestamps are
    # target metadata only. Do not use future clock jitter as a feature.
    if H!=30:raise ValueError('diagnostic requires a fixed 30-sample planned horizon')
    x=[[j/30,1.]+public+sg+evidence(l,j)+evidence(s,j) for j in range(H)]
    return x,a['allowed'],y,len(public)+2,dict(leader=bool(l),signal=bool(s),long_wait=(hist.get('stationary_age_lower_s') or 0)>=.8,wait_2s=(hist.get('stationary_age_lower_s') or 0)>=2.,wait_3s=(hist.get('stationary_age_lower_s') or 0)>=3.,history_available=hist.get('stationary_age_lower_s') is not None)

def ap(y,p):
    if not len(y) or not y.sum():return None
    order=np.argsort(-p,kind='stable');p=p[order];y=y[order];ends=np.r_[np.flatnonzero(p[1:]!=p[:-1]),len(p)-1];tp=np.cumsum(y)[ends];return float(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/tp[-1])

def metrics(y,p):
    good=y>=0;y=y[good];p=p[good];n=len(y)
    return dict(n=n,positive=int(y.sum()),AP=ap(y,p),Brier=float(np.mean((y-p)**2)) if n else None,TP=int(((p>=.5)&(y==1)).sum()),FP=int(((p>=.5)&(y==0)).sum()))

def run(path,expected,out,epochs,max_scenes=None,max_rows=60000):
    if epochs<1:raise ValueError('epochs')
    rows,schema=load(path,expected,max_scenes,max_rows);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    fs=[features(r) for r in rows];H={len(f[0]) for f in fs}
    if len(H)!=1:raise ValueError('variable horizon requires separate strata')
    x=torch.tensor([f[0] for f in fs],dtype=torch.float32);a=torch.tensor([f[1] for f in fs],dtype=torch.bool);y=np.array([-1 if f[2] is None else f[2] for f in fs]);d=fs[0][3];meta=[f[4] for f in fs];train=torch.tensor([i for i,r in enumerate(rows) if r['split']=='training' and not all(fs[i][1])]);val=torch.tensor([i for i,r in enumerate(rows) if r['split']=='validation'])
    if not len(train) or not len(val):raise ValueError('empty split')
    vy=y[val.numpy()];masks={k:np.array([meta[i][k] for i in val.tolist()]) for k in ('leader','signal','long_wait','wait_2s','wait_3s','history_available')};res=[]
    for seed in (7,17,27):
        for kind,cols in [('cutoff_only',list(range(d))),('logged_cutoff_signal_oracle',list(range(d+3))),('realized_leader_oracle',list(range(d))+list(range(d+3,d+6))),('realized_signal_oracle',list(range(d+3))+list(range(d+6,d+9))),('realized_world_oracle',list(range(x.shape[-1])))]:
            xx=x[:,:,cols].contiguous();torch.manual_seed(seed);model=ResponseHazard(len(cols));opt=torch.optim.AdamW(model.parameters(),lr=.003)
            for epoch in range(epochs):
                for ids in train[torch.randperm(len(train))].split(256):
                    loss,n=support_nll(model(xx[ids]),a[ids]);opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                logits=model(xx[val]);loss,n=support_nll(logits,a[val]);p=-torch.expm1(hazard_log_mass(logits)[:,0]).numpy()
            r=dict(seed=seed,kind=kind,masked_nll=float(loss),informative=n,metrics=metrics(vy,p),subgroups={k:metrics(vy[m],p[m]) for k,m in masks.items()});res.append(r);print(r,flush=True)
    # Constant-score baseline uses only known training outcomes. Informative
    # censoring can bias it; report rather than silently treating unknown as negative.
    ty=y[train.numpy()];known=ty>=0;base=float(ty[known].mean());constant=metrics(vy,np.full(len(vy),base));constant['training_known_rate']=base
    summary=dict(constant_baseline=constant,scope='REVIEW_ONLY_FACTUAL_ASSOCIATION_NOT_ONLINE_OR_CAUSAL',schema=schema,source_sha256=expected,epochs=epochs,max_scenes_per_split=max_scenes,max_rows=max_rows,counts={s:dict(Counter(str(f[2]) for r,f in zip(rows,fs) if r['split']==s)) for s in ('training','validation')},scenes={s:len({r['scenario_id'] for r in rows if r['split']==s}) for s in ('training','validation')},validation_previously_inspected=True,results=res,online_allowed=False,full_joint_training_allowed=False,formal_sc=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False));return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--labels',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=8);p.add_argument('--max-scenes-per-split',type=int);p.add_argument('--max-rows',type=int,default=60000);a=p.parse_args();s=json.loads(a.summary.read_text());expected=s['output_sha256'] if isinstance(s['output_sha256'],str) else s['output_sha256'][a.labels.name];run(a.labels,expected,a.output,a.epochs,a.max_scenes_per_split,a.max_rows)
