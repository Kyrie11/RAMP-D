#!/usr/bin/env python3
"""Reuse finite-cell MLP and losses on the existing preparation teacher.
Exact replay, frozen family split, paired preparation ablation. Diagnostic only.
The hypothesis roster is declared, NOT the realized hidden world or future observations.
"""
import argparse,json,sys
from collections import Counter,defaultdict
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from run_task_policy_pilot import make_game
from rampd_core.preparation_deferral_teacher import solve
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.learning.supervision_objectives import viability_term,deadline_term

PROFILES=('zero','half','route_dependent')

def source_of(g):
    return dict(task=dict(goal=g.task.goal,deadline=str(g.task.deadline),routes=list(g.task.allowed_routes)),worlds=[dict(id=w.name,receipt=None if w.receipt is None else str(w.receipt),message=w.message,routes=[dict(name=r.name,resource=r.resource,open=str(r.open),close=str(r.close),traversal=str(r.traversal),tail=str(r.tail)) for r in w.routes]) for w in g.worlds])

def features(row, include_preparation=True):
    """Same allowed-world encoding as audit_finite_task_signal, plus declared prep intervals.
    No profile ID, source ID, witness, target, or realized world in inputs.
    """
    z=row['source'];d=Q(z['task']['deadline']);x=[]
    for w in z['worlds']:
        a=[1.];rr={v['name']:v for v in w['routes']}
        for n in z['task']['routes']:
            q=rr.get(n);a+=([1.]+[float(Q(q[k])/d) for k in ('open','close','traversal','tail')]) if q else [0.]*5
        a += [float(w['receipt'] is not None),float(Q(w['receipt'] or '0')/d),float(w['message']=='A'),float(w['message']=='B')];x.extend(a)
    x.append(0.) # root anchor
    for w in z['worlds']:
        for n in z['task']['routes']:
            x.extend([float(Q(v)/d) if include_preparation else 0. for v in row['preparation_intervals'][w['id']+':'+n]])
    return x

def load(source):
    source=Path(source);p=source/'rows.jsonl';s=json.loads((source/'summary.json').read_text());rows=list(map(json.loads,p.open()));seen=set();families=defaultdict(dict);counts=Counter();shifts=[]
    if s['scope']!='RESTRICTED_CONTINUOUS_TIME_TEMPORAL_DISPATCH_NOT_NATIVE_OR_GENERAL_DEFERRAL' or s['files']['rows.jsonl']!=file_sha(p) or s['rows']!=len(rows) or s['general_deferral_labels']!=0 or s['physical_margin_labels']!=0 or any(s[k] is not False for k in ('training_allowed','online_allowed','formal_sc')):raise ValueError('preparation receipt')
    for r in rows:
        f=r['family'];sp=r['split'];pr=r['profile'];k=(f,pr)
        if k in seen or pr not in PROFILES or type(f) is not int or not 34000<=f<34240 or sp!=('training' if f<34180 else 'validation') or r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}) or r['source_digest']!=canonical_digest(r['source']) or any(r[k] is not False for k in ('training_allowed','online_allowed','formal_sc')):raise ValueError('preparation row identity')
        seen.add(k);g=make_game(f)
        if r['source']!=source_of(g):raise ValueError('preparation source replay')
        prep={(i,a):(Q(0),Q(0) if pr=='zero' else Q(1,2) if pr=='half' else Q({'A':'1','B':'3/2','COMMON':'2'}[a])) for i in g.root for a in g.task.allowed_routes}
        if r['preparation_intervals']!={str(i)+':'+a:[str(v) for v in p] for (i,a),p in prep.items()} or r['targets']!=solve(g,prep):raise ValueError('preparation exact replay mismatch')
        families[f][pr]=r
    if set(seen)!={(f,p) for f in range(34000,34240) for p in PROFILES} or s['families']!=len(families):raise ValueError('preparation roster mismatch')
    for f,rr in families.items():
        base=rr['zero']['targets'];g=make_game(f);legacy=max((t for k,t in enumerate(g.grid) if all(g.actions(C,k) for C in g.groups(g.root,t))),default=None)
        if base['viable']!=g.solve()['viable'] or legacy!=(Q(base['latest_decision_s']) if base['viable'] else None):raise ValueError('zero prep parity')
        for pr,r in rr.items():
            t=r['targets'];key=r['split']+':'+pr
            if t['viable'] and (not base['viable'] or Q(t['latest_decision_s'])>Q(base['latest_decision_s'])):raise ValueError('preparation monotonicity')
            counts[key+':rows']+=1;counts[key+':viable']+=t['viable'];counts[key+':became_infeasible']+=base['viable'] and not t['viable'];counts[key+':common_start_decision_different']+=sum(v['start_interval_s'][1]!=v['latest_decision_s'] for v in t['common_options'].values())
            if t['viable'] and base['viable']:shifts.append(float(Q(base['latest_decision_s'])-Q(t['latest_decision_s'])))
    if dict(counts)!=s['counts'] or max(shifts)!=s['decision_shift_max_s']:raise ValueError('preparation summary mismatch')
    return sorted(rows,key=lambda r:(r['family'],PROFILES.index(r['profile']))),dict(counts)

def pack(rows,include_preparation):
    x=torch.tensor([features(r,include_preparation) for r in rows],dtype=torch.float32);y=torch.tensor([int(r['targets']['viable']) for r in rows]);k=y.bool();d=torch.tensor([float(Q(r['targets']['remaining_decision_s'])/Q(r['source']['task']['deadline'])) if r['targets']['viable'] else 0. for r in rows],dtype=torch.float32)
    return x,y,d,k

def run(source,out,epochs=25,seeds=(7,17,27),deadline_scale=1.):
    if epochs<1 or not seeds or len(set(seeds))!=len(seeds) or not np.isfinite(deadline_scale) or deadline_scale<=0:raise ValueError('diagnostic settings')
    source=Path(source);out=Path(out);rows,counts=load(source);tr=[r for r in rows if r['split']=='training'];va=[r for r in rows if r['split']=='validation'];torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);predictions=[];results=[]
    _,Y,D,K=pack(tr,True);_,y,d,k=pack(va,True);prior=Y.float().mean();constant=D[K].mean()
    def metric(p,dp,idx=None):
        if idx is None:idx=torch.ones_like(k)
        yy=y[idx];kk=k&idx;err=(dp[kk]-d[kk])*12;return dict(rows=int(idx.sum()),positive=int(yy.sum()),known_deadlines=int(kk.sum()),AP=float(average_precision_score(yy,p[idx])) if yy.any() else None,Brier=float((p[idx]-yy).square().mean()),deadline_MAE_s=float(err.abs().mean()) if len(err) else None,deadline_overestimates=int((err>0).sum()))
    def paired(p,dp):
        pp=p.reshape(-1,3);dd=dp.reshape(-1,3);yy=y.reshape(-1,3);tt=d.reshape(-1,3);kk=k.reshape(-1,3);z={}
        for j,pr in enumerate(PROFILES[1:],1):
            common=kk[:,0]&kk[:,j];lost=kk[:,0]&~kk[:,j];actual=(tt[:,0]-tt[:,j])*12;pred=(dd[:,0]-dd[:,j])*12
            z[pr]=dict(both_viable=int(common.sum()),became_infeasible=int(lost.sum()),deadline_shift_MAE_s=float((pred[common]-actual[common]).abs().mean()),positive_deadline_shift=int((actual[common]>0).sum()),probability_drop_on_lost_mean=float((pp[lost,0]-pp[lost,j]).mean()) if lost.any() else None,viability_probability_monotonicity_violations=int((pp[:,j]>pp[:,0]+1e-7).sum()))
        return z
    base=metric(torch.full_like(y,float(prior),dtype=torch.float32),torch.full_like(d,float(constant)))
    for seed in seeds:
        for include in (False,True):
            torch.manual_seed(seed);X,Y,D,K=pack(tr,include);x,y,d,k=pack(va,include);m=nn.Sequential(nn.Linear(X.shape[1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2));opt=torch.optim.AdamW(m.parameters(),lr=.003);history=[];grad=None
            for _ in range(epochs):
                total=0.
                for ix in torch.randperm(len(X)).split(128):
                    p=m(X[ix]);auth=torch.ones_like(K[ix]);v=viability_term(p[:,0],Y[ix],auth);dt=deadline_term(p[:,1],D[ix],D[ix],K[ix],K[ix],auth);loss=v.value+deadline_scale*(dt.value if dt.value is not None else 0);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();total+=float(loss.detach())*len(ix)
                history.append(total/len(X))
            p=m(X);auth=torch.ones_like(K);grad={}
            for name,t in [('viability',viability_term(p[:,0],Y,auth)),('deadline',deadline_term(p[:,1],D,D,K,K,auth))]:
                g=torch.autograd.grad(t.value,tuple(m.parameters()),retain_graph=True,allow_unused=True);grad[name]=float(sum(a.square().sum() for a in g if a is not None).sqrt())
            with torch.no_grad():
                p=m(x);prob=p[:,0].sigmoid();dp=p[:,1];kind='with_preparation' if include else 'without_preparation';result=dict(seed=seed,model=kind,overall=metric(prob,dp),by_profile={pr:metric(prob,dp,torch.tensor([r['profile']==pr for r in va])) for pr in PROFILES},paired=paired(prob,dp),first_loss=history[0],last_loss=history[-1],gradient_norms=grad)
                results.append(result);predictions.extend(dict(seed=seed,model=kind,family=r['family'],profile=r['profile'],viable=bool(y[j]),deadline_s=float(d[j]*12) if k[j] else None,probability=float(prob[j]),predicted_deadline_s=float(dp[j]*12)) for j,r in enumerate(va))
            # Deliberately do not publish review-only fit as a production checkpoint.
    res=dict(scope='PREPARATION_EXISTING_FINITE_MLP_REVIEW_ONLY',source_sha256=file_sha(source/'rows.jsonl'),source_summary_sha256=file_sha(source/'summary.json'),exact_replay=True,counts=counts,training_families=len(tr)//3,validation_families=len(va)//3,train_rows=len(tr),validation_rows=len(va),train_known_deadlines=int(K.sum()),validation_known_deadlines=int(k.sum()),epochs=epochs,seeds=list(seeds),deadline_loss_scale=deadline_scale,constant=base,results=results,exact_structure=dict(Brier=0.,deadline_MAE_s=0.),C4='NOT_EVALUATED_EXACT_SOLVER_STRONGER_REFERENCE',training_allowed=False,online_allowed=False,formal_sc=False)
    (out/'summary.json').write_text(json.dumps(res,indent=2,allow_nan=False));(out/'predictions.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in predictions));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=25);p.add_argument('--deadline-scale',type=float,default=1.);a=p.parse_args();print(json.dumps(run(a.source,a.output,a.epochs,deadline_scale=a.deadline_scale),indent=2))
