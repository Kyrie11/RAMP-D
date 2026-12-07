"""Offline-learned fixed-bank work ranking; never an authorization or pruning rule.
Input includes only declared hypotheses and already observed verification status.
Targets are finite-reference discovery and retirement, not general viability.
"""
from collections import Counter
import math
import numpy as np
from .multistage_search_value import budget_selector

FEATURES=('cheap_log','remaining_fraction','pass_fraction','fail_fraction','unknown_fraction','world_pass_fraction','world_remaining_fraction','shared_attempted_prefix_fraction','jerk_abs_mean','steer_abs_mean','receipt_fraction','world_count','bank_count')
TARGETS=('discovery','fail_retirement','unknown_retirement')

def features(task,support,cell,remaining,observed,cheap,offset=0):
    w,p=cell;support=tuple(support);remaining=tuple(remaining);observed=tuple(observed)
    H=len(p);n=len(remaining)+len(observed);cnt=Counter(v for _,_,v in observed);wc=Counter(v for q,_,v in observed if q==w)
    wr=sum(q==w for q,_ in remaining);wn=wr+sum(wc.values());bank=len({q for _,q in remaining}|{q for _,q,_ in observed})
    prefix=max((j for _,q,_ in observed for j in range(1,H+1) if q[:j]==p[:j]),default=0)
    receipt=next((i+1 for i,o in enumerate(task['worlds'][w]['observations'][offset:]) if o!='SILENCE'),H+1)
    v=[math.log1p(max(0.,cheap(w,p))),len(remaining)/n,cnt['PASS']/n,cnt['FAIL']/n,cnt['UNKNOWN']/n,wc['PASS']/wn,wr/wn,prefix/H,sum(abs(u[0]) for u in p)/H,sum(abs(u[1]) for u in p)/H,receipt/(H+1),len(support),bank]
    if not all(math.isfinite(x) for x in v):raise ValueError('nonfinite work features')
    return v


def fit(rows, ridge=1.):
    x=np.asarray([r['x'] for r in rows],dtype=float);mu=x.mean(0);sd=np.maximum(x.std(0),1e-6);z=np.c_[np.ones(len(x)),np.clip((x-mu)/sd,-8,8)];coefs=[];den=[]
    for j in range(len(TARGETS)):
        mask=np.array([r['y'][j] is not None for r in rows]);a=z[mask];y=np.asarray([r['y'][j] for r in rows if r['y'][j] is not None]);den.append(int(mask.sum()))
        if not len(y):raise ValueError('no target supervision')
        reg=np.eye(z.shape[1])*ridge;reg[0,0]=0.
        coefs.append(np.linalg.solve(a.T@a+reg,a.T@y).tolist())
    return dict(schema='rampd.sc_work_pilot.v1',features=list(FEATURES),targets=list(TARGETS),mean=mu.tolist(),scale=sd.tolist(),coefficients=coefs,denominators=den,scope='DECLARED_FIXED_BANK_RANK_ONLY',formal_sc=False,production_training_allowed=False)


class WorkRanker:
    def __init__(self,task,support,cheap,model,offset=0):
        self.task=task;self.support=tuple(support);self.cheap=cheap;self.offset=offset;self.work=[]
        if model.get('schema')!='rampd.sc_work_pilot.v1' or model.get('features')!=list(FEATURES) or model.get('targets')!=list(TARGETS) or model.get('formal_sc') is not False or model.get('production_training_allowed') is not False:raise ValueError('work model scope')
        self.mu=np.asarray(model['mean']);self.sd=np.asarray(model['scale']);self.coef=np.asarray(model['coefficients'])
        if self.mu.shape!=(len(FEATURES),) or self.sd.shape!=self.mu.shape or self.coef.shape!=(len(TARGETS),len(FEATURES)+1) or not all(np.isfinite(z).all() for z in (self.mu,self.sd,self.coef)) or np.any(self.sd<=0):raise ValueError('work model shape')
    def __call__(self,remaining,observed):
        x=np.asarray([features(self.task,self.support,c,remaining,observed,self.cheap,self.offset) for c in remaining]);q=np.clip(np.c_[np.ones(len(x)),np.clip((x-self.mu)/self.sd,-8,8)]@self.coef.T,0.,1.)
        # Heuristic trade-off chosen in advance, no safety meaning. Prefer
        # discovery; reward both types of retirement less. Use log cheap cost
        # instead of incompatible raw units, and retain bundle compatibility.
        penalties={c:math.log1p(max(0.,self.cheap(*c)))+2*(1-v[0])+.25*(1-v[1])+.1*(1-v[2]) for c,v in zip(remaining,q)}
        cell=budget_selector(self.task,self.support,penalties,self.offset)(remaining,observed)
        self.work.append(dict(observed=len(observed),remaining=len(remaining),selected_world=cell[0],selected_path=cell[1],estimated_targets=q[list(remaining).index(cell)].tolist()))
        return cell
