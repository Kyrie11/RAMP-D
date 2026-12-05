#!/usr/bin/env python3
"""Joint nominal multiple-shooting candidate proposal for declared 4s tasks.
Steering rates at all segments, shared before receipt; zero jerk is a restricted
actuator class. SLSQP success is NOT proof; all candidates go to Native.
"""
import argparse,json,math,sys,time
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import numpy as np
from scipy.optimize import minimize
from rampd_core.curved_branch_reference import INITIAL,ROAD,GEOM,GOAL
from rampd_core.rolling_curve_planner import select_verified
from rampd_core.continuous_resource_contract import resource_specs
from probe_continuous_resource_bridge import resource_scenarios,schedule_scores
from probe_rolling_curve_planner import candidates

# Nominal 4D dynamics, v=2 and a=jerk=0 by declared candidate class.
def segment(x,u):
    def f(z):return np.array([2*math.cos(z[2]),2*math.sin(z[2]),2/2.8*math.tan(z[3]),u])
    dt=1/16;z=np.array(x);out=[]
    for j in range(16):
        k1=f(z);k2=f(z+dt*k1/2);k3=f(z+dt*k2/2);k4=f(z+dt*k3);z=z+dt*(k1+2*k2+2*k3+k4)/6
        if j%2==1:out.append(z.copy())
    return z,out


def nominal_box(z):
    x,y,h,d=z;c=math.cos(h);s=math.sin(h);cx=x+GEOM.center_offset_x_m*c;cy=y+GEOM.center_offset_x_m*s;ex=abs(c)*GEOM.length_m/2+abs(s)*GEOM.width_m/2;ey=abs(s)*GEOM.length_m/2+abs(c)*GEOM.width_m/2
    return ((cx-ex,cx+ex),(cy-ey,cy+ey))


def sep(a,b):return max(max(y[0]-x[1],x[0]-y[1]) for x,y in zip(a,b))


def propose(worlds,receipt,bank,maxiter=25):
    W=tuple(worlds);N=len(W);K=receipt+N*(4-receipt);initial=np.zeros(4);scores=schedule_scores([(w,p) for w in W for p in bank],worlds,[0,0,0,2,0,0],0)
    groups={p[:receipt]:[q for q in bank if q[:receipt]==p[:receipt]] for p in bank};ps=max(([max(paths,key=lambda p:scores[w,p]) for w in W] for paths in groups.values()),key=lambda q:min(scores[w,p] for w,p in zip(W,q)))
    controls=np.array([u[1] for u in ps[0][:receipt]]+[u[1] for p in ps for u in p[receipt:]])
    def ctrl(z):return [np.r_[z[:receipt],z[receipt+i*(4-receipt):receipt+(i+1)*(4-receipt)]] for i in range(N)]
    def nodes(z):return z[K:K+N*16].reshape(N,4,4)
    ns=[]
    for p in ps:
        x=initial.copy();q=[]
        for u in p:x,_=segment(x,u[1]);q.append(x)
        ns.append(q)
    z0=np.r_[controls,np.array(ns).ravel(),0.];memo={}
    def evaluate(z):
        key=z.tobytes()
        if key in memo:return memo[key]
        U=ctrl(z);X=nodes(z);m=z[-1];eq=[];ineq=[]
        for i,w in enumerate(W):
            prev=initial;sp=resource_specs(worlds[w],ROAD)
            for j,u in enumerate(U[i]):
                end,slabs=segment(prev,u);eq.extend(end-X[i,j]);prev=X[i,j]
                for k,q in enumerate(slabs,1):
                    ti=j+k/8;xy=nominal_box(q);ineq.extend([min(x[0]-r[0],r[1]-x[1])-m for x,r in zip(xy,ROAD)]);ineq.append(sep(xy,worlds[w]['obstacle'])-m);ineq.append(.2-abs(q[3]));
                    for _,r,a,b in sp:
                        if not float(a)<=ti<=float(b):ineq.append(sep(xy,r)-.005)
            goal=X[i,-1];eq.append(goal[3]);
            for v,idx in zip(goal[:3],(0,1,2)):ineq.extend([v-GOAL[idx][0],GOAL[idx][1]-v])
        # memo bounded to last evaluation; avoids duplicated eq/ineq evaluation.
        value=(np.array(eq),np.array(ineq));memo.clear();memo[key]=value;return value
    bounds=[(-.099,.099)]*K+[(-2,14),(-3,3),(-.5,.5),(-.2,.2)]*(N*4)+[(-3.,3.)]
    result=minimize(lambda z:-z[-1]+.02*float(np.sum(z[:K]**2)),z0,method='SLSQP',bounds=bounds,constraints=[dict(type='eq',fun=lambda z:evaluate(z)[0]),dict(type='ineq',fun=lambda z:evaluate(z)[1])],options=dict(maxiter=maxiter,ftol=1e-7));eq,ineq=evaluate(result.x);paths=[tuple((0.,float(u)) for u in p) for p in ctrl(result.x)]
    # Every finite, bounded candidate may be checked, including an unsuccessful
    # nominal optimizer. Never coerce its terminal state or alter Native limits.
    valid=all(math.isfinite(v) and abs(v)<=.1 for p in paths for _,v in p) and all(p[:receipt]==paths[0][:receipt] for p in paths)
    return (paths if valid else []),dict(nominal_success=bool(result.success),message=str(result.message),iterations=int(result.nit),equality_residual=float(np.max(np.abs(eq))),min_inequality=float(ineq.min()),nominal_margin=float(result.x[-1]),new_paths=len(set(paths)-set(bank)) if valid else 0,shared_prefix=receipt,steering_variables=K,state_node_variables=N*16)


def run(out,maxiter):
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for fam,receipt,W in resource_scenarios():
        bank=candidates(tuple(W));ref=select_verified(INITIAL,W,tuple(W),0,receipt,bank);t=time.perf_counter();paths,diag=propose(W,receipt,bank,maxiter);opt_s=time.perf_counter()-t;new=select_verified(INITIAL,W,tuple(W),0,receipt,bank+paths)
        if ref['policy'] is not None and (new['policy'] is None or new['best_certified_margin']+1e-12<ref['best_certified_margin']):raise AssertionError('candidate augmentation lost certified score')
        r=dict(family=fam,receipt=receipt,old_status=ref['status'],new_status=new['status'],old_margin=ref.get('margin'),new_margin=new.get('margin'),old_best_margin=ref.get('best_certified_margin'),new_best_margin=new.get('best_certified_margin'),old_cost=ref.get('cost'),new_cost=new.get('cost'),optimization_s=opt_s,old_checks=ref['calls'],new_checks=new['calls'],new_paths=paths,diagnostic=diag);rows.append(r);print(r,flush=True)
    p=out/'rows.jsonl';p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));report=dict(scope='DECLARED_JOINT_STEERING_MULTIPLE_SHOOTING_CANDIDATES_NOT_FULL_SQP_OR_SC',tasks=len(rows),nominal_success=sum(r['diagnostic']['nominal_success'] for r in rows),old_certified=sum(r['old_status'].startswith('CERTIFIED') for r in rows),new_certified=sum(r['new_status'].startswith('CERTIFIED') for r in rows),best_margin_improvements=sum(r['old_best_margin'] is not None and r['new_best_margin']>r['old_best_margin']+1e-10 for r in rows),mean_optimization_s=float(np.mean([r['optimization_s'] for r in rows])),formal_sc=False,online_allowed=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--maxiter',type=int,default=25);a=p.parse_args();run(a.output,a.maxiter)
