#!/usr/bin/env python3
"""Six-state nominal multiple shooting, two-stage proxy objective. No SC claim.
Native unchanged, includes exact terminal acceleration constraint.
"""
import argparse,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import numpy as np
from scipy.optimize import minimize
from rampd_core.curved_branch_reference import INITIAL,ROAD,GEOM,GOAL,PARAMS,generate,verify_path
from rampd_core.rolling_curve_planner import select_verified
from rampd_core.continuous_resource_contract import resource_specs
from probe_continuous_resource_bridge import resource_scenarios,schedule_scores
from probe_rolling_curve_planner import candidates
from probe_public_multiple_shooting import nominal_box,sep


def segment(x,u):
    def f(z):
        px,py,h,v,a,d=z;return np.array([v*math.cos(h),v*math.sin(h),v/PARAMS.wheelbase_m*math.tan(d),a,u[0],u[1]])
    z=np.array(x,dtype=float);out=[];dt=1/8
    for j in range(8):
        k1=f(z);k2=f(z+dt*k1/2);k3=f(z+dt*k2/2);k4=f(z+dt*k3);z=z+dt*(k1+2*k2+2*k3+k4)/6;out.append(z.copy())
    return z,out


def propose(W,receipt,bank,maxiter):
    ids=tuple(W);N=len(ids);K=receipt+N*(4-receipt);x0=np.array([0.,0.,0.,2.,0.,0.]);scores=schedule_scores([(w,p) for w in ids for p in bank],W,x0,0);groups={p[:receipt]:[q for q in bank if q[:receipt]==p[:receipt]] for p in bank};ps=max(([max(paths,key=lambda p:scores[w,p]) for w in ids] for paths in groups.values()),key=lambda q:min(scores[w,p] for w,p in zip(ids,q)))
    def controls(z):
        U=z[:2*K].reshape(K,2);return [np.concatenate([U[:receipt],U[receipt+i*(4-receipt):receipt+(i+1)*(4-receipt)]]) for i in range(N)]
    nodes=[]
    for p in ps:
        x=x0.copy();r=[]
        for u in p:x,_=segment(x,u);r.append(x)
        nodes.extend(r)
    z0=np.r_[np.array(list(ps[0][:receipt])+[u for p in ps for u in p[receipt:]]).ravel(),np.array(nodes).ravel(),0.];memo={}
    specs=[resource_specs(W[w],ROAD) for w in ids]
    def eval_(z):
        key=z.tobytes()
        if key in memo:return memo[key]
        eq=[];ineq=[];X=z[2*K:-1].reshape(N,4,6);m=z[-1];U=controls(z)
        for i,w in enumerate(ids):
            prev=x0
            for j,u in enumerate(U[i]):
                end,slabs=segment(prev,u);eq.extend(end-X[i,j]);prev=X[i,j]
                # Include segment start as well as all nominal knots; not a swept certificate.
                for k,q in enumerate([x0 if j==0 else X[i,j-1]]+slabs):
                    t=j+k/8;xy=nominal_box(q[[0,1,2,5]]);v,a,d=q[3:];ineq.extend([min(x[0]-r[0],r[1]-x[1])-m for x,r in zip(xy,ROAD)]);ineq.extend([sep(xy,W[w]['obstacle'])-m,v,4-v,2-abs(a),.2-abs(d)])
                    fr=(a*a+(v*v*math.tan(d)/PARAMS.wheelbase_m)**2)/(PARAMS.friction_coefficient*PARAMS.gravity_mps2)**2;ineq.append(1-fr-m)
                    for _,r,opening,closing in specs[i]:
                        if not float(opening)<=t<=float(closing):ineq.append(sep(xy,r)-.005)
            goal=X[i,-1]
            for k,(lo,hi) in enumerate(GOAL):
                if lo==hi:eq.append(goal[k]-lo)
                else:ineq.extend([goal[k]-lo,hi-goal[k]])
        value=np.array(eq),np.array(ineq);memo.clear();memo[key]=value;return value
    # The exact same nominal proxy is used at both stages; no global claim.
    bounds=[(-.95,.95),(-.099,.099)]*K+[(-2,14),(-3,3),(-.5,.5),(0,4),(-2,2),(-.2,.2)]*(N*4)+[(-3.,3.)];constraints=[dict(type='eq',fun=lambda z:eval_(z)[0]),dict(type='ineq',fun=lambda z:eval_(z)[1])];options=dict(maxiter=maxiter,ftol=1e-7)
    st=time.perf_counter();a=minimize(lambda z:-z[-1],z0,method='SLSQP',bounds=bounds,constraints=constraints,options=options)
    def diag(r):
        e,i=eval_(r.x);return dict(success=bool(r.success),message=str(r.message),iterations=int(r.nit),eq_max=float(np.abs(e).max()),ineq_min=float(i.min()),margin=float(r.x[-1]))
    d1=diag(a);b=None;d2=None
    if d1['success'] and d1['eq_max']<1e-6 and d1['ineq_min']>=-1e-6:
        threshold=a.x[-1]-.01
        b=minimize(lambda z:max(float(np.sum(u**2)) for u in controls(z)),a.x,method='SLSQP',bounds=bounds,constraints=constraints+[dict(type='ineq',fun=lambda z:z[-1]-threshold)],options=options);d2=diag(b);d2['margin_threshold']=float(threshold);d2['threshold_ok']=bool(b.x[-1]>=threshold-1e-6)
    r=b if d2 and d2['success'] and d2['eq_max']<1e-6 and d2['ineq_min']>=-1e-6 and d2['threshold_ok'] else a
    paths=[tuple(tuple(map(float,u)) for u in p) for p in controls(r.x)];valid=all(math.isfinite(v) and abs(v)<=lim for p in paths for u in p for v,lim in zip(u,(1,.1))) and all(p[:receipt]==paths[0][:receipt] for p in paths)
    return paths if valid else [],dict(stage1=d1,stage2=d2,control_variables=2*K,state_variables=N*24,elapsed_s=time.perf_counter()-st,nonzero_jerk=any(abs(u[0])>1e-9 for p in paths for u in p),exact_nonzero_jerk=any(u[0]!=0 for p in paths for u in p),max_abs_jerk=max(abs(u[0]) for p in paths for u in p))


def run(out,maxiter,limit):
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for f,receipt,W in list(resource_scenarios())[2:2+limit]:
        bank=candidates(tuple(W));ref=select_verified(INITIAL,W,tuple(W),0,receipt,bank);ps,d=propose(W,receipt,bank,maxiter);new=select_verified(INITIAL,W,tuple(W),0,receipt,bank+ps);newonly=select_verified(INITIAL,W,tuple(W),0,receipt,ps)
        if ref['policy'] is not None and (new['policy'] is None or new['best_certified_margin']+1e-10<ref['best_certified_margin']):raise ValueError('augmentation lost incumbent')
        path_audits=[]
        for w,p in zip(W,ps):
            certs=generate(INITIAL,p)
            if certs is not None:
                v=verify_path(INITIAL,certs,p,w,terminal=True,world_override=W[w]);path_audits.append(dict(world=w,accepted=v['accepted'],failed_slabs=v['failed_slabs'],endpoint=v['endpoint']))
        row=dict(family=f,receipt=receipt,diagnostic=d,path_audits=path_audits,old_status=ref['status'],augmented_status=new['status'],new_only_status=newonly['status'],old_margin=ref.get('best_certified_margin'),augmented_margin=new.get('best_certified_margin'),new_paths=ps,old_checks=ref['calls'],augmented_checks=new['calls']);rows.append(row);print(row,flush=True)
    (out/'summary.json').write_text(json.dumps(dict(scope='NOMINAL_SIX_STATE_TWO_STAGE_CANDIDATE_ONLY',rows=rows,formal_sc=False,online_allowed=False),indent=2,allow_nan=False))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--maxiter',type=int,default=15);p.add_argument('--limit',type=int,default=2);a=p.parse_args();run(a.output,a.maxiter,a.limit)
