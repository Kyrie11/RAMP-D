"""A second, optional nominal candidate proposal using frozen local forecasts.
Preserve deterministic proposal. Do not treat a new ego query as causal truth.
No Native verification here; resulting paths must go through complete search.
"""
import math,time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from probe_continuous_public_control import path,state,slacks
from rampd_core.curved_branch_reference import GEOM


def predicted_overlap(task,params,profiles):
    if len(profiles)!=2:raise ValueError('branch profile roster')
    risk=0.;front=GEOM.center_offset_x_m+GEOM.length_m/2;rear=GEOM.center_offset_x_m-GEOM.length_m/2
    for b,prof in enumerate(profiles):
        times=prof['forecast_times_s'];occ=prof['other_occupancy_by_resource'];ws=task['worlds'][str(b*2)]['resource_windows'];p=path(params[0],params[b+1],b==0)
        if not times or any(not math.isfinite(t) or t<=0 or t>task['horizon'] for t in times) or any(x>=y for x,y in zip(times,times[1:])) or set(occ)!={r['id'] for r in ws}:raise ValueError('proposal forecast clock/roster')
        x=np.array([state(p,t)[0] for t in times]);dt=np.diff([0.]+list(times));cost=np.zeros(len(times))
        for r in ws:
            v=np.array(occ[r['id']],dtype=float)
            if v.shape!=x.shape or not np.isfinite(v).all() or (v<0).any() or (v>1+1e-6).any():raise ValueError('nominal occupation probability')
            # Smooth proxy for ego footprint overlap, not an exact contact test.
            lo,hi=r['x'];cost+=v*expit((x+front-lo)/.15)*expit((hi-x-rear)/.15)
        risk+=float(np.dot(dt,cost)/times[-1])/len(ws)/2
    return risk


def propose_risk_variant(task,z,pads,profiles,*,deadline,min_improvement=1e-4,slack_tolerance=.005):
    if not math.isfinite(deadline) or min_improvement<0 or slack_tolerance<0:raise ValueError('proposal settings')
    base=np.asarray(z,dtype=float);before=predicted_overlap(task,base,profiles)
    def ret(status,**kw):return dict(paths=[],status=status,baseline_proxy=before,**kw)
    if time.perf_counter()>=deadline:return ret('PROPOSAL_DEADLINE')
    def constraints(q):
        vals=slacks(task,q);out=[];off=0
        for w in task['worlds']:
            n=2*len(task['worlds'][w]['resource_windows']);out.extend(vals[off:off+n]);out.extend(a-b for a,b in zip(vals[off+n:off+n+4],pads[0 if w in ('0','1') else 1]));off+=n+4
        return [a-q[3] for a in out]
    # Keep nominal padded slack close to deterministic proposal. Never reduce
    # the original bank or certificate, even if this nominal variant fails.
    floor=max(-10.,float(base[3])-slack_tolerance)
    r=minimize(lambda q:predicted_overlap(task,q,profiles),base,bounds=[(0.,1.)]*3+[(floor,10.)],constraints=[{'type':'ineq','fun':constraints}],method='SLSQP',options={'maxiter':50,'ftol':1e-9})
    if time.perf_counter()>=deadline:return ret('PROPOSAL_DEADLINE')
    if not r.success or not np.isfinite(r.x).all() or min(constraints(r.x))< -1e-7:return ret('NOMINAL_UNRESOLVED')
    after=predicted_overlap(task,r.x,profiles);improvement=before-after
    if improvement<min_improvement or max(abs(r.x[:3]-base[:3]))<1e-5:return ret('NO_INCREMENTAL_NOMINAL_VALUE',variant_proxy=after,improvement=improvement)
    return dict(paths=[path(r.x[0],r.x[1],True),path(r.x[0],r.x[2],False)],status='PROPOSAL_ONLY',baseline_proxy=before,variant_proxy=after,improvement=improvement,params=r.x.tolist(),scope='FROZEN_QUERY_SHORT_HORIZON_NOMINAL_OVERLAP_NOT_CERTIFICATE')
