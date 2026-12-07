"""Restricted straight six-step task proposal from declared resource clearance.
All worlds remain in hard support. Clearance windows and nominal controls are
proposal hints only; the independent continuous verifier remains authoritative.
"""
from fractions import Fraction as Q
from .continuous_resource_contract import resource_specs
from .declared_actor_motion import actor_outer
from .curved_tail_reference import gap
from .curved_branch_reference import GEOM,INITIAL
import math,time


def common_clear_windows(task,worlds,*,grid=64):
    """Exact time roster; keep slabs only when all declared outer obstacles
    are separated from the resource. Not a general capacity scheduler."""
    if not worlds or type(grid)!=int or not 1<=grid<=256:raise ValueError('window scope')
    specs={w:{k:(r,a,b) for k,r,a,b in resource_specs(task['worlds'][w],task['road'])} for w in worlds}
    keys=tuple(specs[worlds[0]]);H=Q(task['horizon']);out={}
    # One actor outer computation per slab, reused across all resources.
    bounds={k:(max(specs[w][k][1] for w in worlds),min(specs[w][k][2] for w in worlds)) for k in keys}
    edges=sorted({Q(i,grid) for i in range(task['horizon']*grid+1)}|{v for z in bounds.values() for v in z if 0<=v<=H});out={k:[] for k in keys}
    for a,b in zip(edges,edges[1:]):
        obs=[actor_outer(o,a,b) for w in worlds for o in task['worlds'][w]['obstacles']]
        for k in keys:
            lo,hi=bounds[k];r=specs[worlds[0]][k][0]
            if not(lo<=a<=b<=hi) or any(max(gap(x,y) for x,y in zip(o,r))<=0 for o in obs):continue
            if out[k] and out[k][-1][1]==a:out[k][-1]=(out[k][-1][0],b)
            else:out[k].append((a,b))
    return out


def clearance_paths(task,*,deadline=None,grid=64,pad_m=.03,pad_v=.02,pads_by_branch=None):
    """A small linear nominal jerk proposal, shared first two controls.
    Only the two-group straight task abstraction is supported. Longest clear
    interval is a heuristic; its failure cannot prove task infeasibility."""
    import numpy as np
    from scipy.optimize import linprog
    from .multistage_resource_planner import check_public,validate_task
    H=validate_task(task);ws=tuple(task['worlds']);groups=(('0','1'),('2','3'))
    if H!=6 or ws!=('0','1','2','3') or 'geometry' in task or any(not math.isfinite(x) or x<0 for x in (pad_m,pad_v)):raise ValueError('restricted clearance proposal')
    if any(task['worlds'][w]['observations'][:1]!=task['worlds']['0']['observations'][:1] for w in ws) or any(task['worlds'][w]['observations'][:2]!=task['worlds'][g[0]]['observations'][:2] for g in groups for w in g) or task['worlds']['0']['observations'][:2]==task['worlds']['2']['observations'][:2]:raise ValueError('two-stage public split required')
    pads_by_branch={} if pads_by_branch is None else pads_by_branch
    if any(len(z)!=2 or any(not math.isfinite(v) or v<0 for v in z) for z in pads_by_branch.values()):raise ValueError('proposal pads')
    def expired():return deadline is not None and time.perf_counter()>=deadline
    windows={};A=[];B=[];E=[];N=11;maps=([0,1,2,3,4,5],[0,1,6,7,8,9]);front=GEOM.center_offset_x_m+GEOM.length_m/2;rear=GEOM.center_offset_x_m-GEOM.length_m/2
    def vector(t,branch,power):
        z=np.zeros(N);t=float(t)
        for k,i in enumerate(maps[branch]):z[i]=(max(0.,t-k)**power-max(0.,t-k-1)**power)/math.factorial(power)
        return z
    def ub(row,b,margin=False):
        row=row.copy();row[-1]=1. if margin else 0.;A.append(row);B.append(b)
    for branch,g in enumerate(groups):
        if expired():return dict(paths=[],windows=windows,status='PROPOSAL_DEADLINE')
        wins=common_clear_windows(task,g,grid=grid);windows[str(branch)]={k:[[str(a),str(b)] for a,b in v] for k,v in wins.items()};spec=resource_specs(task['worlds'][g[0]],task['road'])
        for key,r,_,_ in spec:
            if not wins[key]:return dict(paths=[],windows=windows,status='NO_CLEAR_WINDOW_PROPOSAL')
            a,b=max(wins[key],key=lambda x:x[1]-x[0]);af,bf=float(a),float(b)
            pe,px=pads_by_branch.get((branch,key),(pad_m,pad_m))
            ub(vector(af,branch,3),r[0][0]-front-2*af-pe,True)
            ub(-vector(bf,branch,3),2*bf+rear-r[0][1]-px,True)
        for t in np.linspace(0,6,25):
            v=vector(t,branch,2);a=vector(t,branch,1);ub(v,1.95);ub(-v,1.95);ub(a,1.9);ub(-a,1.9)
        v=vector(6,branch,2);x=vector(6,branch,3);E.append(vector(6,branch,1));goal=task['goal'];ub(v,goal[3][1]-2-pad_v);ub(-v,2-goal[3][0]-pad_v);ub(x,goal[0][1]-12-pad_m,True);ub(-x,12-goal[0][0]-pad_m,True)
    if expired():return dict(paths=[],windows=windows,status='PROPOSAL_DEADLINE')
    c=np.zeros(N);c[-1]=-1.;r=linprog(c,A_ub=A,b_ub=B,A_eq=E,b_eq=[0.,0.],bounds=[(-1.,1.)]*10+[(-10.,10.)],method='highs')
    if not r.success or expired():return dict(paths=[],windows=windows,status='NOMINAL_UNRESOLVED' if not expired() else 'PROPOSAL_DEADLINE')
    paths=[tuple((float(r.x[i]),0.) for i in m) for m in maps];check_public(task,ws,{w:paths[int(w)//2] for w in ws},0)
    return dict(paths=paths,windows=windows,status='PROPOSAL_ONLY',nominal_slack_m=float(r.x[-1]),nominal_scope='SAMPLED_STRAIGHT_JERK_NOT_CERTIFICATE')


def tube_boundary_pads(path,certs,windows):
    """Local outer-tube errors at proposal window boundaries, NOT global bounds."""
    from .curved_branch_reference import box
    from .footprint import SweptFootprint
    front=GEOM.center_offset_x_m+GEOM.length_m/2;rear=GEOM.center_offset_x_m-GEOM.length_m/2
    def nominal(t):
        t=float(t);return 2*t+sum(j*(max(0.,t-k)**3-max(0.,t-k-1)**3)/6 for k,(j,_) in enumerate(path))
    slabs=[]
    for i,c in enumerate(certs):
        for z in c['segments']:
            a=Q(i)+Q(*map(int,z['start_time_exact']));b=Q(i)+Q(*map(int,z['end_time_exact']));slabs.append((a,b,z))
    result={}
    for rid,vs in windows.items():
        a,b=max((tuple(map(Q,v)) for v in vs),key=lambda x:x[1]-x[0])
        def extent(t):
            f=[SweptFootprint(box(z['tube']),GEOM,l,h).aabb.x for l,h,z in slabs if l<=t<=h]
            if not f:raise ValueError('missing boundary slab')
            return min(v.lo for v in f),max(v.hi for v in f)
        result[rid]=(max(0.,extent(a)[1]-(nominal(a)+front))+.005,max(0.,nominal(b)+rear-extent(b)[0])+.005)
    return result
