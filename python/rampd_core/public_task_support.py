"""Conditionally connect the public registry to the finite Native task.
All coordinates must already be in the task frame; no statistical predictions
are used. A caller's declared complete roster is not a real-world proof.
Roster completeness must cover the entire proposed horizon, including births.
This adapter binds obstacles only; the caller must separately supply the
independently valid ego state and a root-relative resource/time task.
A new root is built at each update; old policy certificates are NOT inherited
across changed support. Rectangular outer obstacles may be conservative.
"""
from copy import deepcopy
from fractions import Fraction as Q
from .interval import Interval,square,sqrt
from .public_reachability import _interval
from .curved_branch_reference import digest

def bind_public_task(task,tracks,bounds,*,cutoff,roster,roster_complete,ego_id,frame,offset=0):
    if frame!='DECLARED_TASK_LOCAL_METRES':raise ValueError('explicit common coordinate frame required')
    if type(roster_complete)!=bool or not isinstance(ego_id,str) or not ego_id:raise ValueError('roster scope')
    if type(offset)!=int or not 0<=offset<task['horizon'] or 'public_support_binding' in task:raise ValueError('fresh template and mission offset required')
    t=Q(cutoff);roster=tuple(roster)
    if t<0 or len(set(roster))!=len(roster) or ego_id not in roster:raise ValueError('roster/cutoff')
    by={r['id']:r for r in tracks}
    if len(by)!=len(tracks) or not set(by)<=set(roster) or not set(bounds)<=set(roster):raise ValueError('registry identity')
    if not roster_complete or ego_id not in by or Q(by[ego_id]['source_time_s'])!=t or Q(by[ego_id]['received_time_s'])>t:
        return dict(status='UNKNOWN_PUBLIC_SUPPORT',task=None,reason='INCOMPLETE_ROSTER_OR_EGO',physical_authorization=False)
    obs=[];missing=[]
    for i in roster:
        if i==ego_id:continue
        if i not in by or i not in bounds:missing.append(i);continue
        r=by[i];b=bounds[i];ts,tr=Q(r['source_time_s']),Q(r['received_time_s'])
        if not 0<=ts<=tr<=t:raise ValueError('future or invalid measurement')
        import math
        v,e,dim=b['center_speed_cap_mps'],b['measurement_radius_m'],b['dimensions_upper_m'];z=r['actor']['state']
        if (not isinstance(b.get('basis'),str) or not b['basis'] or len(dim)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in (v,e,*dim)) or min(v,e)<0 or min(dim)<=0 or r['actor']['id']!=i or len(z)!=7 or any(not math.isfinite(x) for x in z) or min(z[5:])<=0 or dim[0]<z[5] or dim[1]<z[6]):raise ValueError('bound/actor')
        rad=(_interval(t-ts)*Interval.point(v)+Interval.point(e)+sqrt(sum((square(Interval.point(x)) for x in dim),Interval.point(0.)))*Interval.point(.5)).hi
        obs.append(dict(obstacle=[[(Interval.point(x)-Interval.point(rad)).lo,(Interval.point(x)+Interval.point(rad)).hi] for x in z[:2]],obstacle_velocity=[[-v,v],[-v,v]],obstacle_reference_time_s=offset,public_actor=i))
    if missing:return dict(status='UNKNOWN_PUBLIC_SUPPORT',task=None,missing=missing,physical_authorization=False)
    new=deepcopy(task)
    for w in new['worlds'].values():w['obstacles']+=deepcopy(obs)
    # Digest changes even if geometric envelopes happen to be identical.
    new['public_support_binding']=dict(cutoff=str(t),valid_from_offset=offset,frame=frame,ego_id=ego_id,roster=list(roster),measurement_digest=digest(tracks),bound_digest=digest(bounds))
    from .multistage_resource_planner import validate_task
    validate_task(new)
    return dict(status='CONDITIONAL_DECLARED_PUBLIC_SUPPORT',task=new,physical_authorization=False)
