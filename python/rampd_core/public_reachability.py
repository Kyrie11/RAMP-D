"""Conditional support from *received* measurements, never from prediction mass.
Bounds are caller declarations, not inferred from logs. Unseen actors and missing
bound contracts prevent complete clearance. This is not a general belief filter.
"""
from fractions import Fraction as Q
import math
from .interval import Interval
from .model import StateBounds
from .footprint import SweptFootprint,VehicleGeometry
from .continuous_resource_evidence import capacity_slabs

def _interval(q):
    return Interval.from_decimal(str(q.numerator))/Interval.from_decimal(str(q.denominator))

def public_resource_support(tracks, resources, groups, start, end, bounds, *, roster, roster_complete, step=Q(1,10)):
    """Absolute clocks. Bounds refer to geometric box center and 3D dimensions.
    Each track uses only its last received state, not its hidden current state.
    Roster is externally declared; absence from registry is never removal.
    """
    start,end,step=Q(start),Q(end),Q(step)
    if not 0<=start<end or step<=0 or type(roster_complete)!=bool: raise ValueError('clock/roster')
    roster=tuple(roster); by={r['id']:r for r in tracks}
    if len(by)!=len(tracks) or len(set(roster))!=len(roster) or not set(by)<=set(roster) or not set(bounds)<=set(roster):raise ValueError('identity')
    tubes={}; missing={}; zero=Interval.point(0.)
    for i in roster:
        if i not in by or i not in bounds:
            missing[i]='NO_MEASUREMENT_OR_DECLARED_BOUND';continue
        r,b=by[i],bounds[i]; ts,tr=Q(r['source_time_s']),Q(r['received_time_s'])
        if not 0<=ts<=tr<=start:raise ValueError('unreceived state')
        v,e,dim=b['center_speed_cap_mps'],b['measurement_radius_m'],b['dimensions_upper_m']
        if not isinstance(b.get('basis'),str) or not b['basis'] or len(dim)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in (v,e,*dim)) or min(v,e)<0 or min(dim)<=0:raise ValueError('bound declaration')
        z=r['actor']['state']
        if r['actor']['id']!=i or len(z)!=7 or any(not math.isfinite(x) for x in z) or min(z[5:])<=0:raise ValueError('state')
        if dim[0]<z[5] or dim[1]<z[6]:raise ValueError('size bound inconsistent with measurement')
        from .interval import square,sqrt
        diagonal=sqrt(sum((square(Interval.point(x)) for x in dim),zero)).hi
        seq=[]; a=start
        while a<end:
            c=min(a+step,end); radius=(_interval(c-ts)*Interval.point(v)+Interval.point(e)).hi
            xy=[Interval((Interval.point(x)-Interval.point(radius)).lo,(Interval.point(x)+Interval.point(radius)).hi) for x in z[:2]]
            seq.append(SweptFootprint(StateBounds(*xy,zero,zero,zero,zero),VehicleGeometry(diagonal,diagonal),a,c,i));a=c
        tubes[i]=seq
    rows=capacity_slabs(tubes,resources,groups,roster,start,end,roster_complete=roster_complete)
    return dict(scope='CONDITIONAL_DECLARED_CENTER_SPEED_AND_ROSTER_NOT_REAL_AUTHORIZATION',missing_bounds=missing,slabs=rows,physical_authorization=False,online_allowed=False)
