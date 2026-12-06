"""Diagnostic reference checks only, not physical authorization.
The observed velocity difference quotient is an average, never a measured
instantaneous acceleration or a legitimate next six-state initial condition.
"""
from fractions import Fraction as Q
import math

def sample_conformance(cert,projected,yaw,sample,clock_ok):
    if len(projected)!=6 or any(not math.isfinite(x) for x in [*projected,yaw]) or type(sample)!=int or not 1<=sample<=10 or type(clock_ok)!=bool:raise ValueError('measurement contract')
    t=Q(sample,10);left=t-Q(1,10)
    def times(seg):return tuple(Q(*map(int,seg[k])) for k in ('start_time_exact','end_time_exact'))
    knots=[s for s in cert['segments'] if times(s)[0]<=t<=times(s)[1]]
    intervals=[s for s in cert['segments'] if times(s)[0]<t and times(s)[1]>left]
    if not knots or not intervals:raise ValueError('uncovered measurement')
    # Conservative average derivative bound. A weighted integral of each slab
    # could tighten it, but this hull already has the correct semantics.
    from .interval import Interval
    ds=[Interval(*s['tube'][4])+Interval(*cert['derivative_disturbance'][3]) for s in intervals];lo,hi=min(d.lo for d in ds),max(d.hi for d in ds)
    axes={str(i):max(max(s['tube'][i][0]-projected[i],projected[i]-s['tube'][i][1],0.) for s in knots) for i in (0,1,3)}
    av=max(lo-projected[4],projected[4]-hi,0.);obs=not any(axes.values());ok=obs and av==0 and abs(yaw)<=.1 and clock_ok
    return dict(observed_axes_violations=axes,average_acceleration_outer=[lo,hi],average_acceleration_violation=av,observed_axes_inside=obs,diagnostic_pass=ok,instantaneous_acceleration_verified=False,physical_authorization=False)

def startup_diagnostics(snapshots):
    r=[s.get('control_readback') for s in snapshots];r=[x for x in r if x is not None]
    return dict(readbacks=len(r),neutral_readbacks=sum(x.get('gear')==0 for x in r),forward_gear_readbacks=sum(x.get('gear',0)>0 for x in r),peak_throttle=max((x['throttle'] for x in r),default=None),peak_brake=max((x['brake'] for x in r),default=None),scope='CONTROL_READBACK_NOT_PROOF_OF_TRANSMISSION_CAUSE')
