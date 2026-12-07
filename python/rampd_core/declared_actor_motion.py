"""Bounded piecewise translation of a fixed outer box; NOT vehicle prediction.
All segment clocks absolute, displacement accumulated with outward intervals.
The initial rectangle must cover all orientations admitted by the scenario.
"""
from fractions import Fraction as Q
from .interval import Interval
from .curved_branch_reference import obstacle_box,_time_interval
import math


def validate_actor_motion(ob,horizon):
    obstacle_box(ob,Q(0),Q(horizon))
    if 'motion_segments' not in ob:return
    if 'obstacle_velocity' in ob:raise ValueError('ambiguous motion contract')
    prev=Q(0)
    for s in ob['motion_segments']:
        a,b=Q(s['start']),Q(s['end']);v=s['velocity']
        if a!=prev or b<=a or len(v)!=2 or any(len(x)!=2 or not all(math.isfinite(z) for z in x) or x[0]>x[1] for x in v):raise ValueError('piecewise motion clock/velocity')
        prev=b
    if prev!=Q(horizon):raise ValueError('piecewise motion must cover horizon')


def actor_outer(ob,a,b):
    if 'motion_segments' not in ob:return obstacle_box(ob,a,b)
    a,b=Q(a),Q(b)
    if not 0<=a<=b<=Q(ob['motion_segments'][-1]['end']):raise ValueError('actor query clock')
    displacement=[Interval.point(0.),Interval.point(0.)];out=[]
    for s in ob['motion_segments']:
        start,end=Q(s['start']),Q(s['end']);vel=[Interval(*v) for v in s['velocity']]
        lo,hi=max(start,a),min(end,b)
        if lo<=hi:
            dt=_time_interval(lo-start,hi-start)
            out.append(tuple(((Interval.point(r[0])+d+v*dt).lo,(Interval.point(r[1])+d+v*dt).hi) for r,d,v in zip(ob['obstacle'],displacement,vel)))
        displacement=[d+v*_time_interval(end-start,end-start) for d,v in zip(displacement,vel)]
        if end>=b:break
    if not out:raise ValueError('missing actor coverage')
    return tuple((min(x[i][0] for x in out),max(x[i][1] for x in out)) for i in range(2))
