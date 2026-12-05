"""Outer continuous resource evidence, conditional on independently valid tubes.
No inference of between-sample motion, no permit or actuator authorization.
Polygon projection separation is sufficient for ANY polygon, including concave
ones (convex hull may be conservative). Unknown actors never imply clearance.
"""
from fractions import Fraction as Q
import math
from .interval import Interval,square,sqrt
from .model import StateBounds
from .footprint import VehicleGeometry
from .footprint import SweptFootprint


def checked_vertices(vertices):
    pts=tuple(tuple(p) for p in vertices)
    if len(pts)<3 or any(len(p)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in p) for p in pts): raise ValueError('polygon vertices')
    return pts

def polygon_possible(fp, vertices):
    if not isinstance(fp,SweptFootprint): raise ValueError('swept footprint required')
    pts=checked_vertices(vertices)
    axes=[(1.,0.),(0.,1.)]
    for p,q in zip(pts,pts[1:]+pts[:1]):
        n=(float(p[1]-q[1]),float(q[0]-p[0]))
        if n!=(0.,0.) and all(math.isfinite(v) for v in n): axes.append(n)
    mid=fp.state_tube.psi.lo/2+fp.state_tube.psi.hi/2
    axes.extend(((math.cos(mid),math.sin(mid)),(-math.sin(mid),math.cos(mid))))
    for nx,ny in axes:
        v=[Interval.point(nx)*Interval.point(x)+Interval.point(ny)*Interval.point(y) for x,y in pts]
        a=fp.projection((nx,ny)); lo=min(x.lo for x in v); hi=max(x.hi for x in v)
        if a.hi<lo or hi<a.lo: return False
    return True


def capacity_slabs(tubes, resources, groups, roster, start, end, *, roster_complete):
    """Align all tube boundaries; report upper *possible* distinct actor counts.
    tubes: actor -> list[SweptFootprint], each independently certified upstream.
    Missing coverage makes upper unknown (None), even with complete roster.
    Resource groups are declared unit demand, distinct actors, not permission.
    """
    start,end=Q(start),Q(end)
    if end<=start or type(roster_complete)!=bool: raise ValueError('clock/roster contract')
    roster=tuple(roster)
    resources={r:checked_vertices(p) for r,p in resources.items()}
    if any(not isinstance(i,str) or not i for i in (*roster,*resources,*groups)):raise ValueError('identity')
    if len(set(roster))!=len(roster) or not set(tubes)<=set(roster) or not resources: raise ValueError('actor/resource roster')
    for g,rs in groups.items():
        if not rs or len(set(rs))!=len(rs) or not set(rs)<=set(resources) or g in resources: raise ValueError('group roster')
    cuts={start,end}
    for actor,seq in tubes.items():
        last=None
        for fp in seq:
            if not isinstance(fp,SweptFootprint) or fp.vehicle_id!=actor or fp.end_time<=fp.start_time or (last is not None and fp.start_time<last): raise ValueError('tube identity/clock')
            last=fp.end_time
            cuts.update(x for x in (fp.start_time,fp.end_time) if start<x<end)
    cuts=sorted(cuts); rows=[]
    cursor={i:0 for i in roster}; cached={}
    for a,b in zip(cuts,cuts[1:]):
        known={};missing=[]
        for actor in roster:
            seq=tubes.get(actor,()); k=cursor[actor]
            while k<len(seq) and seq[k].end_time<=a:k+=1
            cursor[actor]=k
            if k==len(seq) or not seq[k].start_time<=a<b<=seq[k].end_time:missing.append(actor);continue
            key=(actor,k)
            if key not in cached:cached[key]={r for r,poly in resources.items() if polygon_possible(seq[k],poly)}
            known[actor]=cached[key]
        complete=roster_complete and not missing
        sets={r:sorted(i for i,z in known.items() if r in z) for r in resources}
        sets.update({g:sorted(i for i,z in known.items() if z.intersection(rs)) for g,rs in groups.items()})
        rows.append(dict(start=str(a),end=str(b),missing=missing,possible_actors=sets,upper={r:len(z) if complete else None for r,z in sets.items()},clear={r:complete and not z for r,z in sets.items()}))
    return rows


def arbitrary_attitude_outer(actor, start, end, center_start, center_end, *, speed_cap, error_radius, dimensions_upper):
    """Conditional swept ground enclosure of a 3D rectangular box under any
    attitude. Requires true geometric CENTER speed bound and measurement bound
    across the whole interval; cannot be inferred from two samples. The square
    encloses the projected circumsphere, NOT an exact planar vehicle footprint.
    Use a certified pose tube instead when available.
    """
    a,b=Q(start),Q(end)
    if b<=a or len(center_start)!=2 or len(center_end)!=2 or len(dimensions_upper)!=3 or any(type(v) not in (int,float) or not math.isfinite(v) for v in (*center_start,*center_end,*dimensions_upper,speed_cap,error_radius)) or min(dimensions_upper)<=0 or min(speed_cap,error_radius)<0:raise ValueError('attitude envelope contract')
    duration=b-a
    dt=Interval.from_decimal(str(duration.numerator))/Interval.from_decimal(str(duration.denominator))
    d=(dt*Interval.point(speed_cap)+Interval.point(error_radius)).hi
    xy=[]
    for x,y in zip(center_start,center_end):
        lo=max((Interval.point(x)-Interval.point(d)).lo,(Interval.point(y)-Interval.point(d)).lo)
        hi=min((Interval.point(x)+Interval.point(d)).hi,(Interval.point(y)+Interval.point(d)).hi)
        if lo>hi:raise ValueError('declared speed/error inconsistent with endpoints')
        xy.append(Interval(lo,hi))
    diagonal=sqrt(sum((square(Interval.point(x)) for x in dimensions_upper),Interval.point(0.))).hi
    zero=Interval.point(0.)
    return SweptFootprint(StateBounds(*xy,zero,zero,zero,zero),VehicleGeometry(diagonal,diagonal),a,b,actor)
