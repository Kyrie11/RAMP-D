"""Declared ordered transverse resource strips for the existing curve verifier.
All lengths are metres, all windows exact absolute seconds. This is a narrow
CCG-to-tube adapter, not a generic map or continuous scheduling theorem.
"""
from fractions import Fraction as Q
import math


def resource_specs(world, road):
    raw=world.get('resource_windows')
    if raw is None:return None
    if not isinstance(raw,list) or len(raw)<2:raise ValueError('resource roster')
    seen=set();out=[];prev=road[0][0]
    for r in raw:
        key=r['id'];lo,hi=r['x'];a,b=r['open'],r['close']
        if not isinstance(key,str) or not key or key in seen:raise ValueError('resource identity')
        if type(lo) not in (int,float) or type(hi) not in (int,float) or not all(math.isfinite(x) for x in (lo,hi)) or not prev<lo<hi<road[0][1]:raise ValueError('ordered disjoint transverse strips')
        if type(a) not in (str,int) or type(b) not in (str,int):raise ValueError('explicit rational time required')
        a,b=Q(a),Q(b)
        if not 0<=a<b:raise ValueError('absolute window')
        out.append((key,((float(lo),float(hi)),tuple(road[1])),a,b));seen.add(key);prev=hi
    return tuple(out)


def check_roster(worlds,road):
    specs=[resource_specs(w,road) for w in worlds.values()]
    if any(s is not None for s in specs):
        if any(s is None for s in specs):raise ValueError('mixed resource graph scope')
        ref=tuple((i,r) for i,r,a,b in specs[0])
        if any(tuple((i,r) for i,r,a,b in s)!=ref for s in specs):raise ValueError('worlds must share resource geometry and order')
    return specs


def slab_resource_checks(specs,xy,obstacle,a,b):
    from .curved_tail_reference import gap
    out=[]
    for key,r,opening,closing in specs:
        touch=max(gap(x,y) for x,y in zip(xy,r))<=0
        other=max(gap(x,y) for x,y in zip(obstacle,r))<=0
        # AABB overlap is POSSIBLE occupancy, not a proven collision/contact.
        out.append(dict(id=key,possible_occupied=touch,other_possible_occupied=other,
                        window_ok=not touch or opening<=a<=b<=closing,
                        capacity_ok=not touch or not other))
    return out


def possible_intervals(rows):
    """Union of conservative possible-occupancy slabs, not exact entry/exit."""
    by={}
    for row in rows:
        for z in row['resources']:
            intervals=by.setdefault(z['id'],[])
            if not z['possible_occupied']:continue
            a,b=Q(row['start']),Q(row['end'])
            if intervals and a<=Q(intervals[-1][1]):intervals[-1][1]=str(max(Q(intervals[-1][1]),b))
            else:intervals.append([str(a),str(b)])
    return by
