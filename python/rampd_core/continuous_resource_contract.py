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


def possible_intervals(rows, *, expected_start=None, expected_end=None, expected_resources=None):
    """Union of conservative possible-occupancy slabs, not exact entry/exit."""
    rows=sorted(rows,key=lambda r:Q(r['start']))
    if not rows:raise ValueError('empty swept slab evidence')
    if expected_start is not None and Q(rows[0]['start'])!=Q(expected_start):raise ValueError('missing initial slab')
    if expected_end is not None and Q(rows[-1]['end'])!=Q(expected_end):raise ValueError('missing terminal slab')
    required=None if expected_resources is None else tuple(expected_resources)
    if required is not None and (not required or len(set(required))!=len(required)):raise ValueError('invalid expected resource roster')
    by={};roster=None;last=None
    for row in rows:
        a,b=Q(row['start']),Q(row['end'])
        if a<0 or b<=a or (last is not None and a!=last):raise ValueError('invalid or incomplete swept slab clock')
        last=b
        seen=set()
        for z in row['resources']:
            key=z['id']
            if not isinstance(key,str) or not key or key in seen or type(z['possible_occupied'])!=bool:raise ValueError('invalid slab resource roster')
            seen.add(key);intervals=by.setdefault(key,[])
            if z['possible_occupied']:intervals.append((a,b))
        if not seen or (required is not None and seen!=set(required)):raise ValueError('missing expected resource')
        if roster is None:roster=seen
        elif roster!=seen:raise ValueError('incomplete slab resource roster')
    out={}
    for key,intervals in by.items():
        merged=[]
        for a,b in sorted(intervals):
            if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
            else:merged.append([a,b])
        out[key]=[[str(a),str(b)] for a,b in merged]
    return out
