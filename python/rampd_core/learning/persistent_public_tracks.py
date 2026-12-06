"""Long-lived public measurement memory, separate from statistical encoder.
A reachable position bound is conditional on an externally justified speed cap;
without one, preserve identity and return an unbounded/unknown region.
"""
import math
from copy import deepcopy

class PublicTrackRegistry:
    def __init__(self): self._latest={};self._cutoff=None
    def update(self, packets, cutoff):
        if type(cutoff) not in (int,float) or not math.isfinite(cutoff) or (self._cutoff is not None and cutoff<self._cutoff):raise ValueError('public clock')
        latest=deepcopy(self._latest)
        for p in packets:
            if set(p)!={'source_time_s','received_time_s','actor','channel'} or p['channel'] not in ('TRACK_MEASUREMENT','EGO_LOCALIZATION','DECLARED_VISIBILITY'):raise ValueError('packet contract')
            s,r=p['source_time_s'],p['received_time_s'];a=p['actor']
            if any(type(t) not in (int,float) or not math.isfinite(t) for t in (s,r)) or r<s:raise ValueError('packet clock')
            if r>cutoff:continue
            z=a['state'];i=a['id']
            if not isinstance(i,str) or not i or len(z)!=7 or any(type(v) not in (float,int) or not math.isfinite(v) for v in z) or min(z[5:])<=0:raise ValueError('actor state')
            old=latest.get(i)
            if old and (old['actor']['category']!=a['category'] or (s==old['source_time_s'] and old['actor']!=a)):raise ValueError('actor identity/measurement conflict')
            if old is None or s>old['source_time_s']:latest[i]=deepcopy(p)
        self._latest=latest;self._cutoff=cutoff
    def snapshot(self, caps=None, measurement_radius_m=None):
        caps=caps or {};radius=measurement_radius_m or {};out=[]
        for i,p in sorted(self._latest.items()):
            s=p['source_time_s'];age=self._cutoff-s;z=p['actor']['state'];bound=None
            if i in caps and i in radius:
                v,e=caps[i],radius[i]
                if any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in (v,e)):raise ValueError('declared bounds')
                from ..interval import Interval
                # outward arithmetic, no inferred speed bound or zero noise
                dt=Interval.point(self._cutoff)-Interval.point(s);d=(dt*Interval.point(v)+Interval.point(e)).hi
                bound=[[ (Interval.point(x)-Interval.point(d)).lo,(Interval.point(x)+Interval.point(d)).hi] for x in z[:2]]
            out.append(dict(snapshot_cutoff_s=self._cutoff,id=i,actor=deepcopy(p['actor']),source_time_s=s,received_time_s=p['received_time_s'],age_s=age,observed_at_cutoff=age==0,position_outer=bound,scope='CONDITIONAL_ON_DECLARED_MEASUREMENT_AND_SPEED_BOUNDS' if bound else 'UNKNOWN_UNBOUNDED_POSITION'))
        return out
