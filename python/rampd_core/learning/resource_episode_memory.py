"""Causal sampled resource history; no continuous or permission inference.
Carry previous sampled occupancy and any prior exit across rolling windows.
Unknown bits retain all compatible states; a future predicted path is never
inserted into observed memory. State is scoped to an actor/resource identity.
"""
import math

def _choices(x):
    if x is None:return (False,True)
    if type(x) is not bool:raise ValueError('tri-state occupancy')
    return (x,)

class ResourceEpisodeMemory:
    def __init__(self):self._states={};self._clock={}
    def update(self,key,tick,bit):
        if not isinstance(key,tuple) or len(key)!=2 or not all(isinstance(x,str) and x for x in key) or type(tick)!=int:raise ValueError('resource identity/clock')
        opts=_choices(bit);last=self._clock.get(key)
        if last is not None and tick!=last+1:raise ValueError('missing ticks require explicit UNKNOWN')
        self._states[key]={(b,False) for b in opts} if last is None else {(b,ex or (a and not b)) for a,ex in self._states[key] for b in opts}
        self._clock[key]=tick
    def states(self,key):return frozenset(self._states[key])
    def forecast(self,key,bits):
        """Possible first re-entry strictly AFTER anchor; bin 0 = none through H.
        Jointly condition on the same past state and future anchor. No change
        to public memory and no reuse of a predicted future as measurement.
        """
        if len(bits)<2:raise ValueError('forecast length')
        states={(a,e,0) for a,e in self.states(key) if a in _choices(bits[0])}
        if not states:raise ValueError('forecast anchor inconsistent with public evidence')
        for j,b in enumerate(bits[1:],1):
            states={(c,e or (a and not c),k or (j if e and not a and c else 0)) for a,e,k in states for c in _choices(b)}
        return sorted({k for _,_,k in states})

def reentry_mass_bounds(memory,key,paths,weights,unknown_mass=0.):
    if len(paths)!=len(weights) or not paths or any(len(p)!=len(paths[0]) for p in paths) or any(not math.isfinite(w) or w<0 for w in [*weights,unknown_mass]) or abs(math.fsum(weights)+unknown_mass-1)>1e-6:raise ValueError('world mass/shape')
    supports=[memory.forecast(key,p) for p in paths]
    return [min(1.,math.fsum(w for w,s in zip(weights,supports) if 0 not in s)),min(1.,unknown_mass+math.fsum(w for w,s in zip(weights,supports) if any(s)))]
