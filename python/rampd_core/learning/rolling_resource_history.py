"""Prefix-only sampled occupancy memory. Not a continuous-clearance certificate.

Maintain possible (last sampled contact, exit already occurred) states. Unknown
samples branch both ways. A future reentry target counts entries AFTER cutoff
following any earlier exit, including exits before cutoff. No future information
is stored in the online memory. Clock gaps require explicit unknown samples.
"""
from dataclasses import dataclass
from fractions import Fraction


def _bits(bit):
    if bit is None: return (False, True)
    if type(bit) is not bool: raise ValueError('tri-state contact')
    return (bit,)


def _time(t):
    if isinstance(t, bool): raise ValueError('clock')
    return Fraction(str(t))


@dataclass(frozen=True)
class ResourceHistory:
    """One actor/resource/context key on a declared uniform nominal clock."""
    key: tuple
    step: Fraction
    time: Fraction
    states: frozenset

    @classmethod
    def start(cls, key, time, contact, *, step='0.1'):
        key=tuple(key); step=_time(step); time=_time(time)
        if len(key)!=3 or any(not isinstance(k,str) or not k for k in key) or step<=0: raise ValueError('history binding')
        return cls(key,step,time,frozenset((b,False) for b in _bits(contact)))

    def append(self, key, time, contact):
        if tuple(key)!=self.key or _time(time)!=self.time+self.step: raise ValueError('history identity or clock gap')
        states=frozenset((b,e or (a and not b)) for a,e in self.states for b in _bits(contact))
        return ResourceHistory(self.key,self.step,_time(time),states)

    def public_state(self):
        return dict(key=list(self.key),cutoff=str(self.time),contact_allowed=sorted({a for a,_ in self.states}),past_exit_allowed=sorted({e for _,e in self.states}),joint_states=sorted(self.states),scope='SAMPLED_HISTORY_NOT_CLEARANCE')

    def future_reentry_support(self, future):
        """OFFLINE label: at least one future sampled entry after an earlier exit.
        A zero bin is only no event within this horizon, never never-return.
        """
        future=list(future)
        if not future: raise ValueError('empty future horizon')
        states={(a,e,0) for a,e in self.states}
        for j,bit in enumerate(future,1):
            states={(b,e or (a and not b),k or (j if e and not a and b else 0)) for a,e,k in states for b in _bits(bit)}
        allowed=sorted({k for _,_,k in states})
        return dict(first_reentry_allowed=allowed,reentry_allowed=sorted({k>0 for k in allowed}),horizon_steps=len(future),scope='OFFLINE_SAMPLED_CONDITIONAL_REENTRY_NOT_CONTINUOUS')
