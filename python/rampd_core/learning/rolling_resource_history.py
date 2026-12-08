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


class PublicSampledResourceRegistry:
    """Task-bound sampled event memory, with a complete *declared* key roster.

    The caller supplies only contacts known at delivery cutoff; omitted or
    ambiguous contacts become UNKNOWN. A missing sample is never free space.
    This registry is a statistical/task-state feature, not a support filter.
    Integer nominal sample ticks avoid float-clock equality problems.
    """
    def __init__(self, context_id, actor_ids, resource_ids):
        actor_ids=tuple(actor_ids);resource_ids=tuple(resource_ids)
        if (not isinstance(context_id,str) or not context_id or not actor_ids or not resource_ids
            or len(set(actor_ids))!=len(actor_ids) or len(set(resource_ids))!=len(resource_ids)
            or any(not isinstance(v,str) or not v for v in actor_ids+resource_ids)):
            raise ValueError('resource registry roster')
        self.context_id=context_id
        self.keys=frozenset((a,r) for a in actor_ids for r in resource_ids)
        self._last=None;self._states={};self._contacts={};self._checkpoints={}
    def advance(self,tick,contacts):
        if type(tick) is not int or tick<0 or (self._last is not None and tick!=self._last+1):raise ValueError('resource registry clock; submit explicit unknown ticks')
        if not set(contacts)<=self.keys:raise ValueError('resource registry identity')
        for b in contacts.values():_bits(b)
        updated={}
        for a,r in self.keys:
            b=contacts.get((a,r));key=(self.context_id,a,r)
            updated[a,r]=ResourceHistory.start(key,tick,b,step=1) if self._last is None else self._states[a,r].append(key,tick,b)
        self._states=updated;self._last=tick;self._contacts[tick]=dict(contacts);self._checkpoints[tick]=updated
        return self.snapshot()
    def revise_delivered(self, source_tick, contacts, *, delivery_tick):
        """At the CURRENT delivery tick only, incorporate older sampled contacts.
        Caller establishes packet delivery provenance. Prior exported snapshots
        are not retroactively changed. The current contact remains unknown if
        no current measurement exists. This is bounded-episode replay memory.
        """
        if type(source_tick) is not int or type(delivery_tick) is not int or delivery_tick!=self._last or source_tick not in self._contacts or source_tick>=delivery_tick or not set(contacts)<=self.keys:raise ValueError('historical delivery clock/identity')
        old=self._contacts[source_tick];new=dict(old)
        for key,value in contacts.items():
            _bits(value)
            if value is None:continue
            if old.get(key) is not None and old[key]!=value:raise ValueError('conflicting historical contact')
            new[key]=value
        if new==old:return self.snapshot()
        start=min(self._contacts);prior=self._checkpoints.get(source_tick-1);updated={};staged={}
        for t in range(source_tick,self._last+1):
            row=new if t==source_tick else self._contacts[t];updated={}
            for a,r in self.keys:
                key=(self.context_id,a,r);b=row.get((a,r))
                updated[a,r]=ResourceHistory.start(key,t,b,step=1) if t==start else prior[a,r].append(key,t,b)
            staged[t]=updated;prior=updated
        self._contacts[source_tick]=new;self._checkpoints.update(staged);self._states=updated
        return self.snapshot()
    def snapshot(self):
        return dict(context_id=self.context_id,tick=self._last,rows=[self._states[k].public_state() for k in sorted(self._states)],scope='PUBLIC_SAMPLED_MEMORY_NOT_CLEARANCE_OR_ROSTER_PROOF',support_update_allowed=False)


def sampled_reentry_bounds(joint_states,future):
    """For one statistical future bit path, possible re-entry times from public
    past. Includes no-event (0). No current estimated contact is substituted.
    """
    if not joint_states or any(len(v)!=2 or any(type(b) is not bool for b in v) for v in joint_states):raise ValueError('history states')
    h=ResourceHistory(('diagnostic','actor','resource'),Fraction(1),Fraction(0),frozenset(tuple(v) for v in joint_states))
    return h.future_reentry_support(future)


def sampled_reentry_overlap_bits(joint_states,future,ego):
    """Sampled overlap AFTER possible first re-entry; candidate time-sensitive.
    Only for deterministic statistical bit paths, never continuous clearance.
    """
    future=list(future);ego=list(ego)
    if not future or len(future)!=len(ego) or any(type(v) is not bool for v in future+ego):raise ValueError('sampled overlap clock or bits')
    times=sampled_reentry_bounds(joint_states,future)['first_reentry_allowed']
    first=min((j for j in times if j>0),default=len(future)+1)
    upper=[j>=first and a and b for j,(a,b) in enumerate(zip(future,ego),1)]
    return upper
