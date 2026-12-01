"""Three-valued sampled/continuous resource evidence; never self-certifies.
Only independent roster, sweep, permission and feasibility witnesses can
establish the corresponding inputs. None denotes unknown, not false.
Exclusive capacity-one use only; other capacities require conflict rules.
"""
from fractions import Fraction as Q

def _tri(x):
    if x is not None and type(x) is not bool:raise ValueError('tri-state evidence')
    return x

def sample_occupied(contacts,*,roster_complete):
    if type(roster_complete) is not bool:raise ValueError('roster evidence')
    v=[_tri(x) for x in contacts.values()]
    if any(x is True for x in v):return True
    return False if roster_complete and all(x is False for x in v) else None

def _q(v):
    if isinstance(v,(float,bool)):raise ValueError('exact span clock required')
    return Q(v)

def swept_clear(spans,start,end,*,roster_complete):
    """spans[id]=None if sweep unknown, [] if proven no contact over the whole
    queried slab, otherwise complete closed contact spans. Touching counts.
    Caller MUST establish span completeness for this queried time interval.
    """
    a,b=map(_q,(start,end))
    if a>=b or type(roster_complete) is not bool:raise ValueError('slab/roster')
    unknown=not roster_complete;touch=False
    for v in spans.values():
        if v is None:unknown=True;continue
        for x,y in v:
            x,y=map(_q,(x,y))
            if x>y:raise ValueError('reversed contact span')
            touch |= x<=b and y>=a
    return False if touch else None if unknown else True

def candidate_availability(*,competing_clear,permission,continuous_candidate_safe,task_tail):
    """For a specified candidate in exclusive resource domain, not global
    task feasibility or mere green signal. False refutes this candidate only.
    """
    x=list(map(_tri,(competing_clear,permission,continuous_candidate_safe,task_tail)))
    return False if any(v is False for v in x) else True if all(v is True for v in x) else None
