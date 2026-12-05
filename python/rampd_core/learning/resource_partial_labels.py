"""Exact sampled transition support with missing bits; NOT continuous clearance."""
import math

def transition_support(bits,kind):
    if kind not in ('enter','release') or len(bits)<2 or any(b is not None and type(b)!=bool for b in bits):raise ValueError('sampled bits')
    choices=lambda b:(False,True) if b is None else (b,)
    # A state consists of the previous sampled occupancy and first event bin.
    states={(b,0) for b in choices(bits[0])}
    for j,b in enumerate(bits[1:],1):
        nxt=set()
        for a,k in states:
            for c in choices(b):
                event=(not a and c) if kind=='enter' else (a and not c)
                nxt.add((c,k or (j if event else 0)))
        states=nxt
    return sorted({k for _,k in states})

def cdf_brier_bounds(cdf,allowed):
    H=len(cdf)
    if H<1 or not allowed or any(type(j)!=int or not 0<=j<=H for j in allowed) or any(not math.isfinite(p) or not 0<=p<=1+1e-8 for p in cdf) or any(a>b+1e-8 for a,b in zip(cdf,cdf[1:])):raise ValueError('CDF or support')
    # A whole admissible first-event time generates a complete CDF; don't
    # optimize each time independently, which can allow inconsistent truths.
    v=[math.fsum((p-int(0<k<=j))**2 for j,p in enumerate(cdf,1))/H for k in allowed]
    return [min(v),max(v)]


def joint_capacity_bounds(contacts,demands,capacity,weights,residual,*,roster_complete,horizon=None):
    """One resource or declared conflict group; contacts[actor][world][tick].
    Each actor counted once. For a conflict group caller first ORs contact
    across member resources per actor. None is unknown contact, not False.
    Incomplete actor roster has no certified free-capacity upper demand bound.
    """
    if type(roster_complete)!=bool or type(capacity)!=int or capacity<0 or set(contacts)!=set(demands) or any(type(v)!=int or v<=0 for v in demands.values()):raise ValueError('capacity roster')
    W=len(weights);first=next(iter(contacts.values()),None)
    if W<1 or (first is not None and not first):raise ValueError('contact roster')
    H=len(first[0]) if first is not None else horizon
    if type(H)!=int or H<1 or (horizon is not None and horizon!=H):raise ValueError('explicit clock for empty roster')
    w=[float(p) for p in weights]
    if W<1 or H<1 or any(not math.isfinite(p) or p<0 for p in w) or not math.isfinite(residual) or residual<0 or abs(math.fsum(w)+residual-1)>2e-6:raise ValueError('capacity mass')
    if any(len(seq)!=W or any(len(row)!=H or any(b is not None and type(b)!=bool for b in row) for row in seq) for seq in contacts.values()):raise ValueError('contact roster')
    bounds=[];lo_event=[];hi_event=[];per_world=[]
    for k in range(W):
        a=[]
        for j in range(H):
            lo=sum(demands[i] for i in contacts if contacts[i][k][j] is True);hi=sum(demands[i] for i in contacts if contacts[i][k][j] is not False) if roster_complete else None
            a.append([lo,hi])
        per_world.append(a);lo_event.append(any(lo>capacity for lo,hi in a));hi_event.append(any(hi is None or hi>capacity for lo,hi in a))
    for j in range(H):
        bounds.append([min(1.,math.fsum(p for p,a in zip(w,per_world) if a[j][0]>capacity)),min(1.,residual+math.fsum(p for p,a in zip(w,per_world) if a[j][1] is None or a[j][1]>capacity))])
    return dict(demand_bounds=per_world,excess_probability_bounds=bounds,any_excess_probability_bounds=[min(1.,math.fsum(p for p,b in zip(w,lo_event) if b)),min(1.,residual+math.fsum(p for p,b in zip(w,hi_event) if b))],scope='FINITE_SAMPLED_PROPOSAL_NOT_CONTINUOUS_CAPACITY_CERTIFICATE')


def union_contacts(member_contacts):
    """Tri-state OR for the same actor across member resources."""
    if not member_contacts or not member_contacts[0]:raise ValueError('group members')
    shape=(len(member_contacts[0]),len(member_contacts[0][0]))
    if min(shape)<1 or any(len(x)!=shape[0] or any(len(row)!=shape[1] or any(b is not None and type(b)!=bool for b in row) for row in x) for x in member_contacts):raise ValueError('member roster')
    return [[True if any(x[w][j] is True for x in member_contacts) else None if any(x[w][j] is None for x in member_contacts) else False for j in range(shape[1])] for w in range(shape[0])]


def paired_cdf_bounds(before,after,allowed):
    """Difference on the SAME admissible event time, not independent extrema."""
    if len(before)!=len(after):raise ValueError('paired clock')
    cdf_brier_bounds(before,allowed);cdf_brier_bounds(after,allowed)
    H=len(before)
    values=[math.fsum((q-p)*(q+p-2*int(0<k<=j)) for j,(p,q) in enumerate(zip(before,after),1))/H for k in allowed]
    return [min(values),max(values)]


def sampled_exit_receipt(bits):
    """First exit differs from a clear suffix; sampled evidence only.
    A last-known empty sample alone cannot certify continued clearance.
    """
    if len(bits)<2 or any(b is not None and type(b)!=bool for b in bits):raise ValueError('sampled bits')
    first=transition_support(bits,'release')
    # Dynamic state: previous bit, last exit, final bit. Exact possible last
    # exit bins conditioned on a final clear bit; no exit is bin 0.
    options=lambda b:(False,True) if b is None else (b,)
    states={(b,0) for b in options(bits[0])}
    for j,b in enumerate(bits[1:],1):
        states={(c,j if a and not c else k) for a,k in states for c in options(b)}
    return dict(first_exit_allowed=first,last_exit_if_end_clear=sorted({k for b,k in states if not b}),end_occupied_allowed=sorted({b for b,k in states}),scope='SAMPLED_ONLY_NOT_FUTURE_CLEARANCE')
