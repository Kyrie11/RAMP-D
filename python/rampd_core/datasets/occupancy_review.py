"""Sampled resource occupancy bounds: no continuous or permission claim."""

def sampled_count_bounds(contacts, *, roster_complete=False, demand=None):
    """contacts: actor -> list[True/False/None]. Count per simultaneous sample,
    not union across time. Unknown actors prevent a global upper bound unless
    roster completeness independently established. Static polygons separate.
    """
    if type(roster_complete) is not bool or not contacts:raise ValueError('roster')
    n={len(v) for v in contacts.values()}
    if len(n)!=1 or not next(iter(n)):raise ValueError('clock')
    if demand is None:demand={a:1 for a in contacts}
    if set(demand)!=set(contacts) or any(type(v) is not int or v<1 for v in demand.values()):raise ValueError('demand roster')
    out=[]
    for j in range(next(iter(n))):
        if any(v[j] is not None and type(v[j]) is not bool for v in contacts.values()):raise ValueError('tri-state contact')
        lo=sum(demand[a] for a,v in contacts.items() if v[j] is True);hi=lo+sum(demand[a] for a,v in contacts.items() if v[j] is None)
        out.append(dict(lower=lo,current_roster_upper=hi,all_actor_upper=hi if roster_complete else None))
    return dict(samples=out,continuous_clearance_known=False,permission_known=False,formal_sc=False)
