"""Partially observed discrete labels. No physical effectivity or clearance claim."""
from .split_manifest import canonical_digest
import math

def first_sample_support(values):
    """First sampled True in 1..H, bin 0 means no hit in H. A known later hit
    caps the first-hit time; holes before it remain possible. A later False
    cannot exclude earlier unseen hits. All unknown is uninformative.
    """
    if not values or any(v is not None and type(v) is not bool for v in values):raise ValueError('sample evidence')
    H=len(values);first=next((i for i,v in enumerate(values,1) if v is True),None)
    return dict(allowed=[first is None]+[v is not False and (first is None or i<=first) for i,v in enumerate(values,1)],known=any(v is not None for v in values))

def sampled_transitions(values):
    """Adjacent valid sampled changes only; gaps never become transitions.
    Equal endpoints do not prove no intermediate transition."""
    if not values or any(v is not None and type(v) is not bool for v in values):raise ValueError('sample evidence')
    return [None if a is None or b is None else ('ENTER' if b else 'EXIT') if a!=b else 'SAME_SAMPLED_STATE' for a,b in zip(values,values[1:])]

def enrich_geometry(row):
    if row['digest']!=canonical_digest({k:v for k,v in row.items() if k!='digest'}):raise ValueError('source row digest')
    t=row['sample_times'];H=len(t)-1
    if H<1 or any(not math.isfinite(x) for x in t) or any(b<=a for a,b in zip(t,t[1:])):raise ValueError('time')
    ids=[r['actor_id'] for r in row['occupancy']]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate actor')
    actors=[]
    for r in row['occupancy']:
        v=r['sampled_contact']
        if len(v)!=H+1:raise ValueError('sample length')
        actors.append(dict(actor_id=r['actor_id'],sampled_contact=v,sampled_transition=sampled_transitions(v),first_future_contact=first_sample_support(v[1:])))
    # No empty certificate: current-roster-only label, births explicitly absent.
    roster=[True if any(a['sampled_contact'][j] is True for a in actors) else None if not actors or any(a['sampled_contact'][j] is None for a in actors) else False for j in range(H+1)]
    out=dict(source_label_digest=row['digest'],scenario_id=row['scenario_id'],split=row['split'],source_digest=row['source_digest'],static_map_digest=row.get('static_map_digest'),resource_id=row['resource_id'],sample_times=t,actors=actors,current_roster_contact=roster,future_births_unmodelled=row['future_births_unmodelled'],all_traffic_empty_known=False,continuous_clearance_known=False,permission_known=False,training_allowed=False,formal_sc=False)
    out['digest']=canonical_digest(out);return out
