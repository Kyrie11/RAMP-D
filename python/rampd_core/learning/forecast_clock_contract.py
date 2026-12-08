"""Explicit relative-second scheduling for prediction; not a protocol authority.
Events between samples are retained with exact rational timestamps, never snapped
or silently delayed to the next motion tick. No synthetic future extrapolation.
"""
from fractions import Fraction


def relative_clock(step_s, horizon_s, event_times=()):
    dt,H=Fraction(str(step_s)),Fraction(str(horizon_s))
    if dt<=0 or H<=0 or H%dt:raise ValueError('motion horizon must consist of complete steps')
    knots=[k*dt for k in range(int(H/dt)+1)];events=[Fraction(str(x)) for x in event_times]
    if any(t<0 for t in events):raise ValueError('events before anchor belong to public history')
    active=[(i,t) for i,t in enumerate(events) if t<=H];outside=[i for i,t in enumerate(events) if t>H]
    grid=sorted(set(knots)|{t for _,t in active});return dict(grid_seconds=[str(t) for t in grid],motion_knot=[t in knots for t in grid],events_at=[[i for i,s in active if s==t] for t in grid],after_horizon_event_indices=outside,scope='PREDICTION_SCHEDULING_NOT_RULE_AUTHORITY')
