"""Review-only nominal 10 Hz sampled task. Never resample recorded states.
Clock acceptance is an OFFLINE cohort filter, not a prediction feature.
"""
import math

NOMINAL_DT = .1
STEP_TOL = .005  # explicit pilot policy, not a dataset guarantee
PHASE_TOL = .05
POLICY = 'NOMINAL_10HZ_STEP_5MS_PHASE_50MS_V1'


def near_tick(dt):
    return math.isfinite(dt) and dt > 0 and abs(dt-NOMINAL_DT) <= STEP_TOL


def window_clock(times, k, horizon=30):
    if type(k) is not int or type(horizon) is not int or horizon < 1 or not 0 <= k < len(times):
        raise ValueError('clock query')
    if any(not math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):
        raise ValueError('nonfinite/nonmonotonic source clock')
    if k+horizon >= len(times):
        raise ValueError('fixed horizon required')
    # Old gaps do not invalidate new predictions; truncate historical sampled span.
    start=k
    while start>0 and near_tick(times[start]-times[start-1]):
        start-=1
    future=times[k:k+horizon+1]
    steps=[b-a for a,b in zip(future,future[1:])]
    phase=max(abs(t-future[0]-j*NOMINAL_DT) for j,t in enumerate(future))
    bad=[k+j+1 for j,dt in enumerate(steps) if not near_tick(dt)]
    reason='FUTURE_STEP_OUTSIDE_TOLERANCE' if bad else 'FUTURE_PHASE_OUTSIDE_TOLERANCE' if phase>PHASE_TOL else None
    return dict(policy=POLICY,accepted=reason is None,reason=reason,anchor_index=k,horizon_samples=horizon,
                history_start_index=start,history_clock_truncated=start>0,
                min_dt_s=min(steps),max_dt_s=max(steps),max_phase_error_s=phase,
                actual_horizon_s=future[-1]-future[0],bad_endpoint_indices=bad)


def sampled_condition_span(values):
    """Elapsed nominal time between consecutive known-true samples.
    The first known true sample has age 0 (not 0.1 s). Unknown breaks span.
    This is a sampled proxy, not a proof of continuous satisfaction/awareness.
    """
    n=0;out=[]
    for v in values:
        if v is not None and type(v) is not bool:raise ValueError('tri-state condition')
        n=n+1 if v is True else 0
        out.append(max(0,n-1)*NOMINAL_DT)
    return out
