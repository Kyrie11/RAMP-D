"""Risk windows from explicit, sampled conditions; no inferred eligibility or intent.
For interval k, condition uses ONLY the start knot; event uses end observation.
Unknown motion/condition is not a negative. Interruptions are competing ends,
not independent censoring. Left-truncated onsets do not define elapsed age.
"""
import math


def risk_windows(times, condition, event, *, previous_condition=None):
    n=len(condition)
    if n<1 or len(event)!=n or len(times)!=n+1 or any(not math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):
        raise ValueError('risk clock')
    if any(x is not None and type(x) is not bool for x in (*condition,*event,previous_condition)):
        raise ValueError('tri-state risk evidence')
    result=[];active=None;prev=previous_condition;hit=False
    def finish(reason):
        nonlocal active
        if active is not None and active['outcomes']:
            active['termination']=reason;active['end_time_s']=times[active['risk_ticks'][-1]+1];result.append(active)
        active=None
    for k,(c,e) in enumerate(zip(condition,event)):
        if c is not True:
            finish('ELIGIBILITY_INTERRUPTED' if c is False else 'ELIGIBILITY_UNKNOWN');hit=False;prev=c;continue
        if hit:
            # Don't repeat first-event supervision while the risk condition
            # remains true; caller must define an observed new onset.
            prev=c;continue
        if e is None:
            finish('MOTION_UNKNOWN');prev=None;continue
        if active is None:
            active=dict(onset_tick=k,onset_known=prev is False,onset_time_s=times[k] if prev is False else None,risk_ticks=[],outcomes=[],first_event_end_tick=None)
        active['risk_ticks'].append(k);active['outcomes'].append(int(e))
        if e:
            active['first_event_end_tick']=k+1;finish('MOVE_OBSERVED');hit=True
        prev=c
    finish('HORIZON_END')
    return result


def summarize_windows(rows):
    from collections import Counter
    c=Counter()
    for x in rows:
        c['episodes']+=1;c[x['termination']]+=1;c['onset_known']+=x['onset_known'];c['left_truncated']+=not x['onset_known'];c['risk_steps']+=len(x['outcomes']);c['longer_than_10_ticks']+=len(x['outcomes'])>10
    return dict(c)
