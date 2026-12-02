"""Phase7BC response evidence contract. Logged actor states are factual proxies,
not verified ego perception. Future labels are never accepted as online input.
First sampled displacement crossing is not instantaneous driver reaction time.
"""
import math
from .split_manifest import canonical_digest
from .derived_supervision import raw_queue_context_rows
from .sampled_label_contract import first_sample_support

SCHEMA='rampd.response_evidence.v2'

def _speed(s):
    return math.hypot(s['vx'],s['vy']) if s.get('valid') is True and all(s.get(z) is not None and math.isfinite(s[z]) for z in ('vx','vy')) else None

def history_features(states,times,k,*,history_start=0):
    """Contiguous valid *past* low-speed sampled span, left-censored if
    the prior transition was not observed. Not a continuous rest proof.
    Invalid samples never mean stationary. No future state is examined."""
    if not 0<=history_start<=k<len(states) or len(states)!=len(times) or any(not math.isfinite(t) for t in times[:k+1]) or any(b<=a for a,b in zip(times[:k],times[1:k+1])):raise ValueError('history clock')
    v=_speed(states[k]);j=k
    if v is None:return dict(speed_mps=None,stationary_age_lower_s=None,age_left_censored=True,accel_proxy_mps2=None,history_motion_m=None)
    censored=False
    if v<.3:
        while j>history_start:
            u=_speed(states[j-1])
            if u is None:censored=True;break
            if u>=.3:break
            j-=1
        censored=censored or j==history_start
    p=max(history_start,k-5);a=_speed(states[p]);dt=times[k]-times[p]
    xy=lambda s: s.get('valid') is True and all(s.get(z) is not None and math.isfinite(s[z]) for z in ('x','y'))
    return dict(speed_mps=v,stationary_age_lower_s=times[k]-times[j],age_left_censored=censored,accel_proxy_mps2=(v-a)/dt if a is not None and dt>0 else None,history_motion_m=math.hypot(states[k]['x']-states[p]['x'],states[k]['y']-states[p]['y']) if dt>0 and xy(states[k]) and xy(states[p]) else None)

def projected_gap(follower,leader):
    """Signed longitudinal separation of oriented rectangle projections.
    Negative may mean overlapping projections, not necessarily collision.
    Not a curvilinear gap or a proof of same-lane membership."""
    for s in (follower,leader):
        if not all(s.get(z) is not None and math.isfinite(s[z]) for z in ('x','y','heading','length','width')) or min(s['length'],s['width'])<=0: return None
    a=follower['heading'];d=leader['heading']-a
    return ((leader['x']-follower['x'])*math.cos(a)+(leader['y']-follower['y'])*math.sin(a)-follower['length']/2-(leader['length']*abs(math.cos(d))+leader['width']*abs(math.sin(d)))/2)

def response_rows(record,horizon=30,*,history_start=0):
    scene=record['scene'];m=scene['manifest'];k=m['current_time_index'];times=m['timestamps'];tracks={str(t['track_id']):t['states'] for t in scene['tracks']}
    signals={}
    for sig in scene['map_context'].get('signals',[]):
        j=sig['timestep'];lane=str(sig['lane_id'])
        if k<=j<=k+horizon:signals.setdefault(lane,{})[j]=sig['state']
    for row in raw_queue_context_rows(record,horizon=horizon,include_close=True):
        actor=tracks[row['actor_id']];leaders=[]
        for q in row['leader_candidates']:
            st=tracks[q['actor_id']];leaders.append(dict(q,projected_gap_m=projected_gap(actor[k],st[k]),history=history_features(st,times,k,history_start=history_start)))
        # No recorded dynamic signal here. It is only available in the offline
        # reference below. Lane candidates are hypotheses, never hard truth.
        inputs=dict(history=history_features(actor,times,k,history_start=history_start),lane_hypotheses=row['lane_hypotheses'],lane_candidates_truncated=row['lane_candidates_truncated'],leader_candidates=leaders,leader_candidates_truncated=row['leader_candidates_truncated'])
        H=len(row['sample_times'])-1;targets=dict(row['targets']);targets['leader_gap_opening']=[];targets['signal_go_proxy']=[]
        for q in leaders:
            st=tracks[q['actor_id']];base=q['projected_gap_m'];values=[]
            for x in st[k+1:k+H+1]:
                gap=projected_gap(actor[k],x) if x.get('valid') is True else None
                values.append(None if gap is None or base is None else gap-base>=.5)
            targets['leader_gap_opening'].append(dict(actor_id=q['actor_id'],delta_threshold_m=.5,first_sampled_gap_opening=first_sample_support(values)))
        for q in row['recorded_signal_hypotheses']:
            if q['current_recorded_state'] not in ('LANE_STATE_STOP','LANE_STATE_ARROW_STOP'):continue
            d=signals[q['lane_id']];values=[None if j not in d or 'UNKNOWN' in d[j] else d[j] in ('LANE_STATE_GO','LANE_STATE_ARROW_GO') for j in range(k+1,k+H+1)]
            targets['signal_go_proxy'].append(dict(lane_id=q['lane_id'],first_sampled_go=first_sample_support(values)))
        out=dict(schema=SCHEMA,original_cutoff=record.get('response_original_cutoff',times[k]),replay_cutoff_index=k,scenario_id=row['scenario_id'],source_digest=row['source_digest'],static_map_digest=row['static_map_digest'],split=row['split'],actor_id=row['actor_id'],cutoff=row['cutoff'],sample_times=row['sample_times'],inputs=inputs,offline_reference=dict(recorded_signal_hypotheses=row['recorded_signal_hypotheses'],targets=targets),parent_digest=row['digest'],scope='LOGGED_FACTUAL_REVIEW_NOT_VERIFIED_EGO_PERCEPTION',training_allowed=False,formal_sc=False)
        out['digest']=canonical_digest(out);yield out

def support_outcome(s):
    """Return known binary horizon outcome, or None for ambiguous censoring."""
    a=s['allowed']
    if len(a)<2 or any(type(v) is not bool for v in a) or not any(a):raise ValueError('invalid first-sample support')
    if type(s.get('known')) is not bool:raise ValueError('known mask')
    if not s['known'] and not all(a):raise ValueError('unknown support narrowed')
    return 0 if a[0] and sum(a)==1 else 1 if not a[0] else None

def event_before(s,j):
    """Tri-state whether crossing is known at/before tick j, from support.
    Only for OFFLINE oracle diagnostics or independently proposed world paths.
    Never use logged future target support at an online decision cutoff."""
    support_outcome(s);a=s['allowed']
    if type(j) is not int or not 0<=j<len(a):raise ValueError('sample tick')
    before=any(a[1:j+1]);after=a[0] or any(a[j+1:]);return None if before and after else int(before)


def replay_cutoffs(record, *, stride=None, horizon=30):
    """Offline rolling decision anchors in the SAME record/split.
    Logged states before the new anchor are historical proxies only; no claim
    that an actual ego sensor observed them. No overlapping-window split.
    """
    scene=record['scene'];m=scene['manifest'];k=m['current_time_index'];times=m['timestamps']
    if type(horizon) is not int or horizon<1 or stride is not None and (type(stride) is not int or stride<1):raise ValueError('replay clock')
    last=len(times)-1-horizon
    anchors=[k] if stride is None and k<=last else range(k,last+1,stride) if stride is not None else []
    for j in anchors:
        yield dict(record,response_original_cutoff=times[k],scene=dict(scene,manifest=dict(m,current_time_index=j)))
