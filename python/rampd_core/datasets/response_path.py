"""V3 sampled response evidence. Raw logged paths are review-only, not ego perception.
Condition channels are reversible and use a frozen follower reference: never the
realized future follower state. A first displacement hit is not driver intent.
"""
import math
from fractions import Fraction
from .response_evidence import response_rows, projected_gap, history_features
from .sampled_label_contract import first_sample_support
from .split_manifest import canonical_digest
from .response_clock import window_clock

SCHEMA='rampd.response_path.v3'
GO={'LANE_STATE_GO','LANE_STATE_ARROW_GO'}
STOP={'LANE_STATE_STOP','LANE_STATE_ARROW_STOP'}

def good(s, fields):
    return s.get('valid') is True and all(type(s.get(f)) in (int,float) and math.isfinite(s[f]) for f in fields)

def condition_sample(reference, leader, base):
    """Frozen-anchor projected clearance proxy; not a same-lane proof."""
    if not good(reference,('x','y','heading','length','width')) or not good(leader,('x','y','heading','length','width')):return None
    if min(reference['length'],reference['width'],leader['length'],leader['width'])<=0:return None
    h=reference['heading'];d=leader['heading']-h;dx=leader['x']-reference['x'];dy=leader['y']-reference['y']
    along=dx*math.cos(h)+dy*math.sin(h);lat=-dx*math.sin(h)+dy*math.cos(h)
    width=(leader['width']*abs(math.cos(d))+leader['length']*abs(math.sin(d)))/2
    gap=projected_gap(reference,leader)
    overlap=abs(lat)<=reference['width']/2+width
    related=along>0 and overlap and math.cos(d)>=math.cos(math.radians(25))
    v=leader['vx']*math.cos(h)+leader['vy']*math.sin(h) if good(leader,('vx','vy')) else None
    # False when a related leader has NOT opened the gap. Leaving the axis
    # is a separate fact, not a fabricated clearance or block.
    return dict(gap_m=gap,opening_m=None if base is None else gap-base,related=related,
                longitudinal_speed_mps=v,opening_proxy=None if not related or base is None else gap-base>=.5)

def signal_sample(state):
    return True if state in GO else False if state in STOP else None

def condition_age(values):
    """Count contiguous known-true samples; unknown resets the lower count.
    Zero is not evidence of a physical block; mask the current unknown separately."""
    age=0;out=[]
    for v in values:
        if v is not None and type(v) is not bool:raise ValueError('tri-state condition')
        age=age+1 if v is True else 0;out.append(age)
    return out

def rows_v3(record,horizon=30):
    scene=record['scene'];m=scene['manifest'];k=m['current_time_index'];times=m['timestamps']
    clock=window_clock(times,k,horizon)
    if not clock['accepted']:raise ValueError(clock['reason'])
    tracks={str(t['track_id']):t['states'] for t in scene['tracks']}
    signals={}
    for s in scene['map_context'].get('signals',[]):
        if k<=s['timestep']<=k+horizon:
            key=(str(s['lane_id']),s['timestep']);val=s['state']
            if key in signals and signals[key]!=val:raise ValueError('conflicting signals')
            signals[key]=val
    for v2 in response_rows(record,horizon,history_start=clock['history_start_index']):
        actor=tracks[v2['actor_id']];reference=actor[k];inputs=dict(v2['inputs'],leader_candidates=[dict(q) for q in v2['inputs']['leader_candidates']]);ref=v2['offline_reference']
        paths=[]
        for q in inputs['leader_candidates']:
            st=tracks[q['actor_id']];base=q['projected_gap_m'];path=[condition_sample(reference,s,base) for s in st[k:k+horizon+1]]
            paths.append(dict(actor_id=q['actor_id'],samples=path))
            # Explicitly historical anchor channel, not read from future path by proposal.
            q['anchor_condition']=condition_sample(reference,st[k],base)
        sp=[dict(lane_id=lane,samples=[signal_sample(signals.get((lane,j))) for j in range(k,k+horizon+1)]) for lane in inputs['lane_hypotheses']]
        # Source-level replay: exact sampled label, no missing data imputation.
        distances=[math.hypot(s['x']-reference['x'],s['y']-reference['y']) if good(s,('x','y')) else None for s in actor[k+1:k+horizon+1]]
        values=[None if d is None else d>=.5 for d in distances]
        target=first_sample_support(values)
        if target!=ref['targets']['first_sampled_start']:raise ValueError('sample support replay mismatch')
        # Preserve only anchor and past features in inputs. Logged dynamic signal
        # is offline, even at the anchor, because ego visibility is unverified.
        out=dict(v2);out.pop('digest');out.update(schema=SCHEMA,inputs=inputs,clock_review=clock,parent_v2_digest=v2['digest'],offline_reference=dict(ref,leader_paths=paths,signal_paths=sp,displacement_hits=values,displacement_distances_m=distances,displacement_threshold_m=.5,tightening_applied=False),scope='LOGGED_REVERSIBLE_CONDITION_REVIEW_ONLY')
        out['digest']=canonical_digest(out);yield out

def tighten_sample_support(values,distances,times,*,verified_speed_cap=None,threshold=.5):
    """Optional Lipschitz completion of missing SAMPLED displacement hits.
    Requires an externally justified speed bound over the entire interval;
    never infer one from logged endpoint speeds. Exact rational arithmetic on
    the supplied numbers. Distances are exact or externally justified intervals.
    A scalar distance is interpreted as exact; caller must not pass rounded
    measurements as exact bounds. Contradictory evidence is rejected.
    """
    if len(values)!=len(distances) or len(values)!=len(times) or not values:raise ValueError('roster')
    # Keep old support when no physical cap certificate exists.
    if verified_speed_cap is None:return first_sample_support(values)
    q=lambda x: Fraction(str(x));cap=q(verified_speed_cap);thr=q(threshold);t=list(map(q,times))
    if cap<0 or thr<=0 or any(b<=a for a,b in zip(t,t[1:])):raise ValueError('bound/clock')
    bounds=[]
    for v,d in zip(values,distances):
        if v is not None and type(v) is not bool:raise ValueError('sample evidence')
        if d is None:bounds.append(None);continue
        lo,hi=map(q,d if isinstance(d,(tuple,list)) else (d,d))
        if lo<0 or lo>hi or (v is True and hi<thr) or (v is False and lo>=thr):raise ValueError('distance bound')
        bounds.append((lo,hi))
    out=list(values)
    for i,ti in enumerate(t):
        known=[(max(Fraction(0),d[0]-cap*abs(ti-tj)),d[1]+cap*abs(ti-tj)) for d,tj in zip(bounds,t) if d is not None]
        if not known:continue
        lo=max(a for a,b in known);hi=min(b for a,b in known)
        if lo>hi or (out[i] is True and hi<thr) or (out[i] is False and lo>=thr):raise ValueError('inconsistent physical bounds')
        if out[i] is None:out[i]=True if lo>=thr else False if hi<thr else None
    return first_sample_support(out)
