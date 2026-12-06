"""Offline factual proxy labels; no future fields enter public features.
Sampled geometry and sampled signal changes are not continuous certificates,
rule effectiveness, actual awareness, or counterfactual trajectory truth.
"""
import math
from .split_manifest import canonical_digest
from .public_map_context import static_map_digest
from .sampled_label_contract import first_sample_support

def crossing_support(cur,xy,valid,*,threshold=.5):
    """Bins 0=after horizon, 1..H first sampled crossing. Unknown tail censored.
    Only contiguous observed prefix; later hits across a gap cannot identify onset.
    """
    H=len(xy)
    if H<1 or len(valid)!=H or any(type(v) is not bool for v in valid) or not math.isfinite(threshold) or threshold<=0 or len(cur)!=2 or not all(map(math.isfinite,cur)):raise ValueError('crossing input')
    prefix=0
    for j,(p,v) in enumerate(zip(xy,valid),1):
        if not v:break
        if len(p)!=2 or not all(map(math.isfinite,p)):raise ValueError('nonfinite observed target')
        prefix=j
        if math.dist(cur,p)>=threshold:return dict(allowed=[i==j for i in range(H+1)],known=True,kind='FIRST_SAMPLED_CROSSING',observed_prefix=j)
    return dict(allowed=[True]+[j>prefix for j in range(1,H+1)],known=prefix>0,kind='COMPLETE_NO_CROSSING' if prefix==H else 'RIGHT_CENSORED' if prefix else 'UNKNOWN',observed_prefix=prefix)

def factual_motion_rows(row):
    H=len(row['inputs']['forecast_dt']);ids=row['actor_ids'];h=row['inputs']['history'];cat=row['inputs']['category'];tar=row['targets']
    if len(set(ids))!=len(ids) or not len(ids)==len(h)==len(cat)==len(tar['xy'])==len(tar['valid']):raise ValueError('actor alignment')
    for i,a in enumerate(ids):
        if a==row['ego_id'] or cat[i][0]!=1:continue
        s=h[i][-1];speed=math.hypot(*s[4:6]);valid=tar['valid'][i];xy=tar['xy'][i]
        if len(valid)!=H or len(xy)!=H:raise ValueError('horizon alignment')
        if speed>=.3 or s[-1]!=1:continue
        q=crossing_support(s[:2],xy,valid)
        # Stronger discrete support also retains later valid samples across holes.
        if any(v and (len(p)!=2 or not all(map(math.isfinite,p))) for p,v in zip(xy,valid)):raise ValueError('valid displacement sample')
        sample_support=first_sample_support([math.dist(s[:2],p)>=.5 if v else None for p,v in zip(xy,valid)])
        yield dict(scenario_id=row['scenario_id'],source_digest=row['source_digest'],split=row['split'],actor_id=a,cutoff=row['context']['decision_time_s'],horizon=H,**q,all_sample_support=sample_support,all_sample_support_training_allowed=bool(row['training_allowed'] and sample_support['known'] and not all(sample_support['allowed'])),scope='FACTUAL_SAMPLED_DISPLACEMENT_NOT_INTENT',training_allowed=row['training_allowed'] and q['known'],formal_sc=False)

def raw_geometry_labels(record,horizon=30,radius=60):
    from shapely.geometry import Polygon,Point
    from shapely.prepared import prep
    if type(horizon) is not int or horizon<1 or not math.isfinite(radius) or radius<=0:raise ValueError('geometry query')
    scene=record['scene'];m=scene['manifest'];mc=scene['map_context'];k=m['current_time_index'];times=m['timestamps'];H=min(horizon,len(times)-k-1)
    if any(not math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):raise ValueError('sample clock')
    if len({str(t['track_id']) for t in scene['tracks']})!=len(scene['tracks']) or any(len(t['states'])!=len(times) for t in scene['tracks']):raise ValueError('track roster or time alignment')
    if H<1 or mc['scenario_id']!=m['scenario_id'] or mc['coordinate_frame']!=m['coordinate_frame']:raise ValueError('source contract')
    ego=[t for t in scene['tracks'] if t['is_sdc']]
    if len(ego)!=1 or not ego[0]['states'][k]['valid']:raise ValueError('ego')
    e=ego[0]['states'][k];p=Point(e['x'],e['y']);choices=[]
    # Static crosswalk as a geometry query only, selected from current map/ego.
    for v in mc['primitives']:
        if v['kind']!='crosswalk':continue
        q=Polygon([(x['x'],x['y']) for x in v['vertices']])
        if not q.is_valid or q.area<=0:continue
        d=q.distance(p)
        if d<=radius:choices.append((d,str(v['feature_id']),q))
    resource=min(choices,key=lambda q:q[:2]) if choices else None;rows=[]
    if resource:
        _,rid,poly=resource
        prepared=prep(poly); xmin,ymin,xmax,ymax=poly.bounds
        for t in scene['tracks']:
            if not t['states'][k]['valid']:continue
            values=[]
            for s in t['states'][k:k+H+1]:
                if not s['valid'] or any(s.get(z) is None or not math.isfinite(s[z]) for z in ('x','y','heading','length','width')) or s['length']<=0 or s['width']<=0:values.append(None);continue
                c,si=math.cos(s['heading']),math.sin(s['heading']);L,W=s['length']/2,s['width']/2
                vertices=[(s['x']+c*x-si*y,s['y']+si*x+c*y) for x,y in ((-L,-W),(L,-W),(L,W),(-L,W))]
                xs,ys=zip(*vertices)
                if max(xs)<xmin or min(xs)>xmax or max(ys)<ymin or min(ys)>ymax:values.append(False);continue
                values.append(bool(prepared.intersects(Polygon(vertices))))
            rows.append(dict(actor_id=str(t['track_id']),sampled_contact=values))
    # Recorded signal transitions are event proxies, not Ego observations.
    signals={};lane_ids={str(v['feature_id']) for v in mc['primitives'] if v['kind']=='lane'}
    for s in mc.get('signals',[]):
        j=s['timestep'];lane=str(s['lane_id']);state=s['state']
        if not k<=j<=k+H or lane not in lane_ids:continue
        if not math.isclose(s['timestamp_s'],times[j],rel_tol=0,abs_tol=1e-5):raise ValueError('signal timestamp mismatch')
        d=signals.setdefault(lane,{})
        if j in d and d[j]!=state:raise ValueError('conflicting logged signal')
        d[j]=state
    transitions=[]
    for lane,d in sorted(signals.items()):
        if k not in d or 'UNKNOWN' in d[k]:continue
        known=0;event=None
        for j in range(k+1,k+H+1):
            if j not in d or 'UNKNOWN' in d[j]:break
            known=j-k
            if d[j]!=d[k]:event=dict(step=known,interval_s=[times[j-1],times[j]],next_state=d[j]);break
        sampled=[None if j not in d or 'UNKNOWN' in d[j] else d[j]!=d[k] for j in range(k+1,k+H+1)]
        transitions.append(dict(lane_id=lane,current_state=d[k],first_sampled_change_support=first_sample_support(sampled),observed_prefix=known,first_sampled_change=event,kind='SAMPLED_CHANGE' if event else 'RIGHT_CENSORED' if known<H else 'NO_SAMPLED_CHANGE',ego_observed=None,ego_observation_known=False))
    births=[str(t['track_id']) for t in scene['tracks'] if not t['states'][k]['valid'] and any(s['valid'] for s in t['states'][k+1:k+H+1])]
    out=dict(future_births_unmodelled=births,continuous_clearance_known=False,scenario_id=m['scenario_id'],split=m['split'],source_digest=m['source_digest'],map_digest=mc['source_map_sha256'],static_map_digest=static_map_digest(mc),cutoff=times[k],sample_times=times[k:k+H+1],resource_id=resource[1] if resource else None,resource_polygon=list(resource[2].exterior.coords) if resource else None,occupancy=rows,signal_transitions=transitions,scope='LOGGED_SAMPLED_GEOMETRY_AND_SIGNAL_NOT_PERMISSION',formal_sc=False,training_allowed=False)
    out['digest']=canonical_digest(out);return out

def factual_deceleration_rows(row):
    """Terminal secant speed-drop proxy. Requires only its two sample endpoints,
    not all intermediate samples. Not instantaneous acceleration or intent.
    Use actual sample timestamps when present; keep nominal legacy separate.
    """
    ids=row['actor_ids'];inputs=row['inputs'];tar=row['targets'];H=len(inputs['forecast_dt'])
    if H<6:return
    time=tar.get('actual_dt',inputs['forecast_dt'])
    if len(time)!=H:raise ValueError('speed proxy clock length')
    dt=time[-1]-time[-6]
    if len(time)!=H or not all(map(math.isfinite,time)) or any(b<=a for a,b in zip(time,time[1:])) or dt<=0:raise ValueError('speed proxy clock')
    for i,a in enumerate(ids):
        if a==row['ego_id'] or inputs['category'][i][0]!=1:continue
        state=inputs['history'][i][-1];speed=math.hypot(*state[4:6]);v=tar['valid'][i];p=tar['xy'][i]
        if speed<1 or state[-1]!=1:continue
        if len(v)!=H or len(p)!=H or any(type(x) is not bool for x in v):raise ValueError('speed proxy alignment')
        known=v[-1] and v[-6]
        if known and not all(math.isfinite(z) for j in (-1,-6) for z in p[j]):raise ValueError('speed proxy observed endpoint')
        end=math.dist(p[-1],p[-6])/dt if known else None
        yield dict(scenario_id=row['scenario_id'],source_digest=row['source_digest'],split=row['split'],actor_id=a,cutoff=row['context']['decision_time_s'],known=known,fully_observed=all(v),end_secant_speed_mps=end,deceleration_proxy=None if end is None else end<=speed-1,clock='ACTUAL_SAMPLE' if 'actual_dt' in tar else 'NOMINAL_LEGACY',scope='FACTUAL_TERMINAL_SECANT_SPEED_NOT_INSTANT_ACCELERATION',training_allowed=bool(row['training_allowed'] and known and 'actual_dt' in tar),formal_sc=False)


def raw_sampled_speed_rows(record,horizon=30):
    """Direct logged velocity magnitude drop when valid; distinct from cached
    terminal chord speed. No assumed cause, instantaneous braking or CF label."""
    scene=record['scene'];m=scene['manifest'];k=m['current_time_index'];times=m['timestamps'];end=min(k+horizon,len(times)-1)
    if type(horizon) is not int or horizon<1 or not 0<=k<end<len(times) or any(not math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):raise ValueError('speed sample clock')
    def speed(s):
        return math.hypot(s['vx'],s['vy']) if s['valid'] and all(s.get(z) is not None and math.isfinite(s[z]) for z in ('vx','vy')) else None
    for t in scene['tracks']:
        if t['is_sdc'] or t['category']!='vehicle':continue
        if len(t['states'])!=len(times):raise ValueError('speed roster')
        a,b=t['states'][k],t['states'][end];v0=speed(a);v1=speed(b)
        if v0 is None or v0<1:continue
        known=v1 is not None
        yield dict(scenario_id=m['scenario_id'],source_digest=m['source_digest'],split=m['split'],actor_id=str(t['track_id']),cutoff=times[k],target_time=times[end],initial_speed_mps=v0,terminal_speed_mps=v1,known=known,speed_drop_proxy=None if not known else v1<=v0-1.,scope='LOGGED_SAMPLED_SPEED_DROP_NOT_CAUSE_OR_BRAKE_ONSET',formal_sc=False,training_allowed=m['split']=='training' and known)


def raw_queue_context_rows(record,horizon=30,*,include_close=False):
    """Offline logged signal/queue associations, NOT verified driver perception.
    Candidate lanes use only the cutoff geometry. Future labels retain all
    sampled support; no inference of exact onset or rule-induced causality.
    """
    from .public_map_context import map_relations
    scene=record['scene'];m=scene['manifest'];mc=scene['map_context'];k=m['current_time_index'];times=m['timestamps'];H=min(horizon,len(times)-k-1)
    if type(horizon) is not int or horizon<1 or H<1 or any(not math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):raise ValueError('queue clock')
    if record.get('record_sha256') is not None and record['record_sha256']!=m['source_digest']:raise ValueError('raw identity')
    tracks={str(t['track_id']):t for t in scene['tracks']}
    if len(tracks)!=len(scene['tracks']) or any(len(t['states'])!=len(times) for t in tracks.values()):raise ValueError('queue roster')
    def valid(s):return s['valid'] and all(s.get(z) is not None and math.isfinite(s[z]) for z in ('x','y','vx','vy','heading','length')) and s['length']>0
    vehicles={i:t for i,t in tracks.items() if t['category']=='vehicle' and valid(t['states'][k])}
    # Retain current geometric lane hypotheses for every candidate vehicle.
    side=map_relations(dict(record,scene=dict(scene,tracks=list(vehicles.values()))));by={a['actor_id']:a for a in side['actors']};sig={}
    for s in mc.get('signals',[]):
        j=s['timestep'];lane=str(s['lane_id']);state=s['state']
        if not k<=j<=k+H:continue
        if not math.isclose(s['timestamp_s'],times[j],rel_tol=0,abs_tol=1e-5):raise ValueError('signal timestamp')
        d=sig.setdefault(lane,{})
        if j in d and d[j]!=state:raise ValueError('conflicting signal')
        d[j]=state
    for i,t in vehicles.items():
        s=t['states'][k]
        if t['is_sdc'] or math.hypot(s['vx'],s['vy'])>=.3:continue
        a=by[i];lane_ids={q['lane_id'] for q in a['lane_hypotheses']};leaders=[];signals=[];signal_targets=[];c,si=math.cos(s['heading']),math.sin(s['heading'])
        for j,q in vehicles.items():
            if j==i:continue
            b=q['states'][k];dx=b['x']-s['x'];dy=b['y']-s['y'];gap=dx*c+dy*si-(s['length']+b['length'])/2
            # V2 also retains close/overlapping longitudinal projections. These
            # are candidates, not confirmed blockers or collision labels.
            longitudinal=dx*c+dy*si
            if (-5. if include_close else .5)<=gap<=35 and longitudinal>0 and abs(-dx*si+dy*c)<=1.75 and math.cos(b['heading']-s['heading'])>=math.cos(math.radians(25)):
                shared=sorted(lane_ids&{x['lane_id'] for x in by[j]['lane_hypotheses']});leaders.append(dict(actor_id=j,gap_m=gap,relative_speed_mps=(b['vx']-s['vx'])*c+(b['vy']-s['vy'])*si,shared_lane_hypotheses=shared))
        for lane in sorted(lane_ids):
            d=sig.get(lane,{});cur=d.get(k)
            if cur is None or 'UNKNOWN' in cur:continue
            values=[None if j not in d or 'UNKNOWN' in d[j] else d[j]!=cur for j in range(k+1,k+H+1)]
            signals.append(dict(lane_id=lane,current_recorded_state=cur,driver_receipt_known=False));signal_targets.append(dict(lane_id=lane,first_sampled_change=first_sample_support(values)))
        def start_support(track):
            cur=track['states'][k];vs=track['states'][k+1:k+H+1]
            return first_sample_support([math.hypot(v['x']-cur['x'],v['y']-cur['y'])>=.5 if v['valid'] and all(v.get(z) is not None and math.isfinite(v[z]) for z in ('x','y')) else None for v in vs])
        start=start_support(t);leaders.sort(key=lambda q:(q['gap_m'],q['actor_id']));lead_targets=[]
        for q in leaders[:4]:
            lead=vehicles[q['actor_id']];b=lead['states'][k]
            if math.hypot(b['vx'],b['vy'])<.3:lead_targets.append(dict(actor_id=q['actor_id'],first_sampled_start=start_support(lead)))
        out=dict(scenario_id=m['scenario_id'],source_digest=m['source_digest'],static_map_digest=side['static_map_digest'],actor_id=i,split=m['split'],cutoff=times[k],sample_times=times[k:k+H+1],lane_hypotheses=sorted(lane_ids),lane_candidates_truncated=a['truncated'],leader_candidates=leaders[:4],leader_candidates_truncated=len(leaders)>4,recorded_signal_hypotheses=signals,targets=dict(first_sampled_start=start,signal_changes=signal_targets,leader_starts=lead_targets),scope='OFFLINE_FACTUAL_QUEUE_AND_LOGGED_SIGNAL_ASSOCIATIONS_NOT_PERCEPTION_OR_CAUSAL',training_allowed=False,formal_sc=False);out['digest']=canonical_digest(out);yield out
