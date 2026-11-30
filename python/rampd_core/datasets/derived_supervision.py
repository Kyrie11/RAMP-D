"""Offline factual proxy labels; no future fields enter public features.
Sampled geometry and sampled signal changes are not continuous certificates,
rule effectiveness, actual awareness, or counterfactual trajectory truth.
"""
import math
from .split_manifest import canonical_digest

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
        yield dict(scenario_id=row['scenario_id'],source_digest=row['source_digest'],split=row['split'],actor_id=a,cutoff=row['context']['decision_time_s'],horizon=H,**q,scope='FACTUAL_SAMPLED_DISPLACEMENT_NOT_INTENT',training_allowed=row['training_allowed'] and q['known'],formal_sc=False)

def raw_geometry_labels(record,horizon=30,radius=60):
    from shapely.geometry import Polygon,Point
    if type(horizon) is not int or horizon<1 or not math.isfinite(radius) or radius<=0:raise ValueError('geometry query')
    scene=record['scene'];m=scene['manifest'];mc=scene['map_context'];k=m['current_time_index'];times=m['timestamps'];H=min(horizon,len(times)-k-1)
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
        for t in scene['tracks']:
            if not t['states'][k]['valid']:continue
            values=[]
            for s in t['states'][k:k+H+1]:
                if not s['valid'] or any(s.get(z) is None or not math.isfinite(s[z]) for z in ('x','y','heading','length','width')) or s['length']<=0 or s['width']<=0:values.append(None);continue
                c,si=math.cos(s['heading']),math.sin(s['heading']);L,W=s['length']/2,s['width']/2
                box=Polygon([(s['x']+c*x-si*y,s['y']+si*x+c*y) for x,y in ((-L,-W),(L,-W),(L,W),(-L,W))]);values.append(bool(poly.intersects(box)))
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
        transitions.append(dict(lane_id=lane,current_state=d[k],observed_prefix=known,first_sampled_change=event,kind='SAMPLED_CHANGE' if event else 'RIGHT_CENSORED' if known<H else 'NO_SAMPLED_CHANGE',ego_observed=None,ego_observation_known=False))
    births=[str(t['track_id']) for t in scene['tracks'] if not t['states'][k]['valid'] and any(s['valid'] for s in t['states'][k+1:k+H+1])]
    out=dict(future_births_unmodelled=births,continuous_clearance_known=False,scenario_id=m['scenario_id'],split=m['split'],source_digest=m['source_digest'],map_digest=mc['source_map_sha256'],cutoff=times[k],sample_times=times[k:k+H+1],resource_id=resource[1] if resource else None,resource_polygon=list(resource[2].exterior.coords) if resource else None,occupancy=rows,signal_transitions=transitions,scope='LOGGED_SAMPLED_GEOMETRY_AND_SIGNAL_NOT_PERMISSION',formal_sc=False,training_allowed=False)
    out['digest']=canonical_digest(out);return out
