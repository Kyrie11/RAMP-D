"""Current-state lane/stop/resource relation sidecar. Logged tracks are offline
proxies, not verified ego perception. Dynamic logged signals are NOT public.
No future trajectories or actual future signal values are read.
"""
import math
from .split_manifest import canonical_digest


def closest_segment(p,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1];den=dx*dx+dy*dy
    t=max(0.,min(1.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/den)) if den else 0.
    q=(a[0]+t*dx,a[1]+t*dy);return math.hypot(p[0]-q[0],p[1]-q[1]),t,math.sqrt(den),q


def map_relations(record, *, distance_m=4., max_candidates=4):
    if not math.isfinite(distance_m) or distance_m<=0 or type(max_candidates) is not int or max_candidates<1:raise ValueError('map budget')
    scene=record['scene'];manifest=scene['manifest'];mc=scene['map_context'];k=manifest['current_time_index']
    if mc['scenario_id']!=manifest['scenario_id'] or mc['coordinate_frame']!=manifest['coordinate_frame']:raise ValueError('map source frame')
    lanes={str(p['feature_id']):p for p in mc['primitives'] if p['kind']=='lane'}
    if len(lanes)!=sum(p['kind']=='lane' for p in mc['primitives']):raise ValueError('duplicate lane id')
    stops={i:[] for i in lanes};geoms={}
    for p in mc['primitives']:
        if p['kind']!='stop_sign':continue
        for i in p['attributes'].get('controlled_lane_ids',[]):
            if str(i) in stops:stops[str(i)].append(str(p['feature_id']))
    for i,p in lanes.items():
        pts=[(float(q['x']),float(q['y'])) for q in p['vertices']];segments=[];arc=0.
        for a,b in zip(pts[:-1],pts[1:]):
            n=math.dist(a,b)
            if n>0:segments.append((a,b,arc,n));arc+=n
        if segments:geoms[i]=(segments,arc)
    # Stop points in logged dynamic signals are geometry, but their visibility is
    # unproved. No logged signal state (past/current/future) becomes public input.
    actors=[]
    for track in scene['tracks']:
        if not track['states'][k]['valid']:continue
        s=track['states'][k];pos=(s['x'],s['y']);heading=s['heading'];candidates=[]
        for i,(segments,total) in geoms.items():
            p=lanes[i];best=None
            for a,b,arc,n in segments:
                d,t,_,q=closest_segment(pos,a,b);align=(math.cos(heading)*(b[0]-a[0])+math.sin(heading)*(b[1]-a[1]))/n
                if d<=distance_m and align>=.5:
                    item=(d,-align,arc+t*n,q)
                    if best is None or item[:3]<best[:3]:best=item
            if best is None:continue
            d,na,at,_=best
            succ=[str(j) for j in p['successors'] if str(j) in lanes and i in list(map(str,lanes[str(j)]['predecessors']))]
            pred=[str(j) for j in p['predecessors'] if str(j) in lanes and i in list(map(str,lanes[str(j)]['successors']))]
            candidates.append(dict(lane_id=i,distance_m=d,heading_alignment=-na,arc_m=at,remaining_m=total-at,successors=sorted(succ),predecessors=sorted(pred),static_stop_sign_ids=sorted(stops[i]),speed_limit_mph=p['attributes'].get('speed_limit_mph'),public_signal=None,signal_known=False))
        candidates.sort(key=lambda q:(q['distance_m'],-q['heading_alignment'],q['lane_id']))
        actors.append(dict(actor_id=str(track['track_id']),category=track['category'],lane_hypotheses=candidates[:max_candidates],truncated=len(candidates)>max_candidates,association_is_hypothesis=True))
    out=dict(schema='rampd.public_map_relation_sidecar.v1',scope='LOGGED_CURRENT_STATE_STATIC_MAP_NOT_VERIFIED_EGO_PERCEPTION',scenario_id=manifest['scenario_id'],source_digest=manifest['source_digest'],source_map_sha256=mc['source_map_sha256'],cutoff=manifest['timestamps'][k],actors=actors,formal_sc=False,training_allowed=False)
    out['digest']=canonical_digest(out);return out
