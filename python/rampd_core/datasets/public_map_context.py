"""Current-state lane/stop/resource relation sidecar. Logged tracks are offline
proxies, not verified ego perception. Dynamic logged signals are NOT public.
No future trajectories or actual future signal values are read.
"""
import math
from .split_manifest import canonical_digest


def static_map_digest(mc):
    """Digest normalized STATIC geometry, not raw map bytes or dynamic signals."""
    return canonical_digest(dict(coordinate_frame=mc["coordinate_frame"],primitives=mc["primitives"]))

def closest_segment(p,a,b):
    dx,dy=b[0]-a[0],b[1]-a[1];den=dx*dx+dy*dy
    t=max(0.,min(1.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/den)) if den else 0.
    q=(a[0]+t*dx,a[1]+t*dy);return math.hypot(p[0]-q[0],p[1]-q[1]),t,math.sqrt(den),q


def map_relations(record, *, distance_m=4., max_candidates=4, _broad_phase=True):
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
        if segments:
            xs,ys=zip(*pts)
            # Broad phase only: a deliberately generous padding avoids changing
            # the original floating-point cutoff, including exact boundary ties.
            # Fall back to the original loop outside ordinary metric coordinates.
            bounds=(min(xs),min(ys),max(xs),max(ys))
            geoms[i]=(segments,arc,bounds)
    # Stop points in logged dynamic signals are geometry, but their visibility is
    # unproved. No logged signal state (past/current/future) becomes public input.
    actors=[]
    for track in scene['tracks']:
        if not track['states'][k]['valid']:continue
        s=track['states'][k];pos=(s['x'],s['y']);heading=s['heading'];candidates=[]
        c,si=(math.cos(heading),math.sin(heading)) if geoms else (None,None)
        padding=2*distance_m+1e-6
        for i,(segments,total,bounds) in geoms.items():
            if _broad_phase and all(abs(v)<=1e7 for v in (*pos,*bounds)):
                xmin,ymin,xmax,ymax=bounds
                if pos[0]<xmin-padding or pos[0]>xmax+padding or pos[1]<ymin-padding or pos[1]>ymax+padding:
                    continue
            p=lanes[i];best=None
            for a,b,arc,n in segments:
                d,t,_,q=closest_segment(pos,a,b);align=(c*(b[0]-a[0])+si*(b[1]-a[1]))/n
                if d<=distance_m and align>=.5:
                    item=(d,-align,arc+t*n,q)
                    if best is None or item[:3]<best[:3]:best=item
            if best is None:continue
            d,na,at,_=best
            succ=[str(j) for j in p['successors'] if str(j) in lanes and i in list(map(str,lanes[str(j)]['predecessors']))]
            pred=[str(j) for j in p['predecessors'] if str(j) in lanes and i in list(map(str,lanes[str(j)]['successors']))]
            candidates.append(dict(association_kind="GEOMETRIC_ASSOCIATION_HYPOTHESIS",projection_role="START_ENDPOINT_PROXIMITY" if at<=1e-6 else "END_ENDPOINT_PROXIMITY" if total-at<=1e-6 else "INTERIOR_PROJECTION",lane_id=i,distance_m=d,heading_alignment=-na,arc_m=at,remaining_m=total-at,successors=sorted(succ),predecessors=sorted(pred),static_stop_sign_ids=sorted(stops[i]),speed_limit_mph=p['attributes'].get('speed_limit_mph'),public_signal=None,signal_known=False))
        candidates.sort(key=lambda q:(q['distance_m'],-q['heading_alignment'],q['lane_id']))
        actors.append(dict(actor_id=str(track['track_id']),category=track['category'],lane_hypotheses=candidates[:max_candidates],truncated=len(candidates)>max_candidates,association_is_hypothesis=True))
    out=dict(schema='rampd.public_map_relation_sidecar.v1',scope='LOGGED_CURRENT_STATE_STATIC_MAP_NOT_VERIFIED_EGO_PERCEPTION',scenario_id=manifest['scenario_id'],source_digest=manifest['source_digest'],source_map_sha256=mc['source_map_sha256'],static_map_digest=static_map_digest(mc),cutoff=manifest['timestamps'][k],actors=actors,formal_sc=False,training_allowed=False)
    out['digest']=canonical_digest(out);return out


def temporal_lane_hypotheses(record, *, distance_m=4., max_candidates=4, history_steps=5):
    """History-consistency ranking of lane hypotheses, not calibrated probabilities.
    Use only observed valid states <= cutoff. Keep alternatives and truncation;
    successor/predecessor continuity allows legal movement across lane boundaries.
    No dynamic logged signals, no ground-truth navigation intent.
    """
    if type(history_steps) is not int or history_steps<1 or type(max_candidates) is not int or max_candidates<1:raise ValueError('history size or budget')
    scene=record['scene'];k=scene['manifest']['current_time_index'];lanes={str(p['feature_id']):p for p in scene['map_context']['primitives'] if p['kind']=='lane'}
    raw=map_relations(record,distance_m=distance_m,max_candidates=max(1,len(lanes)));tracks={str(t['track_id']):t for t in scene['tracks']}
    if len(tracks)!=len(scene['tracks']):raise ValueError('duplicate actor identity')
    geom={i:[(float(v['x']),float(v['y'])) for v in p['vertices']] for i,p in lanes.items()}
    def error(s,ids):
        best=math.inf
        for i in ids:
            for a,b in zip(geom[i][:-1],geom[i][1:]):
                d,_,n,_=closest_segment((s['x'],s['y']),a,b)
                if n>0:
                    alignment=(math.cos(s['heading'])*(b[0]-a[0])+math.sin(s['heading'])*(b[1]-a[1]))/n
                    best=min(best,(d/distance_m)**2+2*(1-max(-1,min(1,alignment))))
        return best
    for a in raw['actors']:
        states=tracks[a['actor_id']]['states'];history=[s for s in states[max(0,k-history_steps+1):k+1] if s['valid'] and s.get('observed',False)]
        ranked=[]
        for c in a['lane_hypotheses']:
            i=c['lane_id'];ids=[i,*c['predecessors']];cost=[error(s,ids) for s in history]
            c=dict(c,history_consistency_cost=sum(cost)/len(cost) if cost else None,history_count=len(cost));ranked.append(c)
        ranked.sort(key=lambda c:(c['history_consistency_cost'] if c['history_consistency_cost'] is not None else math.inf,c['distance_m'],c['lane_id']))
        a['lane_hypotheses']=ranked[:max_candidates];a['truncated']=len(ranked)>max_candidates;a['unassigned_possible']=True
    raw['schema']='rampd.public_map_relation_sidecar.v2';raw['association_score_semantics']='HISTORY_HEURISTIC_NOT_CALIBRATED_NOT_EXHAUSTIVE';raw.pop('digest');raw['digest']=canonical_digest(raw);return raw


def bind_public_lane_signals(sidecar, observations):
    """Attach only explicitly available lane-linked signal evidence. Keep direct,
    reported and inferred channels distinct; none is an automatic permission.
    No logged dynamic signal field is read. Expired evidence remains historical.
    """
    from fractions import Fraction as Q
    from copy import deepcopy
    out=deepcopy(sidecar);cutoff=Q(str(out['cutoff']));by_lane={}
    if 'digest' in out and out['digest']!=canonical_digest({k:v for k,v in out.items() if k!='digest'}):raise ValueError('sidecar digest')
    for o in observations:
        if o.get('scenario_id')!=out['scenario_id']:raise ValueError('signal scene identity')
        if 'source_digest' in out and o.get('source_digest')!=out['source_digest']:raise ValueError('signal source record binding')
        # Null raw map hashes are common for WOMD. Null equality is NOT identity.
        if out.get('source_map_sha256') is not None:
            if o.get('source_map_sha256')!=out['source_map_sha256']:raise ValueError('signal source identity')
        elif not out.get('static_map_digest') or o.get('static_map_digest')!=out['static_map_digest']:
            raise ValueError('missing static map binding')
        if 'static_map_digest' in o and o['static_map_digest']!=out.get('static_map_digest'):raise ValueError('static map mismatch')
        channel=o.get('channel')
        if channel not in ('DIRECT_OBSERVATION','RECEIVED_REPORT','INFERRED_PROXY') or not isinstance(o.get('state'),str) or not o['state']:raise ValueError('signal evidence type')
        at=Q(str(o['evidence_time']));avail=Q(str(o['available_at']))
        if not at<=avail<=cutoff:raise ValueError('future signal evidence')
        lane=str(o['lane_id']);v=dict(channel=channel,state=o['state'],evidence_time=str(at),available_at=str(avail),age_s=float(cutoff-at),is_permission_certificate=False)
        by_lane.setdefault(lane,[]).append(v)
    for a in out['actors']:
        for c in a['lane_hypotheses']:
            c['public_signal_evidence']=sorted(by_lane.get(c['lane_id'],[]),key=lambda x:(Q(x['available_at']),x['channel'],x['state']))
            # Raw observations/reports may conflict or be stale; keep legacy hard
            # state unknown. A protocol resolver, not this adapter, resolves them.
            c['public_signal']=None;c['signal_known']=False
    out.pop('digest',None);out['digest']=canonical_digest(out);return out
