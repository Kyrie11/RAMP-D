"""Target-level state adapter for factual models, no future/teacher input.
All positions are world-frame bounding-box centers (metres), yaw in radians,
velocities world-frame m/s. This builds statistical inputs, NOT a safety support.
"""
import math
import torch
from ..datasets.feature_contract import CATEGORIES,MAP_KINDS

MODES=('TRACKED_PUBLIC','ORACLE_STATE_BASELINE','DECLARED_HYPOTHESIS')

def _numeric(x,n):
    if not isinstance(x,(list,tuple)) or len(x)!=n or any(type(v) not in (int,float) or not math.isfinite(v) for v in x):raise ValueError('state/geometry numeric shape')
    return list(map(float,x))

def build_track_inputs(frames,ego_id,map_segments,*,horizon=30,history_steps=11,max_agents=128,max_map=256,mode,cutoff_time_s):
    """Frames must already have correct public-channel permission.
    Missing old tracks are masked; currently absent tracks do not enter the
    model, but are NOT removed from independent verification support.
    Frames with missing timestamps are not fabricated; grid slots remain masked.
    map_segments: [{id,kind,start,end,successors,predecessors}].
    """
    if mode not in MODES or any(type(n)!=int or n<1 for n in (horizon,history_steps,max_agents,max_map)) or not frames:raise ValueError('track input contract')
    if not isinstance(ego_id,str) or not ego_id:raise ValueError('ego identity')
    times=[];by=[]
    for f in frames:
        if set(f)!= {'time_s','actors'} or type(f['time_s']) not in (int,float) or not math.isfinite(f['time_s']):raise ValueError('public frame fields/clock')
        t=float(f['time_s']);times.append(t);d={}
        for a in f['actors']:
            if set(a)!= {'id','category','state'} or not isinstance(a['id'],str) or not a['id'] or a['id'] in d or a['category'] not in CATEGORIES:raise ValueError('track roster')
            state=_numeric(a['state'],7)
            if min(state[5:])<=0:raise ValueError('footprint dimensions')
            d[a['id']]=(a['category'],state)
        by.append(d)
    if any(a>=b for a,b in zip(times,times[1:])):raise ValueError('frame order')
    t=times[-1];now=by[-1]
    if type(cutoff_time_s) not in (int,float) or not math.isfinite(cutoff_time_s) or abs(t-cutoff_time_s)>1e-6:raise ValueError('public cutoff mismatch')
    if ego_id not in now:raise ValueError('no current ego state')
    ex,ey,h,*_=now[ego_id][1];c,s=math.cos(h),math.sin(h)
    def local(p):
        x,y=_numeric(p,2);return [c*(x-ex)+s*(y-ey),-s*(x-ex)+c*(y-ey)]
    slots={}
    for i,tf in enumerate(times):
        k=round((tf-t)*10)
        if k>=-history_steps+1:
            if k>0 or abs(tf-t-k/10)>.02 or k in slots:raise ValueError('10Hz clock alignment')
            slots[k]=i
    ids=[ego_id]+sorted((i for i in now if i!=ego_id),key=lambda i:(math.hypot(now[i][1][0]-ex,now[i][1][1]-ey),i))[:max_agents-1]
    history=[];categories=[]
    for i in ids:
        cat=now[i][0];categories.append([float(x==cat) for x in CATEGORIES]);rows=[]
        for k in range(1-history_steps,1):
            if k not in slots or i not in by[slots[k]]:rows.append([0.]*10);continue
            old,z=by[slots[k]][i]
            if old!=cat:raise ValueError('track category identity changed')
            x,y,yaw,vx,vy,l,w=z
            rows.append(local([x,y])+[math.sin(yaw-h),math.cos(yaw-h),c*vx+s*vy,-s*vx+c*vy,l,w,times[slots[k]]-t,1.])
        history.append(rows)
    seg=[];seen=set()
    for m in map_segments:
        if set(m)!= {'id','kind','start','end','successors','predecessors'} or not isinstance(m['id'],str) or not m['id'] or m['id'] in seen or m['kind'] not in MAP_KINDS or any(type(m[k])!=int or m[k]<0 for k in ('successors','predecessors')):raise ValueError('map segment contract')
        seen.add(m['id']);a,b=local(m['start']),local(m['end']);mid=[(a[0]+b[0])/2,(a[1]+b[1])/2];feat=a+b+mid+[m['successors'],m['predecessors']]+[float(k==m['kind']) for k in MAP_KINDS];seg.append((math.hypot(*mid),m['id'],feat))
    seg.sort(key=lambda z:z[:2]);from collections import deque
    qs=[deque(z for z in seg if z[2][8+j]) for j in range(len(MAP_KINDS))];maps=[]
    while len(maps)<max_map and any(qs):
        for q in qs:
            if q and len(maps)<max_map:maps.append(q.popleft()[2])
    if not maps:raise ValueError('no map geometry')
    x=dict(history=torch.tensor([history],dtype=torch.float32),category=torch.tensor([categories],dtype=torch.float32),map=torch.tensor([maps],dtype=torch.float32),actor_mask=torch.ones(1,len(ids),dtype=torch.bool),map_mask=torch.ones(1,len(maps),dtype=torch.bool),dt=torch.arange(1,horizon+1,dtype=torch.float32)[None]/10)
    stale=[]
    for identity in sorted(set().union(*(set(by[i]) for i in slots.values()))-set(now)):
        i=max(i for i in slots.values() if identity in by[i]);cat,state=by[i][identity]
        stale.append(dict(id=identity,category=cat,last_source_time_s=times[i],age_s=t-times[i],last_state=state,anchor_estimate_available=False))
    return x,dict(mode=mode,actor_ids=ids,clock=t,origin=[ex,ey],yaw=h,actors_dropped=len(now)-len(ids),unrepresented_current_actor_ids=sorted(set(now)-set(ids)),missing_history_slots=history_steps-len(slots),not_observed_in_current_frame=sorted(set().union(*(set(d) for d in by))-set(now)),stale_tracks=stale,support_update_allowed=False,formal_sc=False,online_allowed=False)

def local_candidate(points,receipt,dt):
    """Candidate world-frame bbox centers at the explicit model forecast knots."""
    if len(points)!=dt.shape[1] or dt.shape[0]!=1:raise ValueError('candidate horizon')
    ex,ey=receipt['origin'];h=receipt['yaw'];c,s=math.cos(h),math.sin(h);out=[]
    for p,t in zip(points,dt[0].tolist()):
        x,y,tm=_numeric(p,3)
        if abs(tm-t)>1e-5:raise ValueError('candidate forecast clock')
        out.append([c*(x-ex)+s*(y-ey),-s*(x-ex)+c*(y-ey),t])
    return torch.tensor([out],dtype=dt.dtype,device=dt.device)


def delivered_track_frames(packets,cutoff_time_s,*,ego_id,history_steps=11):
    """Build a history from *measurement packets*, not a truth actor roster.
    A late packet may fill its historical source slot once received; it cannot
    be used at an earlier cutoff. Absence is NOT a free-space observation.
    Packet provenance is a declared channel, not a proof of real perception.
    """
    if not isinstance(ego_id,str) or not ego_id or not math.isfinite(cutoff_time_s) or type(history_steps)!=int or history_steps<1:raise ValueError('delivery contract')
    slots={};seen={};slot_times={};cutoff=float(cutoff_time_s)
    for p in packets:
        if set(p)!={'source_time_s','received_time_s','actor','channel'} or p['channel'] not in ('TRACK_MEASUREMENT','EGO_LOCALIZATION','DECLARED_VISIBILITY'):raise ValueError('measurement provenance')
        ts,tr=p['source_time_s'],p['received_time_s']
        if any(type(t) not in (int,float) or not math.isfinite(t) for t in (ts,tr)) or tr<ts:raise ValueError('measurement time')
        if tr>cutoff:continue
        if ts>cutoff:raise ValueError('future source')
        k=round((ts-cutoff)*10)
        if k<1-history_steps:continue
        if k>0 or abs(ts-cutoff-k/10)>.02:raise ValueError('measurement slot')
        if k in slot_times and abs(ts-slot_times[k])>1e-6:raise ValueError('asynchronous source times need explicit alignment')
        slot_times[k]=ts
        a=p['actor'];identity=(k,a['id'])
        if (a['id']==ego_id)!=(p['channel']=='EGO_LOCALIZATION'):raise ValueError('ego channel mismatch')
        if identity in seen and seen[identity]!=a:raise ValueError('conflicting duplicate measurement')
        seen[identity]=a;slots.setdefault(k,{})[a['id']]=a
    if ego_id not in slots.get(0,{}) or abs(slot_times[0]-cutoff)>1e-6:raise ValueError('current ego localization unavailable')
    # Keep source time and actual missing slots. No fabricated Actor values.
    return [dict(time_s=slot_times[k],actors=[slots[k][i] for i in sorted(slots[k])]) for k in sorted(slots)]


def build_estimated_anchor_inputs(frames,ego_id,map_segments,registry_tracks,*,cutoff_time_s,max_age_s=3.,**kwargs):
    """Statistical-only CV anchor candidate, separate from measured history.
    Actual history validity stays false at missing knots. No inferred state
    may update the registry or independent support. Old models need scoped
    validation before use; persistent/feedback paths do not yet accept this.
    """
    from copy import deepcopy
    if not math.isfinite(max_age_s) or max_age_s<0:raise ValueError('anchor age')
    t=cutoff_time_s
    if not frames or abs(frames[-1]['time_s']-t)>1e-6:raise ValueError('anchor cutoff')
    f=deepcopy(frames);now={a['id']:a for a in f[-1]['actors']};est={};seen=set();unavailable=[]
    for r in registry_tracks:
        if 'snapshot_cutoff_s' in r and abs(r['snapshot_cutoff_s']-t)>1e-6:raise ValueError('registry snapshot cutoff mismatch')
        i=r['id'];a=r['actor'];ts,tr=r['source_time_s'],r['received_time_s'];age=t-ts
        if i in seen or a['id']!=i or not all(math.isfinite(v) for v in (ts,tr,t)) or not ts<=tr<=t:raise ValueError('registry anchor provenance')
        seen.add(i)
        if i in now:
            if ts!=t or a!=now[i]:raise ValueError('registry current measurement mismatch')
            continue
        if i==ego_id or age<=0:raise ValueError('missing current/ego state')
        if age>max_age_s:unavailable.append(i);continue
        z=_numeric(a['state'],7);z[0]+=z[3]*age;z[1]+=z[4]*age
        q=dict(id=i,category=a['category'],state=z);f[-1]['actors'].append(q);est[i]=age
    x,m=build_track_inputs(f,ego_id,map_segments,cutoff_time_s=t,**kwargs)
    anchor=x['history'][:,:,-1].clone();mask=torch.tensor([[i in est for i in m['actor_ids']]],dtype=torch.bool);ages=torch.tensor([[est.get(i,0.) for i in m['actor_ids']]],dtype=anchor.dtype)
    anchor[...,9]=torch.where(mask,0.,anchor[...,9]);x['history'][:,:,-1]=torch.where(mask[...,None],0.,x['history'][:,:,-1]);x.update(anchor_state=anchor,anchor_is_estimate=mask,anchor_age_s=ages)
    m.update(estimated_actor_ids=[i for i in m['actor_ids'] if i in est],unrepresented_stale_actor_ids=sorted(set(unavailable)| (set(est)-set(m['actor_ids']))),observed_current_actor_ids=sorted(now),registry_actor_ids=sorted(seen),unrepresented_registry_actor_ids=sorted(seen-set(m['actor_ids'])),anchor_scope='STATISTICAL_CV_NOT_MEASUREMENT_OR_SUPPORT')
    return x,m


def estimated_anchor_extra(frames, receipt, inputs):
    """Last consecutive delivered velocity pair for each estimated actor.
    Same clipped finite difference as training; no oracle current state.
    """
    out=inputs['history'].new_zeros((1,len(receipt['actor_ids']),2));h=receipt['yaw'];c,s=math.cos(h),math.sin(h)
    for i,aid in enumerate(receipt['actor_ids']):
        if not bool(inputs['anchor_is_estimate'][0,i]):continue
        points=[(f['time_s'],a['state']) for f in frames for a in f['actors'] if a['id']==aid]
        if len(points)<2:continue
        (t0,a),(t1,b)=points[-2:];dt=t1-t0
        if not .08<=dt<=.12:continue
        dvx,dvy=(b[3]-a[3])/dt,(b[4]-a[4])/dt
        out[0,i,0]=max(-8.,min(8.,c*dvx+s*dvy));out[0,i,1]=max(-8.,min(8.,-s*dvx+c*dvy))
    return out
