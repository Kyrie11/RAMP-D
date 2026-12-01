"""Lightweight declared longitudinal proposal; consumes current state and
explicit Ego progress query only. Not a safety verifier or physical CF truth.
"""
from fractions import Fraction as Q
import math
import numpy as np

def propagate(spec,ids,modeled,lengths,current_progress,current_speed,ego_progress,*,event):
    ids=tuple(ids);mask=np.asarray(modeled,dtype=bool);L=np.asarray(lengths,float);s=np.array(current_progress,float,copy=True);v=np.array(current_speed,float,copy=True);ego=np.asarray(ego_progress,float)
    if not ids or ids[0]!=spec['ego_id'] or len(set(ids))!=len(ids) or type(event) is not bool or any(x.shape!=(len(ids),) for x in (mask,L,s,v)) or not mask[0] or not all(np.isfinite(x).all() for x in (L,s,v,ego)) or ego.ndim!=1 or len(ego)<2 or abs(ego[0]-s[0])>1e-5 or np.any(v<0) or np.any(L[mask]<=0):raise ValueError('projected mechanism input')
    c=spec['closure'];lag=Q(spec.get('reaction_delay_s','0'));history=[];ss=[];obs=spec.get('observation_model')
    for k in range(len(ego)-1):
        t=Q(k,10);local=np.zeros(len(ids),bool)
        if event and obs and Q(obs['physical_on'])<=t<Q(obs['physical_off']):local=(s-L/2<=c['end'])&(s+L/2+obs['range_m']>=c['start'])&mask
        history.append(local);mature=next((history[i] for i in range(k,-1,-1) if Q(i,10)<=t-lag),np.zeros(len(ids),bool));a=np.zeros(len(ids))
        for i in range(1,len(ids)):
            if not mask[i]:continue
            peers=np.flatnonzero(mask&(s>s[i]));g=60.;lead=8.
            if len(peers):j=peers[np.argmin(s[peers])];g=s[j]-s[i]-(L[i]+L[j])/2;lead=v[j]
            rec=spec['receipts'][ids[i]];aware=event and rec is not None and Q(rec)+lag<=t<Q(c['planned_off'])
            if (aware or mature[i]) and s[i]+L[i]/2<=c['start'] and c['start']-s[i]-L[i]/2<g:g=c['start']-s[i]-L[i]/2;lead=0.
            desired=min(8.,max(0.,lead+max(0.,g-2.)/1.4),math.sqrt(max(0.,lead*lead+6*max(0.,g-2.))))
            a[i]=np.clip((desired-v[i])*.8,-4.,1.5)
        d=np.where(a<0,np.minimum(.1,v/np.maximum(-a,1e-12)),.1);s=s+v*d+.5*a*d*d;v=np.maximum(0.,v+a*.1);s[0]=ego[k+1];v[0]=max(0.,(ego[k+1]-ego[k])/.1);ss.append(s.copy())
    return np.array(ss).T
