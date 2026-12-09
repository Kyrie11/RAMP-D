#!/usr/bin/env python3
"""Existing SUMO pairs + existing frozen FactualJointModel, review only.
Replays the original source, preserves topology split, separates factual windows
from same-root interventions. No new counterfactuals or training permissions.
"""
import argparse,json,math,sys,xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import torch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.factual_checkpoint import load_factual_only
from rampd_core.learning.public_track_inputs import build_track_inputs,local_candidate
from export_sumo_crossing_views import replay

H=30

def horizon_stats(r):
    a,b=(np.asarray(r['arms'][k]['center_xy_m'],float) for k in ('A','B'));delta=b[:,1:]-a[:,1:];stored=np.asarray(r['paired_non_ego_position_delta_m']);root=r['intervention_release_ticks'][0];dt=r['dt_s']
    if not np.isfinite(delta).all() or not np.allclose(delta,stored,rtol=0,atol=1e-8) or not np.allclose(a[:root+1],b[:root+1],rtol=0,atol=1e-7):raise ValueError('pair delta or common prefix')
    z=np.linalg.norm(delta[root+1:],axis=-1);hits=np.flatnonzero((np.abs(delta[root+1:])>1e-6).any(axis=(1,2)));out={}
    for sec in (1,2,3,6,12,24):
        n=round(sec/dt)
        if n<=len(z):out[str(sec)]=dict(nonzero=bool((np.abs(delta[root+1:root+1+n])>1e-6).any()),zero_effect_MAE_m=float(z[:n].mean()),max_effect_m=float(z[:n].max()))
    return dict(first_effect_s=float((hits[0]+1)*dt) if len(hits) else None,horizons=out)

def static_map(d):
    root=ET.parse(d/'net.xml').getroot();succ=Counter();pred=Counter()
    for x in root.findall('connection'):
        succ[x.attrib['from']+'_'+x.attrib['fromLane']]+=1;pred[x.attrib['to']+'_'+x.attrib['toLane']]+=1
    out=[]
    for l in root.findall('.//lane'):
        lid=l.attrib['id'];p=[list(map(float,x.split(',')[:2])) for x in l.attrib['shape'].split()]
        for j,(a,b) in enumerate(zip(p,p[1:])):
            n=max(1,math.ceil(math.dist(a,b)/3))
            for k in range(n):out.append(dict(id=f'{lid}:{j}:{k}',kind='lane',start=[a[i]+(b[i]-a[i])*k/n for i in range(2)],end=[a[i]+(b[i]-a[i])*(k+1)/n for i in range(2)],successors=succ[lid] if j==len(p)-2 and k==n-1 else 1,predecessors=pred[lid] if j==0 and k==0 else 1))
    if not out:raise ValueError('no lane geometry')
    return out

def frames(r,arm):
    a=r['arms'][arm];out=[]
    for t,xy,fp in zip(a['actual_times_s'],a['center_xy_m'],a['footprint_inputs']):
        actors=[]
        for i,p,f in zip(r['actor_ids'],xy,fp):
            yaw=math.pi/2-math.radians(f['angle_deg']);v=f['speed_mps'];actors.append(dict(id=i,category='vehicle',state=[*p,yaw,v*math.cos(yaw),v*math.sin(yaw),f['length_m'],f['width_m']]))
        out.append(dict(time_s=t,actors=actors))
    return out

def query(a,root,n):
    return [[*f['actors'][0]['state'][:2],(j+1)*.1] for j,f in enumerate(a[root+1:root+1+n])]

@torch.no_grad()
def predict(model,history,ego_query,map_segments,actor_ids):
    n=len(ego_query);x,r=build_track_inputs(history,actor_ids[0],map_segments,horizon=n,mode='ORACLE_STATE_BASELINE',cutoff_time_s=history[-1]['time_s']);c=local_candidate(ego_query,r,x['dt']);p=model(x,c)
    order=[r['actor_ids'].index(i) for i in actor_ids];xy=p['xy'][0,:,order].numpy();w=p['logits'][0].softmax(-1).numpy();h=r['yaw'];rot=np.array([[math.cos(h),-math.sin(h)],[math.sin(h),math.cos(h)]])
    world=xy@rot.T+np.array(r['origin']);cur=x['history'][0,order,-1].numpy();cv=(cur[:,:2,None].transpose(0,2,1)+cur[:,None,4:6]*np.arange(1,n+1)[None,:,None]*.1)@rot.T+np.array(r['origin']);return dict(mean=np.einsum('k,kahd->ahd',w,world),top1=world[w.argmax()],CV=cv)

def free_mean(model,initial,ego_queries,map_segments,actor_ids):
    # Receding point forecast. The next history is generated only from the
    # predicted mean and the declared ego query. No future target feedback.
    hist=list(initial);result=[]
    for k in range(0,len(ego_queries),H):
        q=[[*v[:2],(j+1)*.1] for j,v in enumerate(ego_queries[k:k+H])];p=predict(model,hist[-11:],q,map_segments,actor_ids)['mean'];p[0]=np.asarray(q)[:,:2];result.append(p.copy())
        for j in range(len(q)):
            prev={a['id']:a['state'] for a in hist[-1]['actors']};actors=[]
            for i,xy in zip(actor_ids,p[:,j]):
                old=prev[i];v=(xy-np.asarray(old[:2]))/.1;yaw=math.atan2(v[1],v[0]) if np.linalg.norm(v)>.2 else old[2];actors.append(dict(id=i,category='vehicle',state=[*map(float,xy),yaw,*map(float,v),*old[5:]]))
            hist.append(dict(time_s=hist[-1]['time_s']+.1,actors=actors))
    return np.concatenate(result,axis=1)

def evaluate(model,r,map_segments):
    ids=r['actor_ids'];fs={a:frames(r,a) for a in ('A','B')};truth={a:np.asarray(r['arms'][a]['center_xy_m']).transpose(1,0,2) for a in fs};root=r['intervention_release_ticks'][0];short={};rootp={};long={}
    for arm,ff in fs.items():
        errors=defaultdict(list)
        # Complete observed 3s factual windows, not independent pair samples.
        for k in range(0,len(ff)-H,H):
            pp=predict(model,ff[max(0,k-10):k+1],query(ff,k,H),map_segments,ids)
            for name,v in pp.items():errors[name].extend(np.linalg.norm(v[1:]-truth[arm][1:,k+1:k+1+H],axis=-1).ravel())
        short[arm]={n:float(np.mean(x)) for n,x in errors.items()};q=query(ff,root,len(ff)-root-1);common=fs['A'][max(0,root-10):root+1];rootp[arm]=predict(model,common,q[:H],map_segments,ids)['mean'];long[arm]=free_mean(model,common,q,map_segments,ids)
    actual=truth['B'][1:,root+1:]-truth['A'][1:,root+1:];pred3=rootp['B'][1:]-rootp['A'][1:];predlong=long['B'][1:]-long['A'][1:];n=min(H,actual.shape[1]);mae=lambda a:float(np.linalg.norm(a,axis=-1).mean())
    return dict(factual_3s_ADE_m=short,root_3s_pair_delta_MAE_m=mae(pred3[:,:n]-actual[:,:n]),root_3s_zero_effect_MAE_m=mae(actual[:,:n]),root_free_rollout_pair_delta_MAE_m=mae(predlong-actual),root_free_rollout_zero_effect_MAE_m=mae(actual),root_free_rollout_ADE_m={a:mae(long[a][1:]-truth[a][1:,root+1:]) for a in fs},rollout_scope='RECEDING_MIXTURE_MEAN_POINT_FORECAST_NOT_A_JOINT_MODE_OR_CERTIFICATE')

def run(source,fit,out):
    source,out=map(Path,(source,out));fit=Path(fit) if fit is not None else None;s=json.loads((source/'summary.json').read_text());p=source/'pairs.jsonl';rows=list(map(json.loads,p.open()))
    if s['labels_sha256']!=file_sha(p) or s['pairs']!=len(rows) or not s.get('retain_footprints') or any(s[k] is not False for k in ('training_allowed','online_allowed','formal_sc')):raise ValueError('source identity')
    model,binding=load_factual_only(fit) if fit else (None,None);torch.set_num_threads(1);lookup={};seen=set();fam={};results=[]
    for sp,paths in s['source_roster'].items():
        for path in paths:
            d=Path(path);q=replay(d,retain_footprints=True);q['split']=sp;q['digest']=canonical_digest(q)
            if q['digest'] in lookup:raise ValueError('duplicate source')
            lookup[q['digest']]=(q,d)
    if len(lookup)!=len(rows):raise ValueError('roster count')
    for r in rows:
        k=r['digest'];f=r['topology_family'];sp=r['split']
        if k in seen or k not in lookup or r!=lookup[k][0] or fam.setdefault(f,sp)!=sp:raise ValueError('row replay or family split')
        seen.add(k);m=horizon_stats(r);v=dict(seed=r['seed'],split=sp,mechanism=r.get('mechanism','perpendicular'),topology_family=f,digest=k,**m)
        if sp=='validation' and model is not None:v['frozen_model']=evaluate(model,r,static_map(lookup[k][1]))
        results.append(v)
    strata=defaultdict(list)
    for r in results:strata[(r['split'],r['mechanism'])].append(r)
    agg={}
    for (sp,mech),rr in strata.items():
        item=dict(pairs=len(rr),families=len({r['topology_family'] for r in rr}),nonzero_by_horizon={h:sum(r['horizons'][h]['nonzero'] for r in rr if h in r['horizons']) for h in ('1','2','3','6','12','24')},known_pairs_by_horizon={h:sum(h in r['horizons'] for r in rr) for h in ('1','2','3','6','12','24')});
        if sp=='validation' and model is not None:
            a=[r['frozen_model'] for r in rr];item['factual_ADE_m']={n:float(np.mean([v['factual_3s_ADE_m'][arm][n] for v in a for arm in ('A','B')])) for n in ('mean','top1','CV')};item.update({n:float(np.mean([v[n] for v in a])) for n in ('root_3s_pair_delta_MAE_m','root_3s_zero_effect_MAE_m','root_free_rollout_pair_delta_MAE_m','root_free_rollout_zero_effect_MAE_m')})
        agg[sp+':'+mech]=item
    out.mkdir(parents=True,exist_ok=False);res=dict(scope='FROZEN_EXISTING_FACTUAL_MODEL_ON_ORACLE_SIM_STATE_AND_LOGGED_EGO_QUERY_REVIEW_ONLY' if model is not None else 'EXACT_SOURCE_REPLAY_AND_HORIZON_COVERAGE_ONLY',source_sha256=file_sha(p),model_binding=binding,pairs=len(rows),families=len(fam),by_split_mechanism=agg,training_allowed=False,online_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(res,indent=2,allow_nan=False));(out/'pairs.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in results));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--fit',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.source,a.fit,a.output),indent=2))
