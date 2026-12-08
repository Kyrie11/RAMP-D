#!/usr/bin/env python3
"""Diagnostics from materialized targets only. No permission promotion.
Factual speed views use initial speed as a weak input; crossing follows generated
non-ego state with prescribed logged ego candidate and frozen initial lane axes.
Not full REA, not a causal estimator for real driving, no dev tuning.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import average_precision_score,brier_score_loss,log_loss
from shapely.geometry import Polygon
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from audit_portable_scoped import crossing_stats,factual_extra
from audit_scoped_release import factual_stats,rows
from rampd_core.datasets.factual_dataset import file_sha
from export_sumo_crossing_views import footprint

def speed_diagnostic(d):
    factual_extra(d);factual_stats(d);sets={s:[] for s in ('training','validation')}
    for s in sets:
        for r in rows(d/(s+'.jsonl')):
            for a in r['actors']:
                v=a['terminal_recorded_speed_change'];p=a['last_window_path_speed']
                if v is not None and p is not None:sets[s].append([v['initial_mps'],int(v['drop_ge_1mps']),int(p['drop_ge_1mps'])])
    X,Y=[np.array(sets[k]) for k in ('training','validation')];out={}
    for j,name in [(1,'terminal_recorded'),(2,'path_average')]:
        m=LogisticRegression(max_iter=500).fit(X[:,:1],X[:,j]);q=m.predict_proba(Y[:,:1])[:,1];prior=np.full(len(Y),X[:,j].mean());y=Y[:,j]
        def score(p):return dict(AP=float(average_precision_score(y,p)),Brier=float(brier_score_loss(y,p)),NLL=float(log_loss(y,p,labels=[0,1])))
        out[name]=dict(train=len(X),dev=len(Y),train_positives=int(X[:,j].sum()),dev_positives=int(y.sum()),prior=score(prior),initial_speed=score(q))
    return out

def features(p,v,ego_info):
    # Local junction-centred position, fixed initial lane axes; scalar along-route coordinate.
    # p/v are (3,) arrays: ego, cross, follow. No future non-ego states.
    e=np.broadcast_to(p[0],(2,));ev=np.broadcast_to(v[0],(2,));u=p[1:];w=v[1:];lead=np.array([100.,p[1]-p[2]-4.5]);lv=np.array([8.,v[1]]);near=np.exp(-(u/12)**2);follower=np.array([0.,1.]);base=[w/8,u.clip(-50,50)/50,np.tanh(lead/10), (lv-w)/8,near,follower,near*w/8]
    if ego_info:base += [e.clip(-50,50)/50,ev/8,np.exp(-(e/12)**2),near*np.exp(-(e/12)**2),near*(e<0),near*(e>0)]
    return np.stack(base,-1)

def states(r,a):
    xy=np.asarray(a['center_xy_m']);v=np.asarray(a['speed_mps']);h=np.asarray(a['heading_deg']);a0=np.radians(h[0]);axis=np.stack([np.sin(a0),np.cos(a0)],-1);center=np.asarray(Polygon(r['resource_polygon_xy']).centroid.coords[0]);p=((xy-center)*axis).sum(-1);lateral=(xy-center)-p[...,None]*axis;return p,v,xy,axis,lateral[0],center,float(np.max(np.linalg.norm(lateral-lateral[0],axis=-1)))

def crossing_diagnostic(d):
    coverage=crossing_stats(d);data=list(rows(d/'pairs.jsonl'));train=[r for r in data if r['split']=='training'];dev=[r for r in data if r['split']=='validation'];models={};res={};plots=[];lat=0.
    for ego_info in (False,True):
        X=[];y=[]
        for r in train:
            for a in r['arms'].values():
                p,v,_,_,_,_,_=states(r,a);X.extend(features(p[k],v[k],ego_info) for k in range(len(p)-1));y.extend((v[1:,1:]-v[:-1,1:])/r['dt_s'])
        X=np.asarray(X);y=np.asarray(y);models['ridge_with_ego' if ego_info else 'ridge_no_ego']=Ridge(alpha=1.).fit(X.reshape(-1,X.shape[-1]),y.reshape(-1))
    for name in ('CV','free_accel','ridge_no_ego','ridge_with_ego'):
        scores=[]
        for r in dev:
            preds={};truth={};ones=[];occs=[];poly=Polygon(r['resource_polygon_xy']);dt=r['dt_s']
            def accel(p,v):
                if name=='CV':return np.zeros(2)
                if name=='free_accel':return np.minimum(2.6,(8-v[1:])/dt)
                return models[name].predict(features(p,v,name=='ridge_with_ego'))
            for arm,a in r['arms'].items():
                p,v,xy,axis,offset,c,l=states(r,a);lat=max(lat,l);n=len(p);pp=np.full_like(p,np.nan);vv=np.full_like(v,np.nan);pp[:,0]=p[:,0];vv[:,0]=v[:,0];pp[0]=p[0];vv[0]=v[0]
                for k in range(n-1):
                    ones.extend(np.abs(np.clip(v[k,1:]+dt*accel(p[k],v[k]),0,8)-v[k+1,1:]))
                    vv[k+1,1:]=np.clip(vv[k,1:]+dt*accel(pp[k],vv[k]),0,8);pp[k+1,1:]=pp[k,1:]+dt*vv[k+1,1:]
                q=c+offset+pp[...,None]*axis;truth[arm]=xy[:,1:];preds[arm]=q[:,1:];oc=[]
                for k in range(n):
                    oc.append([footprint(dict(front_xy=(q[k,i]+2.25*axis[i]).tolist(),angle_deg=a['heading_deg'][0][i],length_m=4.5,width_m=1.8,speed_mps=vv[k,i]))[1].intersects(poly) for i in (1,2)])
                oc=np.asarray(oc);occs.extend((oc!=np.asarray(a['occupancy'])[:,1:]).ravel())
            delta=(preds['B']-preds['A'])-(truth['B']-truth['A']);err=np.concatenate([np.linalg.norm(preds[k]-truth[k],axis=-1).ravel() for k in ('A','B')]);scores.append(dict(seed=r['seed'],one_step_speed_MAE=float(np.mean(ones)),rollout_position_MAE=float(err.mean()),paired_delta_MAE=float(np.linalg.norm(delta,axis=-1).mean()),sampled_occupancy_error_nominal_geometry=float(np.mean(occs))))
            plots.append(dict(model=name,seed=r['seed'],dt=dt,truth={k:v.tolist() for k,v in truth.items()},prediction={k:v.tolist() for k,v in preds.items()}))
        res[name]=scores
    return dict(scope='TWO_TRAIN_SEEDS_ONE_DEV_SEED_STRAIGHT_AXES_CONDITIONAL_QUERY_DIAGNOSTIC_ONLY',train_seeds=[r['seed'] for r in train],dev_seeds=[r['seed'] for r in dev],max_dev_lateral_change_m=lat,metrics=res),plots

def run(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=False);cross,p=crossing_diagnostic(root/'crossing');s=dict(scope='MATERIALIZED_LABEL_SIGNAL_DIAGNOSTIC_NO_TRAINING_RELEASE',factual_speed=speed_diagnostic(root/'factual_views'),crossing=cross,source_hashes={k:file_sha(root/k/'summary.json') for k in ('factual_views','crossing')},training_allowed=False,online_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False));(out/'crossing_predictions.json').write_text(json.dumps(p,allow_nan=False));return s
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.root,a.output))
