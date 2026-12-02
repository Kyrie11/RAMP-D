#!/usr/bin/env python3
"""V3 bounded review training. Offline oracle is not an online input. Train-only
history-matched path library is a statistical conditional proposal, NOT a full
world generator or a calibrated support-complete distribution.
"""
import argparse,json,sys,math,copy
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.response_path import SCHEMA
from rampd_core.datasets.response_clock import POLICY,sampled_condition_span,window_clock
from rampd_core.datasets.response_evidence import support_outcome
from rampd_core.learning.response_hazard import support_nll,hazard_log_mass,ResponseHazard
from rampd_core.learning.reversible_response import ReversibleResponse,mix_path_mass,ProtectedHistoryResponse
from rampd_core.learning.response_distribution_review import distribution_review
from audit_response_evidence import load,metrics,ap
from rampd_core.datasets.factual_dataset import file_sha

# Fixed per-candidate channels, independent of realized future follower state.
def encode(row):
    if row['schema']!=SCHEMA:raise ValueError('v3 only')
    z=row['inputs'];leads=z['leader_candidates'];q=leads[0] if leads else {};hist=z['history'];lh=q.get('history',{});ref=row['offline_reference'];paths=ref['leader_paths'];a=ref['targets']['first_sampled_start']['allowed'];y=support_outcome(ref['targets']['first_sampled_start']);H=len(a)-1
    if H!=30 or len(row['sample_times'])!=H+1 or row['sample_times'][0]!=row['cutoff']:raise ValueError('fixed horizon')
    if row.get('clock_review',{}).get('policy')!=POLICY or not window_clock(row['sample_times'],0,H)['accepted']:raise ValueError('regenerate labels under current clock policy')
    def scaled(x,scale):return [0.,0.] if x is None else [float(np.clip(x/scale,-3,3)),1.]
    static=[float(bool(leads)),float(bool(q.get('shared_lane_hypotheses'))),min(len(leads),4)/4,float(z['leader_candidates_truncated']),min(len(z['lane_hypotheses']),4)/4,float(z['lane_candidates_truncated'])]+scaled(q.get('projected_gap_m'),35)+scaled(q.get('relative_speed_mps'),10)+scaled(hist.get('stationary_age_lower_s'),3)+[float(hist.get('age_left_censored',False))]+scaled(hist.get('speed_mps'),.3)+scaled(hist.get('accel_proxy_mps2'),2)+scaled(hist.get('history_motion_m'),.5)+scaled(lh.get('speed_mps'),5)+scaled(lh.get('accel_proxy_mps2'),2)+scaled(lh.get('history_motion_m'),1)
    age=hist.get('stationary_age_lower_s') or 0.;meta=dict(long_wait=age>=.8,wait_2s=age>=2.,wait_3s=age>=3.)
    if [p['actor_id'] for p in paths]!=[p['actor_id'] for p in leads] or any(len(p['samples'])!=H+1 for p in paths):raise ValueError('leader roster')
    dynamic=encode_leader_paths([p['samples'][:H] for p in paths],H)
    # Tick zero is a cutoff-only geometric quantity. Check source replay.
    if not np.array_equal(dynamic[0],encode_anchor(row)):
        raise ValueError('anchor/path mismatch')
    # Anchor is public logged proxy. Oracle future sequences excluded from static.
    meta['leader']=bool(leads);meta['stopped_leader']=bool(leads and (leads[0]['history']['speed_mps'] is not None and leads[0]['history']['speed_mps']<.3));return static,dynamic,a,y,meta

def encode_leader_paths(paths,H):
    dynamic=np.zeros((H,4*9),dtype=np.float32)
    for i,vals in enumerate(paths):
        if i>=4 or len(vals)!=H:raise ValueError('leader cap/clock')
        ages=sampled_condition_span([v['opening_proxy'] if v is not None else None for v in vals])
        for j,v in enumerate(vals):
            if v is None:continue
            def scale(z,s):return 0. if z is None else float(np.clip(z/s,-3,3))
            dynamic[j,i*9:(i+1)*9]=[1.,float(v['related']),scale(v['gap_m'],35),scale(v['opening_m'],5),scale(v['longitudinal_speed_mps'],10),float(v['opening_proxy'] is True),float(v['opening_proxy'] is not None),ages[j]/3.,float(v['longitudinal_speed_mps'] is not None)]
    return dynamic


def encode_anchor(row):
    # No offline_reference or future timestamp reads.
    return encode_leader_paths([[q['anchor_condition']] for q in row['inputs']['leader_candidates']],1)[0]


def encode_signal_oracle(row):
    # These are recorded lane states, NOT actor awareness/ego observations.
    H=30;paths=row['offline_reference']['signal_paths'];ids=row['inputs']['lane_hypotheses']
    if [p['lane_id'] for p in paths]!=ids or len(paths)>4 or any(len(p['samples'])!=H+1 for p in paths):raise ValueError('signal roster/clock')
    d=np.zeros((H,4*3),dtype=np.float32)
    for i,p in enumerate(paths):
        v=p['samples'][:H];ages=sampled_condition_span(v)
        for j,a in enumerate(v):d[j,3*i:3*i+3]=[float(a is not None),float(a is True),ages[j]/3.]
    return d


def threshold_report(y,p):
    # Fixed predeclared thresholds; not validation-based tuning.
    m=y>=0;y=y[m];p=p[m];pos=int(y.sum());neg=len(y)-pos
    out=[]
    for threshold in (.05,.1,.2,.3,.5,.7,.9):
        tp=int(((p>=threshold)&(y==1)).sum());fp=int(((p>=threshold)&(y==0)).sum())
        out.append(dict(threshold=threshold,TP=tp,FP=fp,FN=pos-tp,TN=neg-fp,recall=tp/pos if pos else None,precision=tp/(tp+fp) if tp+fp else None))
    return out

def paired_bootstrap(y,p,q,sids,seed=17,n=200):
    """Resample entire scenes, not windows; difference AP(p)-AP(q)."""
    roster=sorted(set(sids));
    if not roster:return dict(replicates=0,lo=None,hi=None)
    groups={s:np.flatnonzero(sids==s) for s in roster};rng=np.random.default_rng(seed);ds=[]
    for _ in range(n):
        ix=np.concatenate([groups[s] for s in rng.choice(roster,len(roster),replace=True)]);m=y[ix]>=0;ix=ix[m]
        if len(ix) and y[ix].sum():ds.append(ap(y[ix],p[ix])-ap(y[ix],q[ix]))
    return dict(replicates=len(ds),lo=float(np.quantile(ds,.025)) if ds else None,hi=float(np.quantile(ds,.975)) if ds else None)

def library_paths(x,anchor,tr,va,meta,k=8):
    """K nearest historical rows, at most one per source scene per query.
    Train-only path library; no labels or validation future read. Matching
    on cutoff feature vector, with matching candidate count. These are abstract
    conditional paths, not generated trajectories or permission statements."""
    tr_ids=tr.tolist();result=[]
    # only select from same number of candidates, so padding masks have meaning.
    valid=anchor[:,::9]>0;tx=x[tr];scale=tx.std(0).clamp_min(.1);z=x/scale
    for chunk in va.split(128):
        dist=torch.cdist(z[chunk],z[tr]);dist=dist.masked_fill((valid[chunk,None,:]!=valid[tr][None,:,:]).any(-1),torch.inf)
        for i,ds in zip(chunk.tolist(),dist):
            # torch.topk all sorted avoids row-order selection of ties
            order=torch.argsort(ds,stable=True).tolist();chosen=[];seen=set()
            for j in order:
                t=tr_ids[j];s=meta[t]['scenario_id']
                if not torch.isfinite(ds[j]) or s in seen or s==meta[i]['scenario_id']:continue
                chosen.append(t);seen.add(s)
                if len(chosen)==k:break
            if not chosen:result.append(None);continue
            result.append(chosen)
    return result

def run(path,summary,out,epochs=8,max_rows=60000,protected=False):
    source_summary=json.loads(summary.read_text());expected=source_summary['output_sha256'];rows,schema=load(path,expected,None,max_rows)
    if source_summary.get('clock_policy')!=POLICY:raise ValueError('regenerate labels under current clock policy')
    if epochs<1:raise ValueError('positive epochs required')
    if schema!=SCHEMA:raise ValueError('v3 only')
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);r=[encode(v) for v in rows];x=torch.tensor(np.array([v[0] for v in r]),dtype=torch.float32);dyn=torch.tensor(np.array([v[1] for v in r]));a=torch.tensor([v[2] for v in r],dtype=torch.bool);y=np.array([-1 if v[3] is None else v[3] for v in r]);meta=[dict(v[4],scenario_id=row['scenario_id']) for v,row in zip(r,rows)];tr=torch.tensor([i for i,v in enumerate(rows) if v['split']=='training' and not all(r[i][2])]);va=torch.tensor([i for i,v in enumerate(rows) if v['split']=='validation']);
    if not len(tr) or not len(va):raise ValueError('empty split')
    # IMPORTANT: library selection uses public anchor geometry only, not future.
    anchor=torch.tensor(np.array([encode_anchor(v) for v in rows]));signal=torch.tensor(np.array([encode_signal_oracle(v) for v in rows]));library_train=torch.tensor([i for i,v in enumerate(rows) if v['split']=='training']);lib=library_paths(x,anchor,library_train,va,meta);available=np.array([v is not None for v in lib]);H=dyn.shape[1];t=torch.arange(H,dtype=torch.float32)[None,:,None]/H;xx=torch.cat((x[:,None,:].expand(-1,H,-1),t.expand(len(x),-1,-1)),dim=-1)
    vy=y[va.numpy()];sids=np.array([meta[i]['scenario_id'] for i in va.tolist()]);masks={k:np.array([meta[i][k] for i in va.tolist()]) for k in ('leader','stopped_leader','long_wait','wait_2s','wait_3s')};res=[]
    for seed in (7,17,27):
        pred={};losses={}; distributions={}
        for kind in ('no_history','history','recurrent_history','reversible_oracle','signal_oracle','joint_oracle')+(('protected_oracle',) if protected else ()):
            torch.manual_seed(seed);z=xx.clone()
            # public feature order inherited from v2 features(): remove age,
            # censoring, acceleration, motion, leader history; retain current speed.
            if kind=='no_history':z[:,:,10:13]=0;z[:,:,15:19]=0;z[:,:,21:25]=0
            recurrent=kind not in ('no_history','history')
            # Same recurrent parameter size for all four GRU ablations.
            d=torch.cat((dyn if kind in ('reversible_oracle','joint_oracle','protected_oracle') else torch.zeros_like(dyn),signal if kind in ('signal_oracle','joint_oracle') else torch.zeros_like(signal)),dim=-1) if recurrent else None
            model=ReversibleResponse(x.shape[-1],dyn.shape[-1]+signal.shape[-1]) if recurrent else ResponseHazard(z.shape[-1])
            # Same train-only rare-event initialization for all candidates.
            # Rough horizon prevalence is an initialization, not a censoring correction.
            ty=y[tr.numpy()];known=ty>=0;rate=(float(ty[known].sum())+1)/(int(known.sum())+2);h0=1-(1-rate)**(1/H);last=model.base[-1] if recurrent else model.net[-1]
            torch.nn.init.zeros_(last.weight);torch.nn.init.constant_(last.bias,math.log(h0/(1-h0)))
            if kind=='protected_oracle':model=ProtectedHistoryResponse(history_model,x.shape[-1],dyn.shape[-1]+signal.shape[-1])
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.003)
            def f(ids):return model(x[ids],d[ids]) if recurrent else model(z[ids])
            for _ in range(epochs):
                for ids in tr[torch.randperm(len(tr))].split(256):
                    loss,n=support_nll(f(ids),a[ids]);opt.zero_grad();loss.backward();opt.step()
            if kind=='history':history_model=copy.deepcopy(model)
            if kind=='protected_oracle' and any(not torch.equal(p,q) for p,q in zip(model.history.parameters(),history_model.parameters())):raise AssertionError('history weights changed')
            torch.save({'state_dict':model.state_dict(),'kind':kind,'seed':seed,'static_dim':x.shape[-1],'dynamic_dim':dyn.shape[-1]+signal.shape[-1],'source_sha256':expected,'review_only':True},out/f'{kind}_{seed}.pt')
            with torch.no_grad():
                logits=f(va);loss,n=support_nll(logits,a[va]);distributions[kind]=hazard_log_mass(logits).exp().numpy();pred[kind]=-torch.expm1(hazard_log_mass(logits)[:,0]).numpy();losses[kind]=float(loss) if loss is not None else None
                if kind in ('reversible_oracle','protected_oracle'):
                    # No future validation fields are used here. Proposed abstract
                    # path is borrowed from training data; replace tick 0 with query anchor.
                    vals=[]; masses=[]
                    for q,inds in zip(va.tolist(),lib):
                        if inds is None:vals.append(float('nan'));masses.append(np.full(H+1,np.nan));continue
                        p=dyn[inds].clone();p[:,0]=anchor[q]
                        # Re-anchor abstract neighbor gap increments to the query.
                        # This is still not a physically integrated multi-actor world.
                        for j in range(4):
                            u=p[:,:,9*j:9*j+9]
                            if not anchor[q,9*j]:
                                u.zero_();continue
                            u[:,:,2]=(u[:,0:1,2]+u[:,:,3]*(5/35)).clamp(-3,3)*u[:,:,0]
                            for c in range(len(inds)):
                                av=[None if not v[6] else bool(v[5]) for v in u[c].tolist()];u[c,:,7]=torch.tensor(sampled_condition_span(av))/3.
                        l=model(x[q:q+1].expand(len(inds),-1),torch.cat((p,torch.zeros((len(inds),H,signal.shape[-1]),dtype=p.dtype)),dim=-1));v=hazard_log_mass(l).exp();m=v.mean(0);vals.append(float(m[1:].sum()));masses.append(m.numpy())
                    key='history_matched_proposal' if kind=='reversible_oracle' else 'protected_proposal';pred[key]=np.array(vals);distributions[key]=np.array(masses)
        for kind,p in pred.items():
            mask=np.isfinite(p);r0=dict(seed=seed,kind=kind,metrics=metrics(vy[mask],p[mask]),subgroups={k:metrics(vy[m&mask],p[m&mask]) for k,m in masks.items()},masked_nll=losses.get(kind),same_available_cohort=metrics(vy[available&mask],p[available&mask]),available=int(mask.sum()),threshold_sweep=threshold_report(vy[mask],p[mask]));r0['scene_bootstrap_AP_delta_vs_history']=paired_bootstrap(vy[mask],p[mask],pred['history'][mask],sids[mask]);r0['distribution_review']=distribution_review(distributions[kind][mask],a[va].numpy()[mask]) if mask.any() else None;res.append(r0);print(r0,flush=True)
    result=dict(scope='V3_REVIEW_ONLY_CONDITION_PROPOSAL_NOT_PHYSICAL_WORLD',clock_policy=POLICY,source_sha256=expected,rows=len(rows),train_informative=len(tr),validation_rows=len(va),proposal_available=int(available.sum()),validation_previously_inspected=True,results=res,formal_sc=False,training_allowed=False,online_allowed=False);(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--labels',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=8);p.add_argument('--max-rows',type=int,default=60000);p.add_argument('--protected-history',action='store_true');a=p.parse_args();run(a.labels,a.summary,a.output,a.epochs,a.max_rows,a.protected_history)
