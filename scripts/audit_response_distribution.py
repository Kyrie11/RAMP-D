#!/usr/bin/env python3
"""Frozen conditional response probability audit; no new labels or authorization."""
import argparse,json,sys,math
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
import torch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.response_four_layer import source_runs,verify_export,configs,hypothesis_key,PROFILES,HORIZONS,IDS,DT,FILES
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.joint_response_reference import rollout,geometry
from rampd_core.datasets.shared_resource_scenario import ROSTER
from rampd_core.learning.conditional_rea_response import ConditionalREAResponse,features
from train_four_layer_response import empirical_table


def trace(r):
    f=r['frames']; occ=np.array([[z['occupancy'][i] for i in IDS] for z in f],dtype=bool)
    swept=np.array([[z['spans'][i] is not None for i in IDS] for z in f[:-1]],dtype=bool)
    for z in f:
        if any(bool(z['occupancy'][i])!=geometry(ROSTER[i],z['state'][i],0)[0] for i in IDS):raise ValueError('sample geometry mismatch')
    for k,z in enumerate(f[:-1]):
        if z['next_state']!=f[k+1]['state']:raise ValueError('state handoff')
        if any(bool(swept[k,j])!=(geometry(ROSTER[i],z['state'][i],z['actions'][i])[1] is not None) for j,i in enumerate(IDS)):raise ValueError('geometry mismatch')
    if np.any((occ[:-1]|occ[1:]) & ~swept):raise ValueError('swept endpoint inconsistency')
    cmd=[(z['command']['version'],z['command']['direction']) for z in f]; perm=[z['permit'] for z in f]; obs=[tuple(z['observed'][i] for i in IDS) for z in f]
    return dict(motion=np.array([[z['state'][i] for i in IDS[1:]] for z in f[1:]]),occupancy=occ[1:],swept=swept,entry=~occ[:-1]&swept,exit=swept&~occ[1:],command=cmd[1:],permit=perm[1:],observation=obs[1:],initial=(cmd[0],perm[0],obs[0]))


def marks(t,h):
    # Full command version and permit, and all simulated perceived releases.
    # None means no change by H, not no future event.
    return tuple(next(((i+1,x) for i,x in enumerate(t[k][:h]) if x!=v),None) for k,v in zip(('command','permit','observation'),t['initial']))


def sample_rollout(c,wait,prob,noise):
    if noise.shape!=(c['steps'],3) or not np.isfinite(noise).all() or np.any((noise<0)|(noise>=1)):raise ValueError('innovation contract')
    tick=0;profile=PROFILES.index(tuple(c['reaction']))
    def policy(fs):
        nonlocal tick
        v=[True]
        for j,f in enumerate(fs[1:],1):
            q=prob(tuple(f[:9]),j,profile)
            if not math.isfinite(q) or not 0<=q<=1:raise ValueError('invalid response probability')
            v.append(bool(f[1] or noise[tick,j-1]<q))
        tick+=1;return v
    return rollout(**c,wait=wait,policy=policy)


def fair_binary(draws,target):
    """Finite-ensemble Brier correction. With iid draws, plug-in Brier has
    extra MC variance p(1-p)/D. A single known deterministic draw is exact.
    Individual corrected values can be negative; aggregate without clipping.
    """
    x=np.asarray(draws,dtype=float);y=np.asarray(target,dtype=float)
    if x.ndim<1 or x.shape[1:]!=y.shape or not len(x):raise ValueError('ensemble shape')
    q=x.mean(0);plugin=np.square(q-y);fair=plugin-(x.var(0,ddof=1)/len(x) if len(x)>1 else 0.)
    return plugin,fair


def joint_energy(draws,target):
    """RMS-scaled Euclidean joint vector energy score; U-statistic spread.
    Unlike the old coordinatewise score, tests joint path dependence.
    """
    x=np.asarray(draws,dtype=float);y=np.asarray(target,dtype=float)
    if x.shape[1:]!=y.shape or not len(x) or not y.size:raise ValueError('joint energy shape')
    x=x.reshape(len(x),-1);y=y.reshape(-1);scale=np.sqrt(len(y))
    acc=np.linalg.norm(x-y,axis=1).mean()/scale
    if len(x)>1:
        spread=sum(np.linalg.norm(x[i]-x[j]) for i in range(len(x)) for j in range(i))/ (len(x)*(len(x)-1)*scale)
        acc-=spread
    return float(acc)


def score_binary_into(r,k,draws,target):
    plugin,fair=fair_binary(draws,target);target=np.asarray(target,bool)
    r[k+'_Brier']=float(plugin.mean());r[k+'_fair_Brier']=float(fair.mean())
    for name,m in [('positive',target),('negative',~target)]:
        r[k+'_'+name+'_count']=int(m.sum());r[k+'_'+name+'_error_sum']=float(plugin[m].sum())


def scores(ts,ds,h):
    y=np.stack([t['motion'][:h] for t in ts]);x=np.array([[t['motion'][:h] for t in a] for a in ds]);dy=y[1]-y[0];dx=x[:,1]-x[:,0]
    r=dict(draw_ADE_m=float(np.abs(x-y).mean()),mean_ADE_m=float(np.abs(x.mean(0)-y).mean()),draw_pair_delta_MAE_m=float(np.abs(dx-dy).mean()),mean_pair_delta_MAE_m=float(np.abs(dx.mean(0)-dy).mean()),exact_pair_path_fraction=float(np.mean(np.all(x==y,axis=(1,2,3)))),pair_delta_energy_m=float(np.abs(dx-dy).mean()-.5*np.abs(dx[:,None]-dx[None,:]).mean()))
    r['pair_delta_joint_energy_m']=joint_energy(dx,dy)
    for k in ('occupancy','swept','entry','exit'):
        draw=np.array([[t[k][:h] for t in a] for a in ds]);target=np.stack([t[k][:h] for t in ts]);score_binary_into(r,k,draw,target)
        score_binary_into(r,k+'_non_ego',draw[...,1:],target[...,1:])
    for k in ('command','permit','observation'):
        r[k+'_knot_error']=float(np.mean([a[j][k][i]!=ts[j][k][i] for a in ds for j in range(2) for i in range(h)]))
    for k in ('command','permit','observation'):
        # Pair effect is whether the two arms disagree at each knot, not just first mark.
        target=np.array([x!=y for x,y in zip(ts[0][k][:h],ts[1][k][:h])]);draw=np.array([[x!=y for x,y in zip(a[0][k][:h],a[1][k][:h])] for a in ds]);q=draw.mean(0)
        score_binary_into(r,k+'_paired_effect',draw,target);r[k+'_true_effect_fraction']=float(target.mean());r[k+'_predicted_effect_fraction']=float(q.mean())
        r[k+'_full_path_exact_fraction']=float(np.mean([a[j][k][:h]==ts[j][k][:h] for a in ds for j in range(2)]))
    r['joint_first_signature_hit_fraction']=float(np.mean([marks(a[j],h)==marks(ts[j],h) for a in ds for j in range(2)]));r['paired_signature_hit_fraction']=float(np.mean([tuple(marks(t,h) for t in a)==tuple(marks(t,h) for t in ts) for a in ds]));return r


def public_partition(truth,cut):
    # Exact position history + own observed release: hypothetical public proxy.
    def key(r):return tuple((tuple(f['state'][i] for i in IDS),f['observed']['e']) for f in r['frames'][:cut+1])
    groups=Counter(map(key,truth));n=len(truth)
    return dict(classes=len(groups),mean_remaining_hypotheses=sum(v*v for v in groups.values())/n,mean_entropy_nats=sum(v*math.log(v) for v in groups.values())/n)


def episode_scope(rows):
    counts=Counter();durations=Counter()
    for e in rows:
        f=e['at_risk_features'][0];s=e['split'];counts[s+':episodes']+=1
        counts[s+':entry_gate_at_onset']+=int(f[7]>0)
        counts[s+':outside_no_entry_at_onset']+=int(f[6]==0 and f[7]==0)
        counts[s+':occupied_at_onset']+=int(f[6]>0)
        counts[s+':previous_move_at_onset']+=int(f[1]>0)
        counts[s+':perceived_own_release_at_onset']+=int(f[8]>0)
        durations[s+':'+str(e['observed_risk_steps'])]+=1
    return dict(counts=dict(counts),risk_duration_ticks=dict(durations),scope='DECLARED_ELIGIBILITY_NOT_HUMAN_RULE_REACTION')


def run(source,receipt,labels,fit,out,draws=8,seed=701):
    if draws<2:raise ValueError('at least two draws')
    torch.set_num_threads(1);g=source_runs(source,receipt);es,_=verify_export(source,receipt,labels,g)
    report=json.loads((fit/'summary.json').read_text());ckpath=fit/'weights.pt'
    if report['weights_sha256']!=file_sha(ckpath) or report['source_label_summary_sha256']!=file_sha(labels/'summary.json') or report['checkpoint_replay_match'] is not True:raise ValueError('checkpoint binding')
    ck=torch.load(ckpath,map_location='cpu',weights_only=True)
    if ck['scope']!='DECLARED_CONDITIONAL_REA_ONLY' or ck['source_hashes']!={n:file_sha(source/n) for n in FILES}:raise ValueError('checkpoint source')
    model=ConditionalREAResponse();model.load_state_dict(ck['state']);model.eval();table,_=empirical_table([e for e in es if e['split']=='training'])
    if not torch.equal(ck['empirical'],table):raise ValueError('empirical table mismatch')
    @lru_cache(maxsize=100000)
    def neural(f,j,p):
        with torch.no_grad():return float(model(features(f,j,p)).sigmoid())
    def empirical(f,j,p):return float(table[p+1,j,round(f[0]*10)])
    rng=np.random.default_rng(seed);rows=[];partitions=[]
    for f in range(6,9):
        for w in (0,8):
            truth=[g[f,w,hypothesis_key(c)] for c in configs(f)];partitions.append(dict(family=f,wait=w,cutoffs={str(k):public_partition(truth,k) for k in (0,8,30,60,119)}))
        for c in configs(f):
            ts=[trace(g[f,w,hypothesis_key(c)]) for w in (0,8)];noise=rng.random((draws,c['steps'],3));q=dict(family=f,hypothesis=list(hypothesis_key(c)),metrics={})
            for name,prob in [('neural_sample',neural),('profile_age_sample',empirical)]:
                ds=[[trace(sample_rollout(c,w,prob,z)) for w in (0,8)] for z in noise];q['metrics'][name]={str(h):scores(ts,ds,h) for h in HORIZONS}
            exact=[[trace(model.generate_world(c,w,policy='exact')) for w in (0,8)]];q['metrics']['exact']={str(h):scores(ts,exact,h) for h in HORIZONS};rows.append(q)
    avg={n:{str(h):{k:float((np.sum if k.endswith(('_count','_error_sum')) else np.mean)([r['metrics'][n][str(h)][k] for r in rows])) for k in rows[0]['metrics'][n][str(h)]} for h in HORIZONS} for n in rows[0]['metrics']}
    for by_h in avg.values():
        for z in by_h.values():
            for key in list(z):
                if key.endswith('_positive_count'):
                    prefix=key[:-len('_positive_count')];p=z[key];n=z[prefix+'_negative_count']
                    z[prefix+'_positive_Brier']=z[prefix+'_positive_error_sum']/p if p else None
                    z[prefix+'_negative_Brier']=z[prefix+'_negative_error_sum']/n if n else None
    result=dict(score_version='V2_FINITE_ENSEMBLE_FAIR_AND_JOINT_ENERGY',scope='DECLARED_STOCHASTIC_CONDITIONAL_AUDIT_NOT_REAL_WORLD_OR_PUBLIC_PREDICTOR',draws=draws,seed=seed,pairs=len(rows),dt_s=DT,source_label_summary_sha256=file_sha(labels/'summary.json'),weights_sha256=file_sha(ckpath),episode_counts=dict(Counter(e['split']+':'+e['termination'] for e in es)),episode_scope=episode_scope(es),metrics=avg,public_proxy_partitions=partitions,training_allowed=False,formal_sc=False,online_allowed=False,physical_authorization=False)
    out.mkdir(parents=True,exist_ok=False);(out/'per_pair.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','audit-receipt','labels','fit','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--draws',type=int,default=8);p.add_argument('--seed',type=int,default=701);a=p.parse_args();print(json.dumps(run(a.source,a.audit_receipt,a.labels,a.fit,a.output,a.draws,a.seed)['metrics'],indent=2))
