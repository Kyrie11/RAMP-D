#!/usr/bin/env python3
"""Declared observation filter + future held-out suffix scores. No hard-support pruning.
Truth is used to simulate observations up to cutoff and score future, never select
proposal paths. Known exact response is a structural comparator, not learned REA.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.response_four_layer import source_runs,configs,hypothesis_key,IDS,DT,FILES
from rampd_core.datasets.joint_response_reference import rollout
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.learning.public_world_filter import PublicWorldFilter,emission_loglik,position_mismatch

CUTS=(0,8,30,60)
REGIMES=('no_observation','own_release_only','partial_noisy')

def arrays(paths):
    p=np.array([[[z['state'][i] for i in IDS] for z in r['frames']] for r in paths],float)
    o=np.array([[z['observed']['e'] for z in r['frames']] for r in paths],object)
    occ=np.array([[[z['occupancy'][i] for i in IDS] for z in r['frames']] for r in paths],bool)
    # Forecast proxy, NOT authorization or a verified task window.
    opportunity=np.array([[z['permit']=='A' and not any(z['occupancy'].values()) for z in r['frames']] for r in paths],bool)
    command=np.array([[['RED','A','B'].index(z['command']['direction']) for z in r['frames']] for r in paths])
    return p,o,occ,opportunity,command

def suffix_scores(w,truth,cut,p,occ,opp,cmd):
    r={}
    for h in (8,30,59):
        sl=slice(cut+1,min(cut+h+1,p.shape[1]));n=sl.stop-sl.start
        if n<=0:continue
        xy=p[:,sl,1:];q=np.einsum('w,wta->ta',w,xy)
        c=np.einsum('w,wta->ta',w,occ[:,sl,1:]);a=w@opp[:,sl];z=np.einsum('w,wtc->tc',w,np.eye(3)[cmd[:,sl]])
        r[str(h)]=dict(knots=n,mean_motion_MAE_m=float(np.abs(q-xy[truth]).mean()),occupancy_Brier=float(np.square(c-occ[truth,sl,1:]).mean()),opportunity_Brier=float(np.square(a-opp[truth,sl]).mean()),opportunity_positive_knots=int(opp[truth,sl].sum()),command_Brier=float(np.square(z-np.eye(3)[cmd[truth,sl]]).sum(-1).mean()))
    return r

def run(source,receipt,out,seed=811,sigma=.5,receipt_error=.02):
    g=source_runs(source,receipt);rng=np.random.default_rng(seed);rows=[]
    for family in range(6,9):
        for wait in (0,8):
            cs=configs(family);paths=[rollout(**c,wait=wait) for c in cs];ids=[str(hypothesis_key(c)) for c in cs]
            p,o,occ,opp,cmd=arrays(paths);truths=[g[family,wait,hypothesis_key(c)] for c in cs]
            if paths!=truths:raise ValueError('reference paths differ')
            N=len(paths);prior=np.full(N,1/N)
            for j in range(N):
                # Common noise across observation-regime comparisons.
                noise=rng.normal(0,sigma,p.shape[1:]); flips=rng.random(p.shape[1]); wrong=rng.integers(0,2,p.shape[1]);
                for regime in REGIMES:
                    f=PublicWorldFilter(ids,prior);nll=0.
                    for k in range(max(CUTS)+1):
                        obs=p[j,k]+noise[k];mask=np.zeros(len(IDS),bool)
                        if regime=='partial_noisy':
                            # Declared sensor dropout independent of the hidden world.
                            mask[:]=[True,k%4!=0,k%3==0,False]
                        received=regime!='no_observation' and k%5!=3
                        token=o[j,k]
                        if flips[k]<receipt_error:token=[v for v in (None,'A','B') if v!=token][wrong[k]]
                        ll=emission_loglik(p[:,k],o[:,k],obs,mask,token,received,sigma=sigma,receipt_error=receipt_error)
                        nll-=f.update(k,ll)
                        if k not in CUTS:continue
                        w=f.weights
                        rows.append(dict(family=family,wait=wait,truth_index=j,regime=regime,cutoff_tick=k,truth_mass=float(w[j]),entropy=float(-(w[w>0]*np.log(w[w>0])).sum()),proposal_count=len(f.ids),prefix_observation_NLL=nll,forecast=suffix_scores(w,j,k,p,occ,opp,cmd)))
    summary={}
    for regime in REGIMES:
        summary[regime]={}
        for cut in CUTS:
            z=[r for r in rows if r['regime']==regime and r['cutoff_tick']==cut]
            summary[regime][str(cut)]=dict(cases=len(z),mean_truth_mass=float(np.mean([r['truth_mass'] for r in z])),mean_entropy=float(np.mean([r['entropy'] for r in z])),forecast={h:{k:float(np.mean([r['forecast'][h][k] for r in z])) for k in z[0]['forecast'][h]} for h in z[0]['forecast']})
    # Open-model stress: observations from a deliberately unseen response law,
    # not extra independent validation data. Same filter cannot explain every
    # trajectory; monitor raw residuals across ALL represented proposals.
    stress=[];rng2=np.random.default_rng(seed+1)
    for family in (6,7,8):
        for wait in (0,8):
            cs=configs(family);bank=[rollout(**c,wait=wait) for c in cs];p,o,_,_,_=arrays(bank);ids=[str(hypothesis_key(c)) for c in cs]
            for mech in ('known_reference','unseen_long_wait'):
                c=dict(cs[0]);
                if mech=='unseen_long_wait':c['reaction']=[0,12,16,22]
                truth=rollout(**c,wait=wait);y,obs,_,_,_=arrays([truth]);f=PublicWorldFilter(ids,np.full(len(ids),1/len(ids)));flags=[]
                for k in range(61):
                    mask=np.array([True,k%4!=0,k%3==0,False]);v=y[0,k]+rng2.normal(0,sigma,len(IDS));q=position_mismatch(p[:,k],v,mask,sigma=sigma)
                    if q['flag']:flags.append(k)
                    f.update(k,emission_loglik(p[:,k],o[:,k],v,mask,obs[0,k],True,sigma=sigma,receipt_error=receipt_error))
                stress.append(dict(family=family,wait=wait,mechanism=mech,flagged_ticks=len(flags),first_flag_tick=flags[0] if flags else None,posterior_top_weight=float(f.weights.max()),proposal_count=len(f.ids)))
    out.mkdir(parents=True,exist_ok=False);(out/'rows.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));report=dict(scope='DECLARED_EXACT_MECHANISM_FIXED_PREFIX_FILTER_NOT_OPERATIONAL_REA',source_hashes={n:file_sha(source/n) for n in FILES},audit_sha256=file_sha(receipt),seed=seed,dt_s=DT,sigma_m=sigma,receipt_error=receipt_error,heldout_families=[6,7,8],hard_support_unchanged=True,unrepresented_probability_mass=None,formal_sc=False,training_allowed=False,online_allowed=False,results=summary,out_of_bank_stress=stress);(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for regime in REGIMES:
        q=summary[regime];ax[0].plot(np.array(CUTS)*DT,[q[str(c)]['mean_entropy'] for c in CUTS],marker='o',label=regime);ax[1].plot(np.array(CUTS)*DT,[q[str(c)]['forecast']['30']['opportunity_Brier'] for c in CUTS],marker='o',label=regime)
    for a,title in zip(ax,('Posterior entropy (nats)','Next 15 s opportunity Brier')):a.set(xlabel='Cutoff (s)',ylabel=title);a.legend(fontsize=8)
    fig.savefig(out/'filter.png',dpi=150);plt.close(fig);return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--audit-receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=811);p.add_argument('--sigma',type=float,default=.5);p.add_argument('--receipt-error',type=float,default=.02);a=p.parse_args();print(json.dumps(run(a.source,a.audit_receipt,a.output,a.seed,a.sigma,a.receipt_error)['results'],indent=2))
