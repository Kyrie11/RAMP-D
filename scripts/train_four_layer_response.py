#!/usr/bin/env python3
"""Train the scoped conditional REA hazard and public world prior. No Native.
All paired path targets and all proposal paths retain the same actor roster.
Training uses families 0..5 only; 6..8 are fixed development holdout.
"""
import argparse,json,sys,math
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
import torch
import torch.nn.functional as F
from rampd_core.datasets.response_four_layer import (source_runs,verify_export,configs,hypothesis_key,HORIZONS,DT,PROFILES,path_targets)
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.learning.conditional_rea_response import ConditionalREAResponse,features


def episode_data(rows):
    return (torch.cat([features(e['at_risk_features'],e['actor_index'],e['profile_hypothesis']) for e in rows]),torch.tensor([y for e in rows for y in e['target']],dtype=torch.float32))


def empirical_table(rows):
    count=torch.zeros(4,4,11);hits=count.clone()
    for e in rows:
        for x,y in zip(e['at_risk_features'],e['target']):
            t=round(x[0]*10);p=e['profile_hypothesis']+1;j=e['actor_index']
            for i,k in ((0,0),(p,j)):
                count[i,k,t]+=1;hits[i,k,t]+=y
    return (hits+1)/(count+2),count


def hazard_metrics(p,y):
    return dict(risk_steps=len(y),events=int(y.sum()),Brier=float((p-y).square().mean()),NLL=float(F.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y)),accuracy=float(((p>=.5)==y.bool()).float().mean()))


def first_mark(rows,h,initial,field):
    # zero = no observed change within this finite horizon, not no future event.
    value=initial[field]
    for k,x in enumerate(rows[:h],1):
        if x[field]!=value:
            state=x[field]['direction'] if field=='command' else x[field][0]
            return 1+3*(k-1)+{None:0,'RED':0,'A':1,'B':2}[state]
    return 0


def arrays(groups,generated=None):
    """family x arm x world x time x actor. No outcome in public input."""
    data={k:[] for k in ('motion','occupancy','entry','exit','event','observation','marks')}
    for f in range(9):
        arms={k:[] for k in data}
        for w in (0,8):
            world={k:[] for k in data}
            for c in configs(f):
                key=f,w,hypothesis_key(c);r=groups[key] if generated is None else generated[key];p=path_targets(r);init=dict(command=r['frames'][0]['command'],perception=[r['frames'][0]['observed'][i] for i in ('e','a','b','c')]);mark=[]
                for h in HORIZONS:
                    e=first_mark(p,h,init,'command')
                    ego0=init['perception'][0];o=0
                    for t,z in enumerate(p[:h],1):
                        if z['perception'][0]!=ego0:o=1+3*(t-1)+{None:0,'A':1,'B':2}[z['perception'][0]];break
                    mark.append(e*(1+3*h)+o)
                world['marks'].append(mark)
                for k,field in [('motion','progress'),('occupancy','occupancy'),('entry','entry'),('exit','exit')]:world[k].append([z[field][1:] for z in p])
                world['event'].append([{'RED':0,'A':1,'B':2}[z['command']['direction']] for z in p]);world['observation'].append([[{None:0,'A':1,'B':2}[v] for v in z['perception']] for z in p])
            for k in data:arms[k].append(world[k])
        for k in data:data[k].append(arms[k])
    out={k:torch.tensor(v,dtype=torch.long if k in ('event','observation','marks') else torch.float32) for k,v in data.items()}
    for k in ('event','observation'):out[k]=F.one_hot(out[k],3).float()
    return out


def predicted(model,groups,policy,table):
    # Build candidates using only explicit hypothetical configuration and initial query.
    return {(f,w,hypothesis_key(c)):model.generate_world(c,w,policy=policy,empirical=table) for f in range(9) for w in (0,8) for c in configs(f)}


def mean(x,p):
    return (x*p.reshape(p.shape[0],1,p.shape[1],*([1]*(x.ndim-3)))).sum(2)


def prior_terms(pred,truth,p,idx):
    """Equal horizon weights, marginal (not individual) paired response loss.
    Event/Observation joint first-mark Brier uses equality kernels; no dense mark table.
    """
    ret={k:[] for k in ('joint','occupancy','event','observation','joint_mark','causal')}
    for j,h in enumerate(HORIZONS):
        x=pred['motion'][idx,:,:,:h];y=truth['motion'][idx,:,:,:h]
        # Energy score with L1 path metric; scale by 45 m to balance terms.
        d=(x[:,:,:,None]-y[:,:,None,:]).abs().mean((-1,-2))/45
        dd=(x[:,:,:,None]-x[:,:,None,:]).abs().mean((-1,-2))/45
        ret['joint'].append((d.mean(-1)*p[:,None]).sum(-1).mean()-.5*(dd*p[:,None,:,None]*p[:,None,None,:]).sum((-1,-2)).mean())
        for k in ('occupancy','event','observation'):
            a=pred[k][idx,:,:,:h];b=truth[k][idx,:,:,:h].mean(2);ret[k].append((mean(a,p)-b).square().mean())
        a=pred['marks'][idx,:,:,j];b=truth['marks'][idx,:,:,j];aa=(a[...,None]==a[:,:,None,:]).float();ab=(a[...,None]==b[:,:,None,:]).float();bb=(b[...,None]==b[:,:,None,:]).float()
        ret['joint_mark'].append(((aa*p[:,None,:,None]*p[:,None,None,:]).sum((-1,-2))-2*(ab.mean(-1)*p[:,None]).sum(-1)+bb.mean((-1,-2))).mean())
        delta=mean(x,p)[:,1]-mean(x,p)[:,0];target=(y[:,1]-y[:,0]).mean(1);ret['causal'].append((delta-target).abs().mean()/45)
    return {k:torch.stack(v).mean() for k,v in ret.items()}


@torch.no_grad()
def evaluate(pred,truth,p,idx):
    r={};p=p.detach()
    for j,h in enumerate(HORIZONS):
        x=pred['motion'][idx,:,:,:h];y=truth['motion'][idx,:,:,:h];dx=x[:,1]-x[:,0];dy=y[:,1]-y[:,0];pm=mean(x,p);tm=y.mean(2)
        d=dict(conditional_ADE_m=float((x-y).abs().mean()),public_mean_error_m=float((pm-tm).abs().mean()),conditional_pair_delta_MAE_m=float((dx-dy).abs().mean()),public_pair_delta_MAE_m=float(((pm[:,1]-pm[:,0])-(tm[:,1]-tm[:,0])).abs().mean()),truth_pair_changed=int(dy.abs().amax((-1,-2)).gt(0).sum()),predicted_pair_changed=int(dx.abs().amax((-1,-2)).gt(0).sum()),pair_count=dy.shape[0]*dy.shape[1],zero_response_delta_MAE_m=float(dy.abs().mean()))
        for k in ('occupancy','entry','exit','event','observation'):
            a=pred[k][idx,:,:,:h];b=truth[k][idx,:,:,:h];q=mean(a,p)
            # Brier vs each realized declared world, not against just target mean.
            d[k+'_Brier']=float((q[:,:,None]-b).square().mean());d[k+'_conditional_error']=float((a-b).abs().mean())
        a=pred['marks'][idx,:,:,j];b=truth['marks'][idx,:,:,j];mass=((a[:,:,None,:]==b[...,None]).float()*p[:,None,None,:]).sum(-1);d['joint_mark_truth_mass_mean']=float(mass.mean());d['joint_mark_unrepresented_fraction']=float((mass<=0).float().mean());d['joint_mark_NLL_eps_1e-8']=float(-mass.clamp_min(1e-8).log().mean())
        r[str(h)]=d
    return r


def plots(out,results,truth,paths):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    t=[h*DT for h in HORIZONS];fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for name,r in results.items():
        ax[0].plot(t,[r[str(h)]['conditional_pair_delta_MAE_m'] for h in HORIZONS],marker='o',label=name);ax[1].plot(t,[r[str(h)]['joint_mark_truth_mass_mean'] for h in HORIZONS],marker='o',label=name)
    ax[0].set(xlabel='Horizon (s)',ylabel='Paired delta MAE (m)',title='Held-out declared response');ax[1].set(xlabel='Horizon (s)',ylabel='Mean represented truth mass',title='Joint command / ego observation');ax[0].legend(fontsize=7);fig.savefig(out/'multihorizon.png',dpi=160);plt.close(fig)
    # Choose largest true paired response in held-out set, deterministically, for diagnostic display.
    y=truth['motion'][6:];z=(y[:,1]-y[:,0]).abs().mean((-1,-2));f,w=divmod(int(z.argmax()),24);f+=6;x=paths['motion'][f,:,w];y=truth['motion'][f,:,w];fig,ax=plt.subplots(2,2,figsize=(12,7),layout='constrained');time=torch.arange(1,120)*DT
    for i in range(3):
        for a in range(2):ax[0,a].plot(time,y[a,:,i],label=f'actor {i+1} truth');ax[0,a].plot(time,x[a,:,i],'--',label=f'actor {i+1} pred')
        ax[1,0].plot(time,y[1,:,i]-y[0,:,i],label=f'actor {i+1} truth');ax[1,0].plot(time,x[1,:,i]-x[0,:,i],'--')
    for a in range(2):ax[0,a].set(title=f'Wait {8*a} ticks',xlabel='Time (s)',ylabel='Progress (m)')
    for a in range(2):
        for i in range(3):
            ax[1,1].step(time,truth['occupancy'][f,a,w,:,i]+4*a+i*1.1,where='post',label=f'arm {a} actor {i+1}');ax[1,1].step(time,paths['occupancy'][f,a,w,:,i]+4*a+i*1.1,where='post',linestyle='--')
    ax[1,0].set(title='Paired progress difference',xlabel='Time (s)',ylabel='B − A (m)');ax[1,1].set(title='Occupancy: truth / dashed predicted',xlabel='Time (s)',ylabel='Offset binary occupancy');ax[0,0].legend(fontsize=7);fig.suptitle(f'Declared family {f}, hypothesis {w}; selected maximum target delta, not typical');fig.savefig(out/'paired_example.png',dpi=160);plt.close(fig)


def run(source,receipt,labels,out,epochs=20,prior_epochs=40,seed=7):
    if epochs<1 or prior_epochs<0:raise ValueError('epochs')
    torch.set_num_threads(1);torch.manual_seed(seed);groups=source_runs(source,receipt);episodes,pairs=verify_export(source,receipt,labels,groups);out.mkdir(parents=True,exist_ok=False)
    tr=[e for e in episodes if e['split']=='training'];va=[e for e in episodes if e['split']=='validation'];x,y=episode_data(tr);v,t=episode_data(va);table,counts=empirical_table(tr);model=ConditionalREAResponse();opt=torch.optim.AdamW(model.hazard.parameters(),lr=.01);curve=[]
    before=hazard_metrics(model(v).sigmoid().detach(),t)
    for _ in range(epochs):
        for ix in torch.randperm(len(y)).split(256):
            loss=F.binary_cross_entropy_with_logits(model(x[ix]),y[ix]);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.hazard.parameters(),5,error_if_nonfinite=True);opt.step()
        curve.append(float(F.binary_cross_entropy_with_logits(model(x),y).detach()))
    with torch.no_grad():
        prof=v[:,12:].argmax(-1)+1;actor=v[:,9:12].argmax(-1)+1;age=(v[:,0]*10).round().long();haz=dict(initial=before,neural=hazard_metrics(model(v).sigmoid(),t),pooled_age=hazard_metrics(table[0,0,age],t),profile_age=hazard_metrics(table[prof,actor,age],t))
    print('hazard complete',haz,flush=True)
    truth=arrays(groups);idx=torch.arange(6);held=torch.arange(6,9);public=torch.stack([model.public_input(f) for f in range(9)]);uniform=torch.ones(3,24)/24;result={};neural=None
    for policy in ('immediate','age','profile_age','neural'):
        gen=predicted(model,groups,policy,table);pred=arrays(groups,gen);result[policy+'_uniform']=evaluate(pred,truth,uniform,held);print('free rollout',policy,result[policy+'_uniform']['119'],flush=True)
        if policy=='neural':neural=pred
        del gen
    result['exact_declared_uniform']=evaluate(truth,truth,uniform,held)
    # Prior fitting: only generated training worlds and matched training targets.
    # Do not backpropagate through the discrete controller or claim end-to-end hazard causal gradients.
    opt=torch.optim.AdamW(model.world_prior.parameters(),lr=.01);prior_log=[];grad={}
    for _ in range(prior_epochs):
        p=model.weights(public[idx]);q=prior_terms(neural,truth,p,idx);loss=sum(q.values());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.world_prior.parameters(),5,error_if_nonfinite=True);opt.step();prior_log.append({k:float(v.detach()) for k,v in q.items()})
    for k in (q if prior_epochs else {}):
        model.zero_grad();a=prior_terms(neural,truth,model.weights(public[idx]),idx)[k];a.backward();grad[k]=float(sum(p.grad.square().sum() for p in model.world_prior.parameters() if p.grad is not None).sqrt())
    with torch.no_grad():result['neural_fitted_prior' if prior_epochs else 'neural_frozen_uniform_prior']=evaluate(neural,truth,model.weights(public[held]),held)
    torch.save(dict(state=model.state_dict(),empirical=table,source_hashes={n:file_sha(source/n) for n in ('source_runs.jsonl','training.jsonl','validation.jsonl')},scope='DECLARED_CONDITIONAL_REA_ONLY'),out/'weights.pt');reloaded=ConditionalREAResponse();reloaded.load_state_dict(torch.load(out/'weights.pt',weights_only=True)['state']);replay=torch.equal(reloaded.weights(public),model.weights(public)) and torch.equal(reloaded(v),model(v))
    if not replay:raise RuntimeError('checkpoint replay mismatch')
    plots(out,result,truth,neural)
    q=dict(scope='DECLARED_CONDITIONAL_REA_HAZARD_AND_PAIRED_PUBLIC_PRIOR_NOT_FULL_2D_REA',seed=seed,train_families=list(range(6)),validation_families=list(range(6,9)),train_episodes=len(tr),validation_episodes=len(va),train_pairs=sum(p['split']=='training' for p in pairs),validation_pairs=sum(p['split']=='validation' for p in pairs),dt_s=DT,horizons_ticks=list(HORIZONS),hazard=haz,results=result,hazard_training_curve=curve,prior_training=prior_log,prior_training_mode='FITTED' if prior_epochs else 'FROZEN_UNIFORM',prior_gradient_norms=grad,empirical_risk_counts=counts.tolist(),source_label_summary_sha256=file_sha(labels/'summary.json'),weights_sha256=file_sha(out/'weights.pt'),checkpoint_replay_match=replay,formal_sc=False,real_world_training_allowed=False,online_allowed=False,physical_authorization=False)
    (out/'summary.json').write_text(json.dumps(q,indent=2,allow_nan=False));return q

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--audit-receipt',type=Path,required=True);p.add_argument('--labels',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=20);p.add_argument('--prior-epochs',type=int,default=40);p.add_argument('--seed',type=int,default=7);a=p.parse_args();run(a.source,a.audit_receipt,a.labels,a.output,a.epochs,a.prior_epochs,a.seed)
