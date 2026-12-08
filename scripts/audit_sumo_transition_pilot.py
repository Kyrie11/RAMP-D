#!/usr/bin/env python3
"""Replay *exported review receipts*, not raw simulator files. Conditional follower
rollout on a prescribed logged ego path, no future follower states. Development
only; no legal eligibility, human intent, online or final data authorization.
"""
import argparse,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.response_episode_views import risk_windows


def load(directory):
    p=Path(directory)/'pair_evidence.jsonl';s=json.loads((p.parent/'summary.json').read_text());
    if file_sha(p)!=s['labels_sha256']:raise ValueError('receipt hash')
    rows=[json.loads(x) for x in p.read_text().splitlines()]; reports=s['reports'];out=[]
    if len(rows)!=len(reports):raise ValueError('receipt roster')
    for r,report in zip(rows,reports):
        if canonical_digest({k:v for k,v in r.items() if k!='digest'})!=r['digest'] or r['schema']!='rampd.sumo_pair_evidence.v1' or r['training_allowed'] is not False or r['formal_sc'] is not False or report['seed']!=r['seed'] or any(report['collision_samples'].values()):raise ValueError('review receipt contract')
        if 'min_gap_m' in r and r['min_gap_m']!=report['min_gap_m']:raise ValueError('min_gap receipt binding')
        if r['dt']<=0 or r['vehicle_length_m']<=0:raise ValueError('clock/geometry')
        arms={k:np.stack([r['arms'][k]['trajectory'][i] for i in ('ego','B','C')],axis=1).astype(float) for k in ('A','B')}
        a,b=arms.values();d=r['intervention']['A_release_tick'];L=r['vehicle_length_m'];lo,hi=r['region']['interval_m']
        if a.shape!=b.shape or a.ndim!=3 or a.shape[1:]!=(3,2) or not np.isfinite([a,b]).all() or not np.array_equal(a[:d+1],b[:d+1]):raise ValueError('paired trajectory')
        for k,z in arms.items():
            if (z[:,:,1]<0).any():raise ValueError('negative speed')
            occ=(z[:,:,0]+L/2>=lo)&(z[:,:,0]-L/2<=hi)
            if not np.array_equal(occ,np.array([r['arms'][k]['sampled_occupancy'][i] for i in ('ego','B','C')]).T):raise ValueError('occupancy replay')
        if not np.allclose(b[:,1:,0]-a[:,1:,0],np.array([r['paired_position_delta'][i] for i in ('B','C')]).T,atol=1e-9,rtol=0):raise ValueError('causal delta replay')
        out.append((r,report,arms))
    return out


def features(state,L,mg):
    x=state[...,1:,0];v=state[...,1:,1];lead=state[...,:-1,1];gap=state[...,:-1,0]-x-L
    # All current-state quantities. Nonlinear basis, no latent driver truth.
    return np.stack([v,lead,lead-v,np.clip(gap-mg,-5,30),np.tanh((gap-mg)/2),np.maximum(0,v-lead)/(np.maximum(gap,0)+1),np.ones_like(v)],axis=-1)


def collect(rows):
    xs=[];ys=[]
    for r,p,arms in rows:
        for z in arms.values():xs.append(features(z[:-1],r['vehicle_length_m'],p['min_gap_m']).reshape(-1,7));ys.append(((z[1:,1:,1]-z[:-1,1:,1])/r['dt']).reshape(-1))
    return np.concatenate(xs),np.concatenate(ys)


def coverage(rows):
    counts=Counter(); thresholds={str(m):Counter() for m in (0.,.1,.25,.5,1.)}; gaps=[]; semi=[]
    for r,p,arms in rows:
        L=r['vehicle_length_m'];mg=p['min_gap_m'];dt=r['dt']
        for z in arms.values():
            v=z[:-1,1:,1];event=z[1:,1:,1]>=.3;gap=z[:-1,:-1,0]-z[:-1,1:,0]-L;low=v<.3;cross=low&event
            counts.update(records=2,intervals=v.size,low_speed=int(low.sum()),speed_up_crossings=int(cross.sum()),speed_down_crossings=int(((v>=.3)&~event).sum()),deceleration_intervals=int((z[1:,1:,1]-v<-.01).sum()))
            semi.extend(np.abs(np.diff(z[:,:,0],axis=0)-dt*z[1:,:,1]).ravel());gaps.extend(gap[low].tolist())
            for m in (0.,.1,.25,.5,1.):
                cond=low&(gap>=mg+m);c=thresholds[str(m)];c['risk_intervals']+=int(cond.sum());c['crossings_in_risk']+=int((cond&event).sum())
                for j in range(2):
                    eps=risk_windows(np.arange(len(z))*dt,[bool(x) for x in cond[:,j]],[bool(x) for x in event[:,j]],previous_condition=None)
                    c['episodes']+=len(eps)
                    for e in eps:c[e['termination']]+=1
    return dict(counts=dict(counts),gap_at_low_speed_quantiles=np.quantile(gaps,[0,.25,.5,.75,1]).tolist() if gaps else [],clearance_sensitivity={k:dict(v) for k,v in thresholds.items()},semiimplicit_position_residual_max_m=max(semi))


def predict(name,state,L,mg,beta):
    if name=='CV':return np.zeros(state.shape[:-2]+(2,))
    v=state[...,1:,1];lead=state[...,:-1,1];gap=state[...,:-1,0]-state[...,1:,0]-L
    # Simple fixed car-following comparator, not SUMO's exact car following.
    ref=np.minimum(2.6, np.minimum((8-v), .8*(gap-mg-v)+1.2*(lead-v)))
    if name=='gap_rule':return ref
    if name=='paired_residual':return ref+features(state,L,mg)@beta
    return features(state,L,mg)@beta


def evaluate(rows,beta,paired_beta=None):
    results={}; paths=[]
    for name in ('CV','gap_rule','ridge_transition')+ (('paired_residual',) if paired_beta is not None else ()):
        coef=paired_beta if name=='paired_residual' else beta
        metrics={}; pairs=[]
        for r,p,arms in rows:
            L=r['vehicle_length_m'];mg=p['min_gap_m'];dt=r['dt'];lo,hi=r['region']['interval_m'];zout={};one=[]
            for k,z in arms.items():
                pr=z.copy();pr[1:,1:]=np.nan
                nxt=np.clip(z[:-1,1:,1]+dt*predict(name,z[:-1],L,mg,coef),0,8);one.extend(np.abs(nxt-z[1:,1:,1]).ravel())
                for t in range(len(z)-1):
                    vn=np.clip(pr[t,1:,1]+dt*predict(name,pr[t],L,mg,coef),0,8);pr[t+1,1:,1]=vn;pr[t+1,1:,0]=pr[t,1:,0]+dt*vn
                zout[k]=pr
            a,b=arms.values();pa,pb=zout.values();err=np.concatenate([np.abs(pa[:,1:,0]-a[:,1:,0]),np.abs(pb[:,1:,0]-b[:,1:,0])]);delta=np.abs((pb-pa)[:,1:,0]-(b-a)[:,1:,0]);occ=lambda z:(z[:,1:,0]+L/2>=lo)&(z[:,1:,0]-L/2<=hi)
            inter=np.concatenate([occ(pa)!=occ(a),occ(pb)!=occ(b)]);gap=lambda z:z[:,:-1,0]-z[:,1:,0]-L
            pairs.append(dict(seed=r['seed'],pair=r['digest'],one_step_speed_mae=float(np.mean(one)),rollout_pos_mae=float(err.mean()),paired_delta_mae=float(delta.mean()),occupancy_error=float(inter.mean()),negative_gap_knots=int((gap(pa)<0).sum()+(gap(pb)<0).sum()),horizon_s=(len(a)-1)*dt))
            if len(rows)==1:paths.append(dict(model=name,dt=dt,truth={k:z.tolist() for k,z in arms.items()},prediction={k:z.tolist() for k,z in zout.items()},region=[lo,hi]))
        results[name]=dict(pairs=pairs,mean={k:float(np.mean([z[k] for z in pairs])) for k in ('one_step_speed_mae','rollout_pos_mae','paired_delta_mae','occupancy_error','negative_gap_knots')})
    return results,paths


def fit_paired_residual(rows, *, epochs=30):
    """Fixed train-only configuration. Shared bounded-speed residual over the
    fixed rule; unroll both follower paths and penalize their paired difference.
    Logged ego trajectory is the prescribed query in BOTH training and eval.
    No holdout tuning and no claim that bounded speed guarantees physical safety.
    """
    import torch
    torch.set_num_threads(1); torch.manual_seed(701)
    x,_=collect(rows);scale=np.maximum(x.std(0),1e-6);scale[-1]=1.
    scale=torch.tensor(scale,dtype=torch.float64);coef=torch.zeros(7,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([coef],lr=.01);history=[]
    groups={}
    for r,p,arms in rows:
        key=(r['dt'],r['vehicle_length_m'],p['min_gap_m'],len(arms['A']))
        groups.setdefault(key,[]).append(np.stack(list(arms.values())))
    data=[(key,torch.tensor(np.stack(z),dtype=torch.float64)) for key,z in groups.items()]
    def accel(s,L,mg):
        v=s[...,1:,1];lead=s[...,:-1,1];gap=s[...,:-1,0]-s[...,1:,0]-L
        f=torch.stack([v,lead,lead-v,(gap-mg).clamp(-5,30),torch.tanh((gap-mg)/2),torch.clamp_min(v-lead,0)/(gap.clamp_min(0)+1),torch.ones_like(v)],-1)
        ref=torch.minimum(torch.full_like(v,2.6),torch.minimum(8-v,.8*(gap-mg-v)+1.2*(lead-v)))
        return ref+(f/scale)@coef
    for _ in range(epochs):
        opt.zero_grad();loss=0.;one_sum=0.;path_sum=0.;pair_sum=0.
        for (dt,L,mg,n),z in data:
            one=((z[:,:,:-1,1:,1]+dt*accel(z[:,:,:-1],L,mg)).clamp(0,8)-z[:,:,1:,1:,1]).abs().mean()
            states=[z[:,:,0]]
            for t in range(n-1):
                prev=states[-1];v=(prev[...,1:,1]+dt*accel(prev,L,mg)).clamp(0,8);pos=prev[...,1:,0]+dt*v
                states.append(torch.cat((z[:,:,t+1,:1],torch.stack((pos,v),-1)),dim=-2))
            pr=torch.stack(states,dim=2);err=pr[:,:,:,1:,0]-z[:,:,:,1:,0];path=err.abs().mean();pair=(err[:,1]-err[:,0]).abs().mean()
            wt=len(z)/len(rows);loss=loss+wt*(one+path/10+pair/10);one_sum+=wt*float(one.detach());path_sum+=wt*float(path.detach());pair_sum+=wt*float(pair.detach())
        loss.backward();torch.nn.utils.clip_grad_norm_([coef],1.,error_if_nonfinite=True);opt.step();history.append(dict(one_step_speed_mae=one_sum,rollout_pos_mae=path_sum,paired_delta_mae=pair_sum))
    return (coef.detach()/scale).numpy(),history


def run(train,dev,out):
    tr,va=load(train),load(dev);ts={r['seed'] for r,_,_ in tr};vs={r['seed'] for r,_,_ in va}
    if ts&vs or len({r['digest'] for r,_,_ in tr+va})!=len(tr+va):raise ValueError('family overlap/duplicate')
    x,y=collect(tr);scale=np.maximum(x.std(0),1e-6);scale[-1]=1.;xx=x/scale;beta=np.linalg.solve(xx.T@xx+10*np.eye(7),xx.T@y)/scale
    paired_beta,history=fit_paired_residual(tr);result,paths=evaluate(va,beta,paired_beta);train_result,_=evaluate(tr,beta,paired_beta)
    out.mkdir(parents=True,exist_ok=False);r=dict(scope='EXPORTED_SUMO_REVIEW_RECEIPTS_OFFLINE_CONDITIONAL_FOLLOWER_PILOT',train_pairs=len(tr),dev_pairs=len(va),train_seeds=sorted(ts),dev_seeds=sorted(vs),training_transition_rows=len(y),train_coverage=coverage(tr),dev_coverage=coverage(va),ridge_coefficients=beta.tolist(),paired_residual_coefficients=paired_beta.tolist(),paired_training_history=history,paired_training_configuration=dict(epochs=30,lr=.01,loss='speed_mae + rollout_position_mae/10 + paired_delta_mae/10',selection='fixed_final_epoch_train_only'),train_results=train_result,dev_results=result,formal_sc=False,online_allowed=False,final_training_allowed=False)
    (out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False));(out/'paths.json').write_text(json.dumps(paths,allow_nan=False))
    if paths:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
        for col,arm in enumerate(('A','B')):
            for j,actor in enumerate(('B','C')):
                ax=axes[j,col];t=np.arange(len(paths[0]['truth'][arm]))*paths[0]['dt'];ax.plot(t,np.array(paths[0]['truth'][arm])[:,j+1,0],color='black',lw=2,label='logged');
                for q in paths:ax.plot(t,np.array(q['prediction'][arm])[:,j+1,0],label=q['model'])
                ax.axhspan(*paths[0]['region'],alpha=.1);ax.set(title=f'{arm} / follower {actor}',xlabel='seconds',ylabel='center progress (m)');ax.legend(fontsize=7)
        fig.savefig(out/'rollout.png',dpi=140);plt.close(fig)
    return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--dev',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.train,a.dev,a.output),indent=2))
