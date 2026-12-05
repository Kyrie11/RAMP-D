#!/usr/bin/env python3
"""Scoped pretraining, fixed original split and train-only calibration/selection."""
import argparse,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score
from export_exact_resource_pretraining import load_scoped
from probe_resource_sample_efficiency import features

def run(source,out,epochs=25,batch=128):
    if epochs<1 or batch<1:raise ValueError('training budget')
    torch.set_num_threads(1);t=time.perf_counter();rows=load_scoped(source);H=12
    if any(r['inputs']['horizon']!=H for r in rows):raise ValueError('fixed horizon contract')
    def data(rr):
        x=torch.tensor([features(r) for r in rr]);d=torch.tensor([r['targets']['deferral_grid'] if r['targets']['viability'] else -1 for r in rr]);return x,d
    tr=[r for r in rows if r['split']=='training'];va=[r for r in rows if r['split']=='validation'];tr.sort(key=lambda r:hashlib.sha256(('inner-v1:'+r['family']).encode()).hexdigest());ncal=max(1,len(tr)//8);fit,cal=tr[ncal:],tr[:ncal]
    X,d=data(fit);Xc,dc=data(cal);Xv,dv=data(va);mean=X.mean(0);scale=X.std(0,unbiased=False).clamp_min(.05);X=(X-mean)/scale;Xc=(Xc-mean)/scale;Xv=(Xv-mean)/scale
    out.mkdir(parents=True,exist_ok=False)
    def grid(d):return (d[:,None]>=torch.arange(H+1)).float()
    def pred(z,mode,temp=1.):
        if mode=='independent':
            p=z[:,0].sigmoid();q=z[:,1].sigmoid()*H;return p,q,p[:,None]*(torch.arange(H+1)<=q[:,None]).float()
        prob=(z/temp).softmax(-1);s=prob[:,1:].flip(-1).cumsum(-1).flip(-1);cond=prob[:,1:]/s[:,:1].clamp_min(1e-12);q=(cond.cumsum(-1)<.5).sum(-1).float().clamp(max=H);return s[:,0],q,s
    def metric(p,q,s,d):
        v=d>=0;err=q[v]-d[v];return dict(AP=float(average_precision_score(v,p)),Brier=float((p-v.float()).square().mean()),D_MAE_ticks=float(err.abs().mean()),D_overestimate=int((err>1e-5).sum()),D_max_overestimate=float(err.clamp_min(0).max()),grid_Brier=float((s-grid(d)).square().mean()),positive=int(v.sum()),monotonic_violations=int((s[:,1:]>s[:,:-1]+1e-7).sum()))
    base=metric(torch.full_like(dv,float((d>=0).float().mean()),dtype=torch.float),torch.full_like(dv,float(d[d>=0].float().median()),dtype=torch.float),grid(d).mean(0).expand(len(dv),-1),dv)
    results=[];g=grid(d);sha=hashlib.sha256((source/'rows.jsonl').read_bytes()).hexdigest()
    for seed in (7,17,27):
        for mode in ('independent','distribution','distribution_cdf'):
            torch.manual_seed(seed);net=nn.Sequential(nn.Linear(X.shape[1],32),nn.SiLU(),nn.Linear(32,2 if mode=='independent' else H+2));opt=torch.optim.AdamW(net.parameters(),lr=.003);gen=torch.Generator().manual_seed(seed);clipped=0;maxnorm=0.;updates=0
            for _ in range(epochs):
                for ix in torch.randperm(len(d),generator=gen).split(batch):
                    z=net(X[ix]);y=d[ix];m=y>=0
                    if mode=='independent':
                        loss=F.binary_cross_entropy_with_logits(z[:,0],m.float())
                        if m.any():loss=loss+(z[m,1].sigmoid()-y[m]/H).square().mean()
                    else:
                        loss=F.cross_entropy(z,y+1)
                        if mode=='distribution_cdf':loss=loss+(pred(z,mode)[2]-g[ix]).square().mean()
                    opt.zero_grad(set_to_none=True);loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True));clipped+=norm>5;maxnorm=max(norm,maxnorm);opt.step();updates+=1
            with torch.no_grad():
                zc=net(Xc);temps=(1.,) if mode=='independent' else (.5,.75,1.,1.25,1.5,2.);temp=min(temps,key=lambda t:float((pred(zc,mode,t)[2]-grid(dc)).square().mean()));cm=metric(*pred(zc,mode,temp),dc);vm=metric(*pred(net(Xv),mode,temp),dv)
            key=f'{mode}_{seed}';ck=out/(key+'.pt');torch.save(dict(weights=net.state_dict(),mean=mean,scale=scale,mode=mode,temperature=temp,horizon=H,feature_contract='declared_four_world_v1',source_sha256=sha,scope='FINITE_GRID_PRETRAINING_ONLY'),ck)
            results.append(dict(seed=seed,mode=mode,inner=cm,validation=vm,temperature=temp,clipped=clipped,max_preclip=maxnorm,updates=updates,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest()));print(key,cm['grid_Brier'],vm,flush=True)
    chosen=min(results,key=lambda r:r['inner']['grid_Brier']);report=dict(scope='EXACT_SYNTHETIC_GRID_PRETRAINING_ONLY',source_sha256=sha,families=len(rows),independent_teacher_queries=sum(r['inputs']['horizon']+1 for r in rows),fit=len(fit),calibration=len(cal),validation=len(va),fit_family_sha256=hashlib.sha256('\n'.join(r['family'] for r in fit).encode()).hexdigest(),calibration_family_sha256=hashlib.sha256('\n'.join(r['family'] for r in cal).encode()).hexdigest(),baseline=base,results=results,selected_by_inner_grid_brier=dict(seed=chosen['seed'],mode=chosen['mode']),epochs=epochs,batch=batch,elapsed_s=time.perf_counter()-t,training_allowed=False,formal_sc=False,online_allowed=False);(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=25);p.add_argument('--batch',type=int,default=128);a=p.parse_args();run(a.source,a.output,a.epochs,a.batch)
