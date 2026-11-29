#!/usr/bin/env python3
"""Independent factorial uncertainty, public temporal awareness and decoupled marks."""
import argparse,json,sys,itertools,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from rampd_core.datasets.shared_resource_scenario import simulate,audit,ROSTER
from rampd_core.datasets.shared_resource_labels import public_relation_tokens,SIGNAL
from rampd_core.datasets.public_protocol_reference import public_frame
from rampd_core.learning.public_temporal import PublicTemporal,FrozenTimeMark
from rampd_core.learning.relation_context import RelationPilot
from rampd_core.learning.marked_transition import marginal_time
from run_marked_pilot import ap

def build():
    out={k:[] for k in ('train','matched','shift')}; runs=[]; H=8; L=8
    for seed in range(9):
      for wait,ack,delay in itertools.product((0,12),(1,3),((0,0,0,0),(3,0,2,1))):
        split='train' if seed<6 else 'matched'
        configs=[(split,16,2,wait,ack,delay)]
        if seed>=6: configs.append(('shift',24,3,wait,ack,(0,3,1,2) if any(delay) else delay))
        for name,green,clear,w,a,d in configs:
          run=simulate(seed=seed,green_ticks=green,clearance_ticks=clear,ego_wait_ticks=w,ack_delay_ticks=a,release_delays=dict(zip(ROSTER,d)))
          chk=audit(run)
          if not chk['ok'] or not chk['completed']:raise ValueError(chk)
          frames=run['frames']; runs.append(dict(split=name,family=run['family_id'],digest=run['digest'],wait=w,ack=a,delays=d,green=green,clear=clear)); seq=[]; age=0; old=object();prefix=[]
          for k,f in enumerate(frames):
            p=[f['state'][i] for i in ROSTER];v=[p[j]-frames[k-1]['state'][i] if k else 0 for j,i in enumerate(ROSTER)];sig=f['public']['e']['signal'];age=age+1 if sig==old else 1;old=sig
            tokens,mask=public_relation_tokens(p,v,history_valid=k>0,ego_signal=sig,age=age,public_durations=(green,clear));seq.append((tokens,mask));prefix.append(public_frame(f))
            if k+H>=len(frames):continue
            history=seq[max(0,k-L+1):k+1]; n=len(history); history=history+[history[-1]]*(L-n)
            y=[int(f['public'][i]['signal']==ROSTER[i]) for i in ROSTER]; prior=[int(sig==ROSTER[i]) for i in ROSTER]
            event=next((j for j in range(1,H+1) if frames[k+j]['controller']['command']!=frames[k+j-1]['controller']['command']),0)
            obs=next((j for j in range(1,H+1) if frames[k+j]['public']['e']['signal']!=sig),0)
            def target(t,s):return 0 if not t else 1+3*(t-1)+SIGNAL[s]
            out[name].append((history,[True]*n+[False]*(L-n),y,prior,target(event,frames[k+event]['controller']['command']['direction']),target(obs,frames[k+obs]['public']['e']['signal']),(green,clear,tuple(prefix)),run['digest'],k))
    return out,runs

def tensors(rows):
    x=torch.tensor([[v[0] for v in r[0]] for r in rows]).float();m=torch.tensor([[v[1] for v in r[0]] for r in rows]).bool();valid=torch.tensor([r[1] for r in rows]);y=torch.tensor([r[2] for r in rows]).float();prior=torch.tensor([r[3] for r in rows]).float();event=torch.tensor([r[4] for r in rows]);obs=torch.tensor([r[5] for r in rows]);return x,m,valid,y,prior,event,obs

def binary(p,y,prior):
    bad=y!=prior;return dict(BCE=float(nn.functional.binary_cross_entropy(p.clamp(1e-6,1-1e-6),y)),Brier=float((p-y).square().mean()),AP=ap(p,y),accuracy=float(((p>=.5)==y.bool()).float().mean()),discordant=int(bad.sum()),discordance_accuracy=float(((p[bad]>=.5)==y[bad].bool()).float().mean()) if bad.any() else None,discordance_Brier=float((p[bad]-y[bad]).square().mean()) if bad.any() else None)

def marked(logp,y):
    tm=marginal_time(logp,8);t=torch.where(y==0,0,(y-1)//3+1);pos=t>0;med=(tm[:,1:].softmax(-1).cumsum(-1)<.5).sum(-1)+1
    return dict(NLL=float(nn.functional.nll_loss(logp,y)),time_NLL=float(nn.functional.nll_loss(tm,t)),change_AP=ap(1-tm[:,0].exp(),pos),conditional_median_MAE=float((med[pos]-t[pos]).abs().float().mean()),joint_accuracy=float((logp.argmax(-1)==y).float().mean()))

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=8);p.add_argument('--seed',type=int,default=7);a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False)
 raw,runs=build();sets={k:tensors(v) for k,v in raw.items()};x,m,v,y,prior,*_=sets['train'];report={'scope':'DECLARED_FACTORIAL_PUBLIC_HISTORY_NOT_REAL_OR_FORMAL','runs':len(runs),'rows':{k:len(r) for k,r in raw.items()},'families':{k:sorted({r['family'] for r in runs if r['split']==k}) for k in raw},'awareness':{},'ambiguity':{},'marked':{}}
 (a.output/'run_manifest.json').write_text(json.dumps(runs,indent=2))
 for name,rows in raw.items():
    groups=collections.defaultdict(list)
    for r in rows:groups[r[6]].append(r)
    report['ambiguity'][name]={'unique_prefixes':len(groups),'ambiguous_awareness_rows':sum(len(g) for g in groups.values() if len({tuple(r[2]) for r in g})>1),'ambiguous_event_rows':sum(len(g) for g in groups.values() if len({r[4] for r in g})>1),'ambiguous_observation_rows':sum(len(g) for g in groups.values() if len({r[5] for r in g})>1)}
    _,_,_,t,b,*_=sets[name];report['awareness'].setdefault('ego_proxy',{})[name]=binary(.02+.96*b[:,1:],t[:,1:],b[:,1:])
 for variant in ('instant','gru','attention'):
    torch.manual_seed(a.seed);model=PublicTemporal(variant);opt=torch.optim.AdamW(model.parameters(),lr=.003);rng=torch.Generator().manual_seed(a.seed)
    for ep in range(a.epochs):
      for ix in torch.randperm(len(x),generator=rng).split(256):
        l=model(x[ix],m[ix],v[ix])[:,1:];loss=nn.functional.binary_cross_entropy_with_logits(l,y[ix,1:]);opt.zero_grad();loss.backward();opt.step()
    model.eval();report['awareness'][variant]={}
    with torch.no_grad():
      for name in ('matched','shift'):
        X,M,V,Y,P,*_=sets[name];pred=torch.cat([model(X[ix],M[ix],V[ix])[:,1:].sigmoid() for ix in torch.arange(len(X)).split(256)]);report['awareness'][variant][name]=binary(pred,Y[:,1:],P[:,1:])
    torch.save(model.state_dict(),a.output/f'awareness_{variant}.pt');print(variant,report['awareness'][variant],flush=True)
 # Use last public frame for time/mark comparison. Both share input and budget.
 def last(X,M,V):
    ix=V.long().sum(-1)-1;return X[torch.arange(len(X)),ix],M[torch.arange(len(X)),ix]
 X,M=last(x,m,v)
 for head,idx in (('event',5),('observation',6)):
    Y=sets['train'][idx];T=torch.where(Y==0,0,(Y-1)//3+1);torch.manual_seed(a.seed);time=RelationPilot(8,head,'gated');opt=torch.optim.AdamW(time.parameters(),lr=.003);rng=torch.Generator().manual_seed(a.seed)
    for ep in range(a.epochs):
      for ix in torch.randperm(len(X),generator=rng).split(256):
        loss=nn.functional.nll_loss(time(X[ix],M[ix])[0],T[ix]);opt.zero_grad();loss.backward();opt.step()
    model=FrozenTimeMark(time);opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.003)
    for ep in range(a.epochs):
      for ix in torch.randperm(len(X),generator=rng).split(256):
        ix=ix[Y[ix]>0]
        if not len(ix):continue
        loss=nn.functional.nll_loss(model(X[ix],M[ix]),Y[ix]);opt.zero_grad();loss.backward();opt.step()
    report['marked'][head]={};model.eval()
    with torch.no_grad():
      for name in ('matched','shift'):
        ss=sets[name];xx,mm=last(*ss[:3]);lp=model(xx,mm);err=float((marginal_time(lp,8)-time(xx,mm)[0]).abs().max());report['marked'][head][name]=dict(marked(lp,ss[idx]),max_time_marginal_delta=err)
    torch.save(model.state_dict(),a.output/f'{head}_decoupled.pt');print(head,report['marked'][head],flush=True)
 (a.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
