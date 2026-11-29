#!/usr/bin/env python3
"""Rebuild original marked data and evaluate weights without updating parameters."""
import argparse,json,sys,zipfile,io,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from run_marked_pilot import build,tensor,ap
from rampd_core.learning.marked_transition import MarkedTransition,ProgressOccupancy,marginal_time
from rampd_core.learning.relation_context import RelationPilot
from rampd_core.learning.public_temporal import FrozenTimeMark

def metrics(lp,t,H):
 tm=marginal_time(lp,H);true_t=torch.where(t==0,0,(t-1)//3+1);pos=t>0;cond=tm[:,1:].softmax(-1);med=(cond.cumsum(-1)<.5).sum(-1)+1;mode=cond.argmax(-1)+1;row=torch.arange(len(t))[pos];tt=true_t[pos]-1;mark=(t[pos]-1)%3
 return dict(NLL=float(nn.functional.nll_loss(lp,t)),time_NLL=float(nn.functional.nll_loss(tm,true_t)),change_AP=ap(1-tm[:,0].exp(),pos),conditional_median_MAE=float((med[pos]-true_t[pos]).abs().float().mean()),conditional_mode_MAE=float((mode[pos]-true_t[pos]).abs().float().mean()),mark_accuracy_at_true_time=float((lp[:,1:].reshape(-1,H,3)[row,tt].argmax(-1)==mark).float().mean()),joint_accuracy=float((lp.argmax(-1)==t).float().mean()),positive_count=int(pos.sum()))

def occ(l,t,cur,path=None,truth=None):
 prob=l.sigmoid();r=dict(BCE=float(nn.functional.binary_cross_entropy_with_logits(l,t)),change_AP=ap(torch.where(cur[:,None],1-prob,prob),t.bool()!=cur[:,None]),accuracy=float(((l>=0)==t.bool()).float().mean()))
 if path is not None:r.update(progress_ADE=float((path-truth).abs().mean()),geometry_accuracy=float((((path>=-8)&(path<=20))==t.bool()).float().mean()))
 return r

def main():
 p=argparse.ArgumentParser();p.add_argument('--archives',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--decoupled',action='store_true');p.add_argument('--epochs',type=int,default=15);a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False);raw,_=build();sets={k:tensor(v) for k,v in raw.items()};H=8;reports=[]
 for arc in a.archives:
  with zipfile.ZipFile(arc) as z:
   root=next(n for n in z.namelist() if n.endswith('/summary.json'));r=json.loads(z.read(root));prefix=root.rsplit('/',1)[0];out=dict(archive=arc.name,seed=r['seed'],models={})
   for h in ('event','observation','occupancy'):
    for k,reported in r['results'][h].items():
     if k in ('histogram','CV'):continue
     name=f'{h}_{k}.pt';payload=z.read(f'{prefix}/{name}')
     if h!='occupancy':m=MarkedTransition(H,k.split('_')[0],k.endswith('factor'))
     elif k=='direct':m=RelationPilot(H,'occupancy','gated')
     else:m=ProgressOccupancy(H)
     m.load_state_dict(torch.load(io.BytesIO(payload),weights_only=True,map_location='cpu'));m.eval();vals={};diffs={}
     with torch.no_grad():
      for split in ('matched','shift'):
       x,b,t=sets[split];pred=m(x,b)
       vals[split]=metrics(pred,t[h],H) if h!='occupancy' else occ(pred[0] if k=='direct' else pred[1],t[h],t['current'],None if k=='direct' else pred[0],t['path'])
       diffs[split]={n:abs(v-reported[split][n]) for n,v in vals[split].items()}
     out['models'][h+'_'+k]=dict(weights_sha256=hashlib.sha256(payload).hexdigest(),metrics=vals,max_abs=max(max(v.values()) for v in diffs.values()),diffs=diffs)
   reports.append(out)
 (a.output/'replay.json').write_text(json.dumps(reports,indent=2,allow_nan=False));print('models',sum(len(r['models']) for r in reports),'strict',sum(v['max_abs']<=1e-6 for r in reports for v in r['models'].values()),'max',max(v['max_abs'] for r in reports for v in r['models'].values()),flush=True)
 if a.decoupled:
  x,m,y=sets['train'];out={}
  for h in ('event','observation'):
   Y=y[h];T=torch.where(Y==0,0,(Y-1)//3+1);torch.manual_seed(7);time=RelationPilot(H,h,'gated');opt=torch.optim.AdamW(time.parameters(),lr=.003);rng=torch.Generator().manual_seed(7)
   for _ in range(a.epochs):
    for ix in torch.randperm(len(x),generator=rng).split(256):
     loss=nn.functional.nll_loss(time(x[ix],m[ix])[0],T[ix]);opt.zero_grad();loss.backward();opt.step()
   model=FrozenTimeMark(time,H);opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.003)
   for _ in range(a.epochs):
    for ix in torch.randperm(len(x),generator=rng).split(256):
     ix=ix[Y[ix]>0]
     if not len(ix):continue
     loss=nn.functional.nll_loss(model(x[ix],m[ix]),Y[ix]);opt.zero_grad();loss.backward();opt.step()
   model.eval();out[h]={}
   with torch.no_grad():
    for split in ('matched','shift'):
     X,M,V=sets[split];q=model(X,M);out[h][split]=dict(metrics(q,V[h],H),max_time_marginal_delta=float((marginal_time(q,H)-time(X,M)[0]).abs().max()))
   torch.save(model.state_dict(),a.output/f'{h}_decoupled.pt');print(h,out[h],flush=True)
  (a.output/'decoupled.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
