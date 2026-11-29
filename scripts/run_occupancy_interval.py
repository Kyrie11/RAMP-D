#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from run_marked_pilot import build,tensor,ap
from rampd_core.learning.marked_transition import ProgressIntervalOccupancy

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--epochs',type=int,default=15);p.add_argument('--seed',type=int,default=7);a=p.parse_args();torch.set_num_threads(2);a.output.mkdir(parents=True,exist_ok=False);raw,_=build();sets={k:tensor(v) for k,v in raw.items()};x,m,y=sets['train'];H=y['occupancy'].shape[1];torch.manual_seed(a.seed);model=ProgressIntervalOccupancy(H);opt=torch.optim.AdamW(model.parameters(),lr=.003);rng=torch.Generator().manual_seed(a.seed)
 for _ in range(a.epochs):
  for ix in torch.randperm(len(x),generator=rng).split(256):
   loc,scale,l=model(x[ix],m[ix]);z=(y['path'][ix]-loc)/scale;loss=(scale.log()+nn.functional.softplus(z)+nn.functional.softplus(-z)).mean()+nn.functional.binary_cross_entropy_with_logits(l,y['occupancy'][ix]);opt.zero_grad();loss.backward();opt.step()
 out={}
 with torch.no_grad():
  for name in ('matched','shift'):
   X,M,Y=sets[name];loc,scale,l=model(X,M);prob=l.sigmoid();cur=Y['current'][:,None];out[name]=dict(BCE=float(nn.functional.binary_cross_entropy_with_logits(l,Y['occupancy'])),change_AP=ap(torch.where(cur,1-prob,prob),Y['occupancy'].bool()!=cur),accuracy=float(((l>=0)==Y['occupancy'].bool()).float().mean()),geometry_accuracy=float((((loc>=-8)&(loc<=20))==Y['occupancy'].bool()).float().mean()),progress_ADE=float((loc-Y['path']).abs().mean()),mean_scale=float(scale.mean()))
 torch.save(model.state_dict(),a.output/'weights.pt');(a.output/'summary.json').write_text(json.dumps({'scope':'MARGINAL_PROGRESS_UNCERTAINTY_NOT_JOINT_OR_FORMAL','results':out},indent=2));print(out)
if __name__=='__main__':main()
