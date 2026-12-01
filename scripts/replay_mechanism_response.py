#!/usr/bin/env python3
"""Compare saved candidate weights with the source-family IDM strong baseline."""
import argparse,json,sys
from pathlib import Path
import torch
from train_mechanism_response import load,evaluate,MechanismResidual,file_sha
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pairs',nargs='+',type=Path,required=True);p.add_argument('--runs',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--horizon',type=int,default=30);a=p.parse_args();torch.set_num_threads(1);rows,excluded,pairs=load(a.pairs,a.horizon);out=[]
 for run in a.runs:
  s=json.loads((run/'summary.json').read_text());assert sorted(s['source_sha256'].values())==sorted(file_sha(p) for p in a.pairs);va=[r for r in rows if r['family'] in s['heldout_families']];results={}
  for kind in ('baseline','profiled','idm','calibrated','residual'):
   m=MechanismResidual(kind)
   if kind in s['weight_sha256']:
    f=run/f'{kind}.pt';assert file_sha(f)==s['weight_sha256'][kind];m.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'))
   results[kind]=evaluate(m,va)
   if kind!='idm':
    for k,v in s['results'][kind].items():
     if isinstance(v,(int,float)):assert abs(results[kind][k]-v)<2e-6,(kind,k,results[kind][k],v)
  out.append(dict(seed=s['seed'],results=results));print(s['seed'],{k:{i:v[i] for i in ('ADE','low_ADE','joint_progress_laplace_NLL','marginal_start_brier','marginal_occupancy_brier','nominal_profile_MAP_ADE')} for k,v in results.items()},flush=True)
 a.output.mkdir(parents=True,exist_ok=False);(a.output/'summary.json').write_text(json.dumps(dict(scope='SOURCE_FAMILY_CONDITIONED_DIAGNOSTIC_NOT_REAL_RESPONSE',runs=out,pairs=pairs,excluded_short_runs=excluded,formal_sc=False,full_joint_training_allowed=False),indent=2))
