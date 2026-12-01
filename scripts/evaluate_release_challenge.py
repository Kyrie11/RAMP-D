#!/usr/bin/env python3
"""Evaluate previously fitted context on the SAME parent-family holdout.
Never choose new heldout families after loading a trained checkpoint.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train_projected_context import load_model,make_example,eval_rows,CausalWorldBridge,load_cache,audit_pair,torch
from rampd_core.datasets.incident_response import paired
from rampd_core.datasets.factual_dataset import file_sha
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--pairs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);sets,_=load_cache(a.cache);f=json.loads((a.fit/'summary.json').read_text());w=a.fit/'context_adapter.pt';assert file_sha(w)==f['weights_sha256'];held=set(f['heldout_families']);rows={r['scenario_id']:r for r in sets['training'] if r['scenario_id'] in held};es=[];skips=0
 for l in a.pairs.open():
  q=json.loads(l);sid=q['spec']['family_id'];
  if sid not in rows:continue
  assert audit_pair(q)['ok'] and paired(q['spec'],steps=q['runs']['A']['requested_steps'])['runs']==q['runs']
  for n in ('A','B','NO_EVENT'):
   e=make_example(rows[sid],q,n)
   if e is None:skips+=1
   else:es.append(e)
 if not es:raise ValueError('no full-window heldout challenge')
 model,adapter=load_model(a.run,a.adapter,es[0]['x']);bridge=CausalWorldBridge(model,adapter);zero=eval_rows(bridge,es,'zero');physical=eval_rows(bridge,es,'physical');adapter.load_state_dict(torch.load(w,weights_only=True,map_location='cpu'));learned=eval_rows(bridge,es,'learned');r=dict(scope='SAME_DECLARED_ADAPTER_HELDOUT_PARENT_CHALLENGE',families=sorted({e['row']['scenario_id'] for e in es}),examples=len(es),truncated_or_unbound=skips,results=dict(zero=zero,physical=physical,learned=learned),formal_sc=False,real_world_training_allowed=False);a.output.mkdir(parents=True,exist_ok=False);(a.output/'summary.json').write_text(json.dumps(r,indent=2));print({k:{m:v for m,v in x.items() if m!='rows'} for k,x in r['results'].items()})
