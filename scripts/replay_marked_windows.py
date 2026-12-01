#!/usr/bin/env python3
"""Re-evaluate uploaded marked weights; all horizons use identical cutoffs."""
import argparse,sys,json
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from train_public_marked_grid import data,metrics
from rampd_core.learning.marked_transition import protocol_marked_log_probs,marked_prefix
from rampd_core.datasets.factual_dataset import file_sha

def run(root,out):
    torch.set_num_threads(1);source=root/'transition_labels';gate=json.loads((root/'transition_audit/summary.json').read_text())
    if gate['status']!='DECLARED_LABEL_REPLAY_PASS' or gate['files']!={n:file_sha(source/n) for n in ('source_runs.jsonl','training.jsonl','validation.jsonl')}:raise ValueError('source binding')
    x,y,key,_,H=data(source,'training');v,t,kv,g,H2=data(source,'validation');assert H==H2
    result={};errors=[]
    def evaluate(p,head,j):
        rows={}
        for h in range(1,H+1):
            q=marked_prefix(p,h).exp();yy=torch.where(t[:,j]>3*h,0,t[:,j]);groups=defaultdict(set)
            for k,l in zip(g,yy.tolist()):groups[k].add(l)
            amb=torch.tensor([len(groups[k])>1 for k in g]);rows[str(h)]=metrics(q,yy,h,amb)
        return rows
    with torch.no_grad():
        for j,head in enumerate(('event','observation')):
            d=defaultdict(lambda:torch.ones(1+3*H));base=torch.ones(1+3*H)
            for k,l in zip(key,y[:,j].tolist()):d[k][l]+=1;base[l]+=1
            p=torch.stack([d[k] if k in d else base for k in kv]);p=p/p.sum(-1,keepdim=True);r={'signal_age':evaluate(p.log(),head,j)}
            for seed in (7,17,27):
                old=json.loads((root/f'marked_{seed}/summary.json').read_text())
                for mode in ('direct','factor'):
                    m=torch.nn.Sequential(torch.nn.Linear(x.shape[1],48),torch.nn.SiLU(),torch.nn.Linear(48,32),torch.nn.SiLU(),torch.nn.Linear(32,1+3*H if mode=='direct' else 4*H));w=root/f'marked_{seed}/{head}_{mode}.pt';m.load_state_dict(torch.load(w,weights_only=True,map_location='cpu'));z=m(v);lp=z.log_softmax(-1) if mode=='direct' else protocol_marked_log_probs(z[:,:H],z[:,H:].reshape(-1,H,3),torch.ones(len(z),H,3,dtype=torch.bool));r[f'{mode}_{seed}']=evaluate(lp,head,j)
                    e=max(abs(r[f'{mode}_{seed}'][str(H)][k]-vv) for k,vv in old['results'][head][mode].items() if vv is not None);errors.append(e)
            result[head]=r
    out.mkdir(parents=True,exist_ok=False);report=dict(scope='UPLOADED_DECLARED_WEIGHTS_SAME_CUTOFFS_NOT_NEW_TRAINING',rows=len(v),weights_replayed=12,max_metric_replay_error=max(errors),results=result,formal_sc=False);(out/'summary.json').write_text(json.dumps(report,indent=2));print('weights',len(errors),'max error',max(errors))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('audit must run without -O')
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
