#!/usr/bin/env python3
"""Use same hypothetical paths for all marks, not independent draws. Test
marginal support and joint support separately on replayed declared sources."""
import argparse,json,sys,math
from pathlib import Path
from collections import defaultdict
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
from rampd_core.datasets.world_distribution import public_frame,coupled_mark_mass,proposal_on_support
from rampd_core.datasets.factual_dataset import file_sha
from train_public_marked_grid import data
from audit_joint_transition_labels import audit
import numpy as np
import torch

def marked_model(D,H):return torch.nn.Sequential(torch.nn.Linear(D,48),torch.nn.SiLU(),torch.nn.Linear(48,32),torch.nn.SiLU(),torch.nn.Linear(32,1+3*H))

def run(source,marked,out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);audit(source,out/'audit');report=json.loads((marked/'summary.json').read_text())
    if report['audit_sha256']!=file_sha(out/'audit/summary.json'):raise ValueError('marked source binding')
    x,y,_,_,H=data(source,'validation');heads=[]
    for name in ('event','observation'):
        m=marked_model(x.shape[1],H);m.load_state_dict(torch.load(marked/f'{name}_direct.pt',map_location='cpu',weights_only=True));m.eval()
        with torch.no_grad():heads.append(m(x).softmax(-1).double().numpy())
    runs={r['digest']:r for r in map(json.loads,(source/'source_runs.jsonl').open())};keys={}
    for d,r in runs.items():
        if r['family']<6:continue
        h=[]
        for k,fr in enumerate(r['frames']):h.append(public_frame(fr));keys[d,k]=(r['family'],r['wait'],r['green'],k,tuple(h))
    groups=defaultdict(list)
    for i,q in enumerate(map(json.loads,(source/'validation.jsonl').open())):groups[keys[q['source_run_digest'],q['cutoff_tick']]].append(i)
    marks=y.tolist();sums=defaultdict(float);amb=0;bad=0
    for ix in groups.values():
        e,o=zip(*(marks[i] for i in ix));q=[h[ix[0]] for h in heads];n=len(ix);p=coupled_mark_mass(e,o,[1/n]*n);a,b=[proposal_on_support(h,m,support_complete=True) for h,m in zip(q,(e,o))];joint=set(p['joint']);aa,bb=a['proposed_mark_probabilities'],b['proposed_mark_probabilities'];assert aa is not None and bb is not None
        raw=1-sum(q[0][i]*q[1][j] for i,j in joint);projected=1-sum(aa[i]*bb[j] for i,j in joint);true=p['independent_unsupported_mass'];amb+=n*(len(joint)>1);bad+=n*(true>1e-10)
        for k,v in [('raw_independent_unsupported',raw),('separately_projected_independent_unsupported',projected),('true_marginals_independent_unsupported',true),('coupled_unsupported',0.),('event_unrepresented_mass',a['unrepresented_mass']),('observation_unrepresented_mass',b['unrepresented_mass'])]:sums[k]+=n*max(0.,v)
    result=dict(scope='DECLARED_FULL_PREFIX_COUPLED_MARK_REFERENCE_NOT_REAL_SUPPORT',groups=len(groups),rows=len(marks),ambiguous_rows=amb,independent_true_marginal_conflict_rows=bad,metrics={k:v/len(marks) for k,v in sums.items()},hard_support_reduction_allowed=False,formal_sc=False,full_joint_training_allowed=False,weight_hashes={n:file_sha(marked/n) for n in ('event_direct.pt','observation_direct.pt')});(out/'summary.json').write_text(json.dumps(result,indent=2));print(result);return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--marked',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.marked,a.output)
