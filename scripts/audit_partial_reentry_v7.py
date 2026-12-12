#!/usr/bin/env python3
"""Validate existing V6 reentry targets and exercise existing partial-set loss.
Offline evidence only: history_state is logged truth, not public sensor history.
V6 bin 0 = no event within window; loss convention puts survival LAST.
"""
import argparse,json,math,sys
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.event_loss import event_clock_nll
from rampd_core.learning.supervision_objectives import occupancy_term
import torch

def mask_for(allowed,H):
    if type(H) is not int or H<1 or not allowed or sorted(set(allowed))!=allowed or any(type(j) is not int or not 0<=j<=H for j in allowed):raise ValueError('reentry support')
    return [j in allowed for j in range(1,H+1)]+[0 in allowed]

def validate(r):
    if canonical_digest({k:v for k,v in r.items() if k!='digest'})!=r['digest']:raise ValueError('row digest')
    if any(r[k] is not False for k in ('training_allowed','online_allowed','formal_sc')) or not r['history_is_offline_sampled_truth']:raise ValueError('source permission')
    H=r['horizon_steps'];a=r['first_reentry_allowed'];m=mask_for(a,H)
    if r['first_reentry_allowed_mask']!=[j in a for j in range(H+1)] or r['reentry_allowed']!=sorted({j>0 for j in a}):raise ValueError('inconsistent reentry support')
    t0,t1=r['cutoff_time_s'],r['end_time_s'];ts=r['first_reentry_times_s']
    if not (math.isfinite(t0) and math.isfinite(t1) and t1>t0) or len(ts)!=len(a) or any((t is not None if j==0 else t is None or not math.isfinite(t) or not t0<t<=t1) for j,t in zip(a,ts)):raise ValueError('event clock')
    positive=[t for t in ts if t is not None]
    if any(b<=a for a,b in zip(positive,positive[1:])):raise ValueError('time ordering')
    return m

def loss_demo(m):
    a=torch.tensor([m],dtype=torch.bool);x=torch.zeros((1,len(m)),requires_grad=True);loss=event_clock_nll(x,a,torch.tensor([True]));expected=math.log(len(m)/sum(m))
    if all(m):
        if loss is not None:raise ValueError('full support has no signal')
        return None
    if loss is None or abs(float(loss.detach())-expected)>1e-6:raise ValueError('partial loss parity')
    loss.backward()
    if not torch.isfinite(x.grad).all() or abs(float(x.grad.sum()))>1e-6:raise ValueError('gradient')
    return float(loss.detach())

def run(source,out):
    source,out=map(Path,(source,out));s=json.loads((source/'summary.json').read_text());p=source/'rows.jsonl';h=file_sha(p)
    if h!=s['files'][p.name] or s['training_allowed'] is not False:raise ValueError('source binding')
    # Check exact source files rather than trusting the label row's path alone.
    refs={v['path']:v['sha256'] for v in s['sources']}
    for path,digest in refs.items():
        if file_sha(Path(path))!=digest:raise ValueError('geometry source hash')
    counts=Counter();patterns=set();seen=set();categories=Counter()
    for line in p.open():
        r=json.loads(line);m=validate(r);key=(r['source_path'],r.get('scenario_id',r.get('family')),r.get('arm'),r['actor_id'],r['resource_id'],r['cutoff_index'])
        if key in seen or refs.get(r['source_path'])!=r['source_sha256']:raise ValueError('row/source identity')
        seen.add(key);split=r['split'];counts[split+':rows']+=1
        cat='positive' if r['reentry_allowed']==[True] else 'negative_within_horizon' if r['reentry_allowed']==[False] else 'ambiguous';categories[split+':'+cat]+=1
        counts[split+':'+('full_support_no_gradient' if all(m) else 'informative_time_support')]+=1
        counts[split+':'+('binary_informative' if len(r['reentry_allowed'])==1 else 'binary_unknown')]+=1
        # Exercise each distinct support shape, not a network fit.
        pattern=tuple(m)
        if pattern not in patterns:loss_demo(m);patterns.add(pattern)
    if any(s['counts'].get(k,0)!=v for k,v in categories.items()) or sum(v for k,v in s['counts'].items() if k.endswith((':positive',':negative_within_horizon',':ambiguous')))!=len(seen):raise ValueError('count binding')
    if file_sha(p)!=h:raise ValueError('source changed')
    # Verify unknown occupancy gives zero direct gradient under existing kernel.
    x=torch.tensor([0.,0.,0.],requires_grad=True);term=occupancy_term(x,torch.tensor([True,False,False]),torch.tensor([True,False,True]),torch.ones(3,dtype=torch.bool));term.value.backward();assert term.denominator==2 and x.grad[1]==0
    out.mkdir(parents=True,exist_ok=False);res=dict(scope='EXISTING_PARTIAL_REENTRY_AND_OCCUPANCY_LOSS_REVIEW',source_sha256=h,counts=dict(counts),categories=dict(categories),distinct_supports_tested=len(patterns),unknown_occupancy_gradient=float(x.grad[1]),training_allowed=False,online_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(res,indent=2));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.source,a.output),indent=2))
