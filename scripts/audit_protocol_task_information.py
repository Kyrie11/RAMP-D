#!/usr/bin/env python3
"""Replay-bound learned paired marks -> common declared paths -> resource windows.
Compare prior, independent and coupled marks without changing support. The
fixed-query opportunity is not a new ego intervention or a Native certificate.
"""
import argparse,json,sys,math
from collections import defaultdict
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch
from train_public_marked_grid import data
from train_scoped_eight import marked_model
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.world_distribution import public_frame
from rampd_core.datasets.joint_response_reference import IDS
from rampd_core.learning.marked_coupling import MarkCoupling
from rampd_core.learning.task_information_bridge import resource_window_proposals

def run(source,receipt,marked,coupling,out):
    torch.set_num_threads(1)
    gate=json.loads(receipt.read_text()); report=json.loads((coupling/'summary.json').read_text()); mr=json.loads((marked/'summary.json').read_text())
    files={n:file_sha(source/n) for n in ('source_runs.jsonl','training.jsonl','validation.jsonl')}
    if gate.get('status')!='DECLARED_LABEL_REPLAY_PASS' or gate.get('formal_sc') is not False or gate.get('files')!=files or report['source_hashes']!=files or mr['audit_sha256']!=file_sha(receipt) or report['weights_sha256']!=file_sha(coupling/'coupling.pt'):raise ValueError('source binding')
    x,y,_,_,H=data(source,'validation');m=1+3*H;heads=[]
    for name in ('event','observation'):
        p=marked/(name+'_direct.pt')
        if report['input_checkpoint_hashes'][name]!=file_sha(p):raise ValueError('head identity')
        head=marked_model(x.shape[1],H);head.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));heads.append(head.eval())
    model=MarkCoupling(x.shape[1],m);model.load_state_dict(torch.load(coupling/'coupling.pt',map_location='cpu',weights_only=True));model.eval()
    with torch.no_grad():
        el,ol=[a(x).log_softmax(-1) for a in heads];ind=(el[:,:,None]+ol[:,None,:]).exp();joint=model(x,el,ol).exp()
    runs={r['digest']:r for r in map(json.loads,(source/'source_runs.jsonl').open()) if r['family']>=6};keys={}
    for d,r in runs.items():
        h=[]
        for k,fr in enumerate(r['frames']):
            h.append(public_frame(fr));keys[d,k]=(r['family'],r['wait'],r['green'],k,tuple(h))
    groups=defaultdict(list);labels=list(map(json.loads,(source/'validation.jsonl').open()))
    for i,q in enumerate(labels):groups[keys[q['source_run_digest'],q['cutoff_tick']]].append(i)
    totals={n:defaultdict(float) for n in ('prior','independent','coupled')};different=0;decision_groups=0;examples=[];ambiguous=0
    for key,ix in groups.items():
        paths=[];m0=torch.zeros(m,m,dtype=torch.float64)
        for i in ix:
            q=labels[i];d=q['source_run_digest'];k=q['cutoff_tick'];e,o=y[i].tolist();m0[e,o]+=1/len(ix)
            # Exact swept-contact evidence in the declared unit-step model;
            # permission is a separate query. Exclude ego from resource load.
            blocked=[any(runs[d]['frames'][t]['spans'][a] is not None for a in IDS[1:]) for t in range(k,k+H)]
            paths.append(dict(world_id=d,event=e,observation=o,blocked=blocked))
        if len({(p['event'],p['observation']) for p in paths})>1:ambiguous+=1
        if not torch.allclose(ind[ix],ind[ix[0]].expand(len(ix),-1,-1),atol=1e-6) or not torch.allclose(joint[ix],joint[ix[0]].expand(len(ix),-1,-1),atol=1e-6):raise ValueError('same public prefix unequal predictions')
        results={n:resource_window_proposals(q,paths) for n,q in [('prior',m0),('independent',ind[ix[0]]),('coupled',joint[ix[0]])]}
        valid=[not r['blocked_worlds'] for r in results['prior']['rows']];mixed=any(valid) and not all(valid);decision_groups+=mixed
        for n,r in results.items():
            t=totals[n];res=r['masses']['residual'];t['residual_sum']+=res;t['groups']+=1;t['rows']+=len(ix);t['row_weighted_residual_sum']+=res*len(ix)
            # Unrepresented mass cannot be interpreted as zero risk. Score
            # Brier bounds for all allowed allocations in each window.
            for row in r['rows']:
                frac=len(row['blocked_worlds'])/len(ix);lo,hi=row['blocked_mass_lower'],row['blocked_mass_upper'];t['brier_lower_sum']+=frac*(1-hi)**2+(1-frac)*lo**2;t['brier_upper_sum']+=frac*(1-lo)**2+(1-frac)*hi**2;t['windows']+=1
            if mixed:t['mixed_checks_sum']+=r['first_declared_clear_check'];t['mixed_first_clear']+=int(r['first_declared_clear_check']==1)
        if mixed and results['independent']['order']!=results['coupled']['order']:
            different+=1
            if len(examples)<12:examples.append(dict(family=key[0],wait=key[1],cutoff=key[3],worlds=len(ix),valid=valid,orders={n:r['order'] for n,r in results.items()},checks={n:r['first_declared_clear_check'] for n,r in results.items()},residual={n:r['masses']['residual'] for n,r in results.items()}))
    out.mkdir(parents=True,exist_ok=False)
    r=dict(scope='REPLAY_BOUND_FIXED_QUERY_RESOURCE_WINDOW_DIAGNOSTIC_NOT_FULL_REA_CCG_NATIVE_OR_CAUSAL',groups=len(groups),ambiguous_mark_groups=ambiguous,mixed_window_groups=decision_groups,changed_window_order_mixed_groups=different,results={n:dict(mean_residual=t['residual_sum']/t['groups'],row_weighted_residual=t['row_weighted_residual_sum']/t['rows'],mean_brier_outer_bounds=[t['brier_lower_sum']/t['windows'],t['brier_upper_sum']/t['windows']],mean_first_clear_checks=t['mixed_checks_sum']/decision_groups if decision_groups else None,first_clear_count=int(t['mixed_first_clear'])) for n,t in totals.items()},examples=examples,source_hashes=files,coupling_sha256=report['weights_sha256'],online_allowed=False,formal_sc=False,physical_authorization=False)
    (out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False));print({k:v for k,v in r.items() if k!='examples'});return r
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','audit-receipt','marked','coupling','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.source,a.audit_receipt,a.marked,a.coupling,a.output)
