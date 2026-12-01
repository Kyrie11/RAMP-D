#!/usr/bin/env python3
"""Finite replayed world probabilities + independent marked heads as soft proposals.
No hard support reduction; no independence claim about the two auxiliary heads.
"""
import argparse,sys,json,math
from pathlib import Path
from collections import defaultdict
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch,numpy as np
from audit_joint_transition_labels import audit
from train_public_marked_grid import data
from rampd_core.datasets.world_distribution import public_frame
from rampd_core.datasets.factual_dataset import file_sha

def tilt(prior,marks,heads,strength):
    p=np.asarray(prior,dtype=np.float64);m=np.asarray(marks);q=np.asarray(heads,dtype=np.float64)
    if p.ndim!=1 or len(p)==0 or m.shape!=(len(p),2) or q.ndim!=2 or q.shape[0]!=2 or not np.isfinite(p).all() or (p<=0).any() or not np.isclose(p.sum(),1) or not np.isfinite(q).all() or (q<0).any() or not np.allclose(q.sum(1),1) or not np.issubdtype(m.dtype,np.integer) or (m<0).any() or (m>=q.shape[1]).any() or not math.isfinite(strength) or strength<0:raise ValueError('probability contract')
    log=np.log(p);missing=[]
    for j in range(2):
        marginal=np.bincount(m[:,j],weights=p,minlength=q.shape[1]);missing.append(float(q[j,marginal==0].sum()))
        # Ratio against the prior marginal, not multiplication as if heads
        # were independent sensor likelihoods. Floor is proposal-only.
        log+=strength*(np.log(np.maximum(q[j,m[:,j]],1e-12))-np.log(marginal[m[:,j]]))
    w=np.exp(log-log.max());w/=w.sum()
    if not np.isfinite(w).all() or (w<=0).any():raise ValueError('numerical proposal collapse')
    return w,missing

def run(source,weights,out):
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=False);gate=audit(source,out/'audit');report=json.loads((weights/'summary.json').read_text());assert report['scope']=='DECLARED_PUBLIC_HISTORY_ONLY_NO_HIDDEN_FUTURE_INPUT'
    if report['audit_sha256']!=file_sha(out/'audit/summary.json'):raise ValueError('marked weights source audit mismatch')
    x,y,_,_,H=data(source,'validation');heads=[]
    for name in ('event','observation'):
        model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],48),torch.nn.SiLU(),torch.nn.Linear(48,32),torch.nn.SiLU(),torch.nn.Linear(32,1+3*H));model.load_state_dict(torch.load(weights/f'{name}_direct.pt',weights_only=True,map_location='cpu'));model.eval()
        with torch.no_grad():heads.append(model(x).softmax(-1).double().numpy())
    heads=np.stack(heads,1);runs={r['digest']:r for r in map(json.loads,(source/'source_runs.jsonl').open())};keys={}
    for d,r in runs.items():
        if r['family']<6:continue
        h=[]
        for k,fr in enumerate(r['frames']):
            h.append(public_frame(fr));keys[d,k]=(r['family'],r['wait'],r['green'],k,tuple(h))
    groups=defaultdict(list);occ=[]
    for i,q in enumerate(map(json.loads,(source/'validation.jsonl').open())):
        groups[keys[q['source_run_digest'],q['cutoff_tick']]].append(i);occ.append(q['targets']['occupancy'])
    marks=y.numpy();occ=np.asarray(occ,dtype=float);stats={str(a):np.zeros(5) for a in (0,.25,1.)};missing=np.zeros(2);amb=0;max_mass_error=0
    for ix in groups.values():
        mm=marks[ix];cc=occ[ix];prior=np.full(len(ix),1/len(ix));q=heads[ix[0]]
        if not np.allclose(heads[ix],q,atol=1e-6):raise ValueError('same public history different head prediction')
        ambiguous=any(len(set(mm[:,j]))>1 for j in range(2));amb+=len(ix)*ambiguous
        for a in (0,.25,1.):
            w,miss=tilt(prior,mm,q,a);max_mass_error=max(max_mass_error,abs(w.sum()-1));marg=[np.bincount(mm[:,j],weights=w,minlength=q.shape[1]) for j in range(2)];nll=[-np.log(marg[j][mm[:,j]]) for j in range(2)];b=((np.tensordot(w,cc,axes=1)-cc)**2).mean((1,2));joint=np.array([-math.log(w[(mm==z).all(1)].sum()) for z in mm]);stats[str(a)]+=np.array([nll[0].sum(),nll[1].sum(),b.sum(),joint.sum(),len(ix)]);
        missing+=np.array(miss)*len(ix)
    result={a:dict(event_NLL=float(v[0]/v[4]),observation_NLL=float(v[1]/v[4]),occupancy_Brier=float(v[2]/v[4]),joint_mark_NLL=float(v[3]/v[4]),rows=int(v[4])) for a,v in stats.items()}
    raw=[float(-np.log(heads[np.arange(len(marks)),j,marks[:,j]]).mean()) for j in range(2)]
    report=dict(scope='FINITE_DECLARED_FULL_PUBLIC_HISTORY_REFERENCE_SOFT_HEAD_PROJECTION',groups=len(groups),rows=len(marks),ambiguous_rows=amb,raw_head_NLL=raw,unsupported_head_mass=(missing/len(marks)).tolist(),max_mass_error=max_mass_error,results=result,weight_hashes={n:file_sha(weights/n) for n in ('event_direct.pt','observation_direct.pt','summary.json')},formal_sc=False,hard_support_reduction_allowed=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(report);return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.weights,a.output)
