#!/usr/bin/env python3
"""Replay-bound labels for one declared two-option curved task; no general labels."""
import argparse,json,sys,hashlib
from fractions import Fraction as Q
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import solve,digest
from rampd_core.learning.supervision_objectives import viability_term,margin_bound_term,deadline_term
import torch

def export(source,out):
    out.mkdir(parents=True,exist_ok=False);raw=source.read_bytes();certs=json.loads(raw);early=solve(certs,Q(1));late=solve(certs,Q(2));rows=[]
    def add(head,quantity,target,receipt):
        rows.append(dict(head=head,quantity=quantity,target=target,receipt_tick=receipt,scope=early['scope'],fixed_prefix='STRAIGHT_1S',source_sha256=hashlib.sha256(raw).hexdigest(),binding=digest(dict(certs=certs,receipt=receipt,scope=early['scope'])),formal_sc=False,full_joint_training_allowed=False))
    pos=early['status']=='VERIFIED_RESTRICTED_CURVED_CONDITIONAL_POLICY';neg=late['status']=='NO_COMMON_TAIL_AT_FIXED_PREFIX' and late['restricted_cross_collision_proved']
    add('viability','FIXED_PREFIX_TWO_TAIL_POLICY_CLASS',1 if pos else None,1);add('viability','FIXED_PREFIX_TWO_TAIL_POLICY_CLASS',0 if neg else None,2)
    if pos:
        for w in early['prefix']:
            slabs=early['prefix'][w]['rows']+early['checks'][w][w]['rows']
            for k in ('road_lower','collision_lower'):add('margin',k.upper()+'_M_'+w,min(s[k] for s in slabs),1)
    add('deadline','FIXED_PREFIX_BRANCH_DECISION_DEFERRAL_IN_DECLARED_OPTION_FAMILY',dict(lower=early['deferral']['lower'],upper=early['deferral']['upper']),1)
    add('deadline','FIXED_PREFIX_BRANCH_DECISION_DEFERRAL_IN_DECLARED_OPTION_FAMILY',dict(lower=None,upper=None),2)
    # T and D have separate quantity identifiers. Late task has no feasible D
    # witness in this class; its physical commitment upper is not a D target.
    for t in (1,2):add('deadline','EXACT_DECLARED_OBSERVATION_SEPARATION_TICK',dict(lower=str(t),upper=str(t)),t)
    for t in (1,2):add('deadline','GENERAL_CONTINUOUS_BRANCH_DEFERRAL',dict(lower=None,upper=None),t)
    from collections import defaultdict
    groups=defaultdict(list);diagnostics=[]
    for r in rows:groups[(r['head'],r['quantity'])].append(r)
    for (head,q),rr in groups.items():
        x=torch.zeros(len(rr),dtype=torch.float64,requires_grad=True);allow=torch.ones(len(rr),dtype=torch.bool)
        if head=='viability':term=viability_term(x,torch.tensor([-1 if r['target'] is None else r['target'] for r in rr]),allow)
        elif head=='margin':term=margin_bound_term(x,torch.tensor([r['target'] for r in rr],dtype=torch.float64),allow,allow)
        else:
            masks=[torch.tensor([r['target'][k] is not None for r in rr]) for k in ('lower','upper')];vals=[torch.tensor([float(Q(r['target'][k])) if r['target'][k] is not None else 0. for r in rr],dtype=torch.float64) for k in ('lower','upper')];term=deadline_term(x,*vals,*masks,allow)
        if term.value is not None:term.value.backward();assert torch.isfinite(x.grad).all()
        diagnostics.append(dict(head=head,quantity=q,denominator=term.denominator))
    f=out/'labels.jsonl';f.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));report=dict(rows=len(rows),positive=pos,restricted_negative=neg,diagnostics=diagnostics,labels_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),formal_sc=False,full_joint_training_allowed=False,general_deferral_authorized=False);(out/'summary.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--certificates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(export(a.certificates,a.output))
