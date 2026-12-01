#!/usr/bin/env python3
"""Recompute scoped continuous labels from actual witnesses, never from flags.
Scope/quantity must survive collation; no generic continuous negative labels."
"""
import argparse,json,sys,hashlib
from fractions import Fraction as Q
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.restricted_sc_chain import run_chain,WORLDS
from rampd_core.continuous_corridor_reference import CorridorWorld,verify
from rampd_core.curved_tail_reference import check,rank_zero

def export(previous,curved,out):
    out.mkdir(parents=True,exist_ok=False);rows=[]
    def add(head,quantity,scope,target,source,**extra):
        rows.append(dict(head=head,quantity=quantity,scope=scope,target=target,source_sha256=source,formal_sc=False,full_joint_training_allowed=False,**extra))
    for name in ('straight','branch'):
        if name=='straight':source=previous/'continuous/summary.json';cert=previous/'continuous_native';worlds=WORLDS;deadline=Q(16);tick=Q(1,2)
        else:
            cfg=json.loads((previous/'restricted_branch/scenario.json').read_text());worlds=tuple(CorridorWorld(**w) for w in cfg['worlds']);deadline=Q(cfg['deadline']);tick=Q(cfg['tick']);source=previous/'restricted_branch/continuous.json';cert=previous/'restricted_branch/native'
        r=run_chain(source,cert,worlds,deadline,tick);binding=dict(policy=r['source_sha256'],certificates={w:x['native_certificate_sha256'] for w,x in r['worlds'].items()});sha=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest();scope=r['scope'];add('viability','EXISTS_VERIFIED_FIXED_RESTRICTED_POLICY',scope,1,sha,rank=r['root_rank'],binding=binding)
        for w,x in r['worlds'].items():
            add('margin','LONGITUDINAL_SEPARATION_LOWER_M',scope,x['collision_lower'],sha,world=w,binding=binding);add('margin','ROAD_LOWER_M',scope,x['road_lower'],sha,world=w,binding=binding)
        # An upper bound on latest START is implied by the fixed eight-second
        # tail and deadline. The stationary WAIT is safe in this declared model.
        latest=deadline-Q(8);safe=latest>=0 and all(verify(w,latest,deadline,substep=Q(1,32))['ok'] for w in worlds)
        add('deadline','FIXED_TAIL_LATEST_START_NOT_BRANCH_DEFERRAL',scope,dict(lower=str(latest) if safe else None,upper=str(latest) if latest>=0 else None),sha,verified_fixed_wait_tail=safe,binding=binding)
    certs=[json.loads((curved/f'control_{i}.json').read_text()) for i in range(3)];r=check(certs);kernel=rank_zero(certs);binding=dict(certificates=[hashlib.sha256((curved/f'control_{i}.json').read_bytes()).hexdigest() for i in range(3)],contract_digest=kernel['contract_digest'] if kernel else None,goal=r['goal'],scope=r['scope']);sha=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest();scope=r['scope'];add('viability','EXISTS_VERIFIED_CURVED_FIXED_CONTROL_TAIL',scope,1 if kernel is not None else None,sha,rank=0 if kernel else None,binding=binding)
    for name in ('road_lower','collision_axis_lower'):
        add('margin',name.upper()+'_M',scope,min(x[name] for x in r['rows']) if r['safetube'] else None,sha,binding=binding)
    add('deadline','GENERAL_CONTINUOUS_BRANCH_DEFERRAL',scope,dict(lower=None,upper=None),sha,binding=binding)
    # Arithmetic smoke checks, grouping by exact semantic AND scope. No optimizer
    # or generic joint-training authorization is issued for these tiny positives.
    import torch
    from collections import defaultdict
    from rampd_core.learning.supervision_objectives import viability_term,margin_bound_term,deadline_term
    groups=defaultdict(list);diagnostics=[]
    for row in rows:groups[(row['head'],row['quantity'],row['scope'])].append(row)
    for (head,quantity,scope),group in groups.items():
        n=len(group);p=torch.zeros(n,dtype=torch.float64,requires_grad=True);allow=torch.ones(n,dtype=torch.bool)
        if head=='viability':term=viability_term(p,torch.tensor([-1 if r['target'] is None else r['target'] for r in group]),allow)
        elif head=='margin':
            known=torch.tensor([r['target'] is not None for r in group]);y=torch.tensor([float(Q(r['target'])) if r['target'] is not None else 0. for r in group],dtype=torch.float64);term=margin_bound_term(p,y,known,allow)
        else:
            known=[torch.tensor([r['target'][k] is not None for r in group]) for k in ('lower','upper')];v=[torch.tensor([float(Q(r['target'][k])) if r['target'][k] is not None else 0. for r in group],dtype=torch.float64) for k in ('lower','upper')];term=deadline_term(p,*v,*known,allow)
        if term.value is not None:
            term.value.backward();assert torch.isfinite(p.grad).all()
        diagnostics.append(dict(head=head,quantity=quantity,scope=scope,denominator=term.denominator,finite_gradient=term.value is not None))
    (out/'labels.jsonl').write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in rows));(out/'summary.json').write_text(json.dumps(dict(status='SCOPED_MATH_LABELS_REPLAYED',rows=len(rows),known_positive=sum(x['head']=='viability' and x['target']==1 for x in rows),diagnostic_gradients=diagnostics,general_deferral_authorized=False,unrestricted_negative_authorized=False,full_joint_training_allowed=False,formal_sc=False,labels_sha256=hashlib.sha256((out/'labels.jsonl').read_bytes()).hexdigest()),indent=2));print((out/'summary.json').read_text())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--previous',type=Path,required=True);p.add_argument('--curved',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();export(a.previous,a.curved,a.output)
