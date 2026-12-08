#!/usr/bin/env python3
"""Export same-prefix finite candidate bank evidence and shadow order replay.
Archived receipts alone never constitute new certificates. Full candidate-bank
negatives are NOT general continuous viability negatives. Budget = checks only.
"""
import argparse,json,sys,math
from collections import defaultdict,Counter
from itertools import product
from pathlib import Path
import torch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from train_curve_task_heads import TaskHeads,pack,generate,file_sha
from rampd_core.datasets.split_manifest import canonical_digest


def group_rows(rows):
    groups=defaultdict(list);families={};bindings=set()
    for r in rows:
        if r['scope']!='FIXED_CURVED_PREFIX_AND_TWO_TAIL_CANDIDATES' or r['formal_sc'] is not False or r['viability'] not in (-1,0,1) or r['general_deferral'] is not None:raise ValueError('teacher scope')
        if r['split'] not in ('training','validation') or families.setdefault(r['family'],r['split'])!=r['split'] or r['binding'] in bindings:raise ValueError('family or binding')
        bindings.add(r['binding']);groups[r['family'],r['receipt'],r['deadline']].append(r)
        if len(r['inputs'])!=9 or not all(math.isfinite(x) for x in r['inputs']) or r.get('observation_separation',r['receipt'])!=r['receipt'] or (r.get('fixed_candidate_decision') is not None and r['viability']!=1):raise ValueError('task quantity scope')
        if len(r['margin_components'])!=2 or any(x is not None and not math.isfinite(x) for x in r['margin_components']) or (r['viability']!=1 and any(x is not None for x in r['margin_components'])):raise ValueError('margin scope')
    for key,g in groups.items():
        _,receipt,deadline=key
        roster=set(product(('upper','lower'),repeat=2)) if receipt==1 else {('upper','upper'),('lower','lower')} if receipt==2 else set()
        if deadline not in (3,4,5) or len(g)!=len(roster) or {tuple(r['choices']) for r in g}!=roster:raise ValueError('incomplete candidate bank')
        # Fixed scenario/prefix fields must agree. Choice encoding is public.
        if len({tuple(r['inputs'][:3]+r['inputs'][5:]) for r in g})!=1:raise ValueError('mixed prefix')
        for r in g:
            if r['inputs'][3:5]!=[float(x=='upper') for x in r['choices']]:raise ValueError('choice encoding')
    return groups


def bank_target(g):
    y=[r['viability'] for r in g]
    return 1 if 1 in y else 0 if all(x==0 for x in y) else -1


def orders(g,scores):
    # Cheap baseline is a public structural heuristic for this declared bank:
    # world order upper/lower, route avoiding its opposite-side obstacle.
    return {'fixed':list(range(len(g))),'public_structure':sorted(range(len(g)),key=lambda i:(-sum(x==w for x,w in zip(g[i]['choices'],('upper','lower'))),i)),'learned':sorted(range(len(g)),key=lambda i:(-scores[i],i))}


def run(task,out,certificates=None,score_receipt=None):
    task=Path(task);rep=json.loads((task/'summary.json').read_text());p=task/'labels.jsonl';w=task/'weights.pt'
    if file_sha(p)!=rep['label_sha256'] or rep['scope']!='SCOPED_CURVED_FIXED_CANDIDATE_TASK_SCORES_NOT_GENERAL_SC':raise ValueError('label receipt hash/scope')
    if score_receipt is not None:
        q=json.loads(Path(score_receipt).read_text())
        if q['label_sha256']!=file_sha(p) or q['weights_sha256']!=file_sha(w) or q['certificate_sha256']!=rep['certificate_sha256']:raise ValueError('archived score binding')
    rows=[json.loads(s) for s in p.open()];replayed=False
    if certificates is not None:
        if file_sha(certificates)!=rep['certificate_sha256']:raise ValueError('certificate hash')
        expected=generate(json.loads(Path(certificates).read_text()))
        if canonical_digest(rows)!=canonical_digest(json.loads(json.dumps(expected))):raise ValueError('certificate re-derivation mismatch')
        replayed=True
    groups=group_rows(rows);model=TaskHeads();model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True));model.eval();outrows=[];summary=Counter();totals={}
    for (f,t,d),g in groups.items():
        with torch.no_grad():scores=model(pack(g)[0])[0].tolist()
        if not all(math.isfinite(x) for x in scores):raise ValueError('nonfinite score')
        y=bank_target(g);split=g[0]['split'];summary[f'{split}:{y}']+=1
        order=orders(g,scores);first={k:next((j+1 for j,i in enumerate(v) if g[i]['viability']==1),None) for k,v in order.items()}
        if split=='validation':
            for k,v in order.items():
                q=totals.setdefault(k,dict(groups=0,positive_groups=0,found_by_budget={str(b):0 for b in (1,2,4)},checks_until_found_or_exhausted=0));q['groups']+=1;q['positive_groups']+=y==1;q['checks_until_found_or_exhausted']+=first[k] if first[k] is not None else len(g)
                for b in (1,2,4):q['found_by_budget'][str(b)]+=first[k] is not None and first[k]<=b
        outrows.append(dict(family=f,split=split,receipt=t,deadline=d,scope='EXACT_DECLARED_FIXED_CANDIDATE_BANK_ONLY',bank_digest=canonical_digest([r['binding'] for r in g]),bank_viability=y,bank_negative_scope='ALL_ENUMERATED_FIXED_CANDIDATES_ONLY',candidates=g,general_deferral=None,shadow_scores=scores if split=='validation' else None,shadow_order=order if split=='validation' else None,first_positive_rank=first if split=='validation' else None,training_allowed=False,formal_sc=False))
    out.mkdir(parents=True,exist_ok=False);q=out/'banks.jsonl';q.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in outrows));result=dict(scope='ARCHIVED_CERTIFICATE_LABEL_BANK_SHADOW_NOT_LIVE_VERIFIER',certificate_rederived=replayed,score_receipt_sha256=file_sha(score_receipt) if score_receipt is not None else None,certificate_sha256=rep['certificate_sha256'],label_sha256=file_sha(p),weights_sha256=file_sha(w),banks=len(groups),counts=dict(summary),validation_shadow=totals,output_sha256=file_sha(q),general_deferral_labels=0,training_allowed=False,online_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task-dir',type=Path,required=True);p.add_argument('--certificates',type=Path);p.add_argument('--score-receipt',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);print(run(a.task_dir,a.output,a.certificates,a.score_receipt))
