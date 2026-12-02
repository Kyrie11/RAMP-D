#!/usr/bin/env python3
"""Re-use archived finite teacher receipts; no new Native certification."""
import argparse,json,sys,itertools
from collections import defaultdict,Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.learning.planning_evidence import finite_policy_targets
from rampd_core.sc_critical_teacher import witness_roles


def run(task,report,certs,out):
    s=json.loads((task/'summary.json').read_text());r=json.loads(report.read_text());labels=task/'labels.jsonl';digest=file_sha(certs)
    if s['certificate_sha256']!=digest or r['certificate_sha256']!=digest or s['label_sha256']!=file_sha(labels) or r['scope']!='LAZY_NATIVE_FIXED_PUBLIC_POLICY_FAMILY_ONLY':raise ValueError('source binding')
    groups=defaultdict(list)
    for z in map(json.loads,labels.open()):
        if z['scope']!='FIXED_CURVED_PREFIX_AND_TWO_TAIL_CANDIDATES' or z['formal_sc'] or z['general_deferral'] is not None:raise ValueError('scope')
        groups[(z['split'],z['family'],z['receipt'],z['deadline'])].append(z)
    counts=Counter();derived=[]
    for (split,f,receipt,deadline),rs in sorted(groups.items()):
        opts=set(itertools.product(('upper','lower'),repeat=2)) if receipt==1 else {('upper','upper'),('lower','lower')}
        if len(rs)!=len(opts) or {tuple(x['choices']) for x in rs}!=opts:raise ValueError('finite candidate roster')
        v=[z['viability'] for z in rs];target=1 if 1 in v else 0 if all(x==0 for x in v) else -1
        counts[f'{split}/finite_viability/{target}']+=1;counts[f'{split}/candidate_rows']+=len(rs);counts[f'{split}/margin_rows']+=sum(z['viability']==1 for z in rs);counts[f'{split}/known_protocol_clock']+=len(rs);counts[f'{split}/true_general_deferral']+=sum(z['general_deferral'] is not None for z in rs)
        derived.append(dict(split=split,family=f,receipt=receipt,deadline=deadline,viability=target,scope='FIXED_DECLARED_POLICY_CLASS_ONLY',candidate_bindings=[z['binding'] for z in rs],certified_margin_targets=[z['margin_components'] for z in rs if z['viability']==1],general_deferral=None,formal_sc=False))
    tables={}
    for receipt,src in r['reports'].items():
        table=src['table'];ids=sorted(next(iter(table.values())));rows={w:dict(history=['SILENCE',w] if receipt=='1' else ['SILENCE','SILENCE',w],policies={}) for w in ids}
        for p,cells in table.items():
            if set(cells)!=set(ids):raise ValueError('world roster')
            for w,c in cells.items():
                ok=c['verdict']=='PASS';rows[w]['policies'][p]=dict(verdict=c['verdict'],margin=min(c['margins'].values()) if ok else None,margin_components=c['margins'] if ok else {},completion=c['completion'])
        # Archived report explicitly declares this finite family exhaustive.
        targets=finite_policy_targets(rows,complete_policy_class=True);tokens=witness_roles(rows)
        tables[receipt]=dict(targets=targets,role_tokens=len(tokens['tokens']),local_opportunities=sum(z['role']=='opportunity' for z in tokens['tokens']))
    out.mkdir(parents=True,exist_ok=False);(out/'finite_task_groups.jsonl').write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in derived));res=dict(scope='REUSE_ARCHIVED_FINITE_EVIDENCE_NOT_NEW_NATIVE_OR_GENERAL_SC',counts=dict(counts),task_groups=len(derived),tables=tables,labels_sha256=file_sha(labels),certificates_sha256=digest,report_sha256=file_sha(report),formal_sc=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(res,indent=2,allow_nan=False));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task-dir',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--certificates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.task_dir,a.report,a.certificates,a.output))
