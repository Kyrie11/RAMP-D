#!/usr/bin/env python3
"""Create teacher roles from a hash-bound *archived* Native replay table.
No new certificate replay; no learned scorer or online authorization.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.sc_critical_teacher import witness_roles,rank_coverage


def run(report,certs,out):
    src=json.loads(report.read_text())
    if src['scope']!='LAZY_NATIVE_FIXED_PUBLIC_POLICY_FAMILY_ONLY' or src['formal_sc'] is not False or src['certificate_sha256']!=file_sha(certs):raise ValueError('teacher scope or identity')
    out.mkdir(parents=True,exist_ok=False);res={}
    for receipt,r in sorted(src['reports'].items()):
        table=r['table'];ids=sorted(next(iter(table.values())))
        rows={w:dict(history=['SILENCE',w] if receipt=='1' else ['SILENCE','SILENCE',w],policies={}) for w in ids}
        for p,cells in table.items():
            if set(cells)!=set(ids):raise ValueError('incomplete table')
            for w,c in cells.items():
                good=c['verdict']=='PASS';rows[w]['policies'][p]=dict(verdict=c['verdict'],margin=min(c['margins'].values()) if good else None,margin_components=c['margins'] if good else {},completion=c['completion'])
        t=witness_roles(rows);(out/f'teacher_receipt_{receipt}.json').write_text(json.dumps(t,indent=2));res[receipt]=dict(worlds=len(ids),policies=len(table),tokens=len(t['tokens']),orders={','.join(order):[rank_coverage(t,order,k) for k in range(1,len(ids)+1)] for order in (ids,list(reversed(ids)))})
    s=dict(scope='ARCHIVED_NATIVE_FINITE_TABLE_ROLE_LABELS_NOT_ONLINE_OR_SC',report_sha256=file_sha(report),certificate_sha256=file_sha(certs),results=res,formal_sc=False,training_allowed=False);(out/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False));return s

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);p.add_argument('--certificates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.report,a.certificates,a.output)
