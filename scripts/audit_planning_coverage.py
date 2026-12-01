#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.planning_coverage import curved_rows,minimum_cover,select_verified,signature
from rampd_core.task_commitment_game import Route,World,Task,CommitmentGame
from rampd_core.task_policy_search import continuation_signature
from itertools import combinations

def run(certs,out):
    out.mkdir(parents=True,exist_ok=False);reports={}
    for t in (1,2):
        rows,policies,r=curved_rows(certs,t,copies=4);order=['upper',*[x for x in rows if x.startswith('upper_copy')],'lower'];priority=sorted(policies, key=lambda p:('lower=lower' in p,p)) # wrong high-priority policy first
        cov=minimum_cover(rows,order);assert 'lower' in cov['selected'] and len(cov['selected'])==2;assert signature(rows,cov['selected'])==signature(rows,order)
        search=select_verified(rows,order,priority);short=select_verified(rows,order,priority,budget=1);reports[str(t)]=dict(coverage=cov,search=search,budget_one=short,policies=policies,rows=rows,full_replay_status=r['status'],ranks=r.get('kernel',{}).get('rank_pairs'),fixed_family_only=True)
    a=Route('A','left',0,8,3,1);b=Route('B','right',0,9,3,1);c=Route('C','detour',0,12,9,1);g=CommitmentGame([World('a',(a,c),3,'A'),World('b',(b,c),3,'B'),World('c',(b,c),4,'B'),World('b_copy',(b,c),3,'B')],Task('goal',12,('A','B','C')))
    root=g.criticality();root_cov=tuple(i for i,w in enumerate(g.worlds) if w.name in root['minimum_root_constraint_covers'][0]);root_sig=continuation_signature(g,root_cov);best=None
    for n in range(1,len(g.root)+1):
        best=next((C for C in combinations(g.root,n) if continuation_signature(g,C)['mismatch']==0),None)
        if best:break
    result=dict(scope='FINITE_COMPLETE_POLICY_FAMILY_AND_DECLARED_SAFE_WAIT_CELLS_ONLY',curved=reports,temporal=dict(root_cover=root_cov,root_mismatch=root_sig['mismatch'],continuation_cover=best,full_cells=continuation_signature(g)['cells'],continuation_mismatch=continuation_signature(g,best)['mismatch']),formal_sc=False,hard_support_reduction_allowed=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--certificates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(json.loads(a.certificates.read_text()),a.output);print(r['temporal'],{k:v['search']['status'] for k,v in r['curved'].items()})
