#!/usr/bin/env python3
"""Exact finite safe-WAIT resource/goal test; not a continuous map or CCG certificate."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.task_commitment_game import Route,World,Task,CommitmentGame


def run():
    task=Task('destination','8',('A','B','DETOUR'))
    # A's local window and traversal are identical; only downstream tail changes.
    a=Route('A','shared','0','6','2','2');blocked=Route('A','shared','0','6','2','7')
    b=Route('B','alternative','0','6','2','2');d=Route('DETOUR','common_detour','0','8','4','3')
    cases={}
    for name,worlds in [('clear',[World('w0',(a,))]),('downstream_blocked',[World('w0',(blocked,))]),('early_receipt',[World('w0',(a,),2,'A'),World('w1',(b,),2,'B')]),('late_receipt',[World('w0',(a,),5,'A'),World('w1',(b,),5,'B')]),('late_with_detour',[World('w0',(a,d),5,'A'),World('w1',(b,d),5,'B')])]:
        g=CommitmentGame(worlds,task);v=g.solve();cases[name]=dict(viable=v['viable'],root_actions=v['root_actions'],replay=v['replay'],independent=g.independent_refined_grid(),deadline=g.branch_deadline({'w0':'A','w1':'B'}) if len(worlds)==2 else None)
    return dict(scope='EXACT_FINITE_SAFE_WAIT_AND_DECLARED_TAIL_NOT_CONTINUOUS_CCG',cases=cases,training_allowed=False,formal_sc=False,physical_authorization=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run();a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print({k:(v['viable'],v['root_actions']) for k,v in r['cases'].items()})
