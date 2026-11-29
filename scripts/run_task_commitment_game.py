#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.task_commitment_game import Route,World,Task,CommitmentGame

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 A=Route('A','left','0','8.25','3','1');B=Route('B','right','0','9.25','3','1');C=Route('COMMON','detour','0','12','9','1');task=Task('destination','12',('A','B','COMMON'))
 cases={}
 for label,t,common in [('early','3.25',False),('late','6.25',False),('late_common','6.25',True)]:
  worlds=[World('early_A',(A,)+( (C,) if common else ()),t,'A'),World('late_B',(B,)+( (C,) if common else ()),t,'B')];g=CommitmentGame(worlds,task);cases[label]=dict(grid=list(map(str,g.grid)),deadline=g.branch_deadline({'early_A':'A','late_B':'B'}),independent_refined_grid=g.independent_refined_grid(),full=g.solve(),criticality=g.criticality(),nominal_only=g.solve((0,)),nominal_replay_in_hidden_B=g.replay(1,next(iter(g.solve((0,))['policies'].values()))))
 # Distinct witnesses: A blocked by two alternative worlds, B by another.
 g=CommitmentGame([World('nominal',(A,B,C)),World('A_block_1',(B,C)),World('A_block_2',(B,C)),World('B_block',(A,C))],task)
 cases['constraint_cover']=dict(independent_refined_grid=g.independent_refined_grid(),full=g.solve(),criticality=g.criticality(),grid=list(map(str,g.grid)))
 (a.output/'summary.json').write_text(json.dumps(cases,indent=2)+'\n');print({k:(v['full']['viable'],v['criticality']['full_actions']) for k,v in cases.items()})
if __name__=='__main__':main()
