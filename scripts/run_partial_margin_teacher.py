#!/usr/bin/env python3
import argparse,json,sys,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.shared_resource_scenario import simulate,ROSTER
from rampd_core.affine_margin_teacher import shared_collision_margin

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);rows=[]
 for seed,variant in itertools.product(range(8),range(4)):
  params=[{},dict(ego_wait_ticks=12),dict(ack_delay_ticks=3),dict(initial_ack_delay_ticks=5,release_delays=dict(zip(ROSTER,(3,0,2,1))))][variant];rows.append(shared_collision_margin(simulate(seed=seed,**params)))
 from fractions import Fraction
 out=dict(scope='DECLARED_COLLISION_COMPONENT_NOT_FULL_MARGIN',runs=len(rows),pair_slabs=sum(r['pair_slabs'] for r in rows),contact_slabs=sum(r['contact_slabs'] for r in rows),minimum_axis_margin_m=str(min(Fraction(r['collision_axis_margin_m']) for r in rows)),formal_heads_authorized=False);(a.output/'summary.json').write_text(json.dumps(out,indent=2));(a.output/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));print(out)
if __name__=='__main__':main()
