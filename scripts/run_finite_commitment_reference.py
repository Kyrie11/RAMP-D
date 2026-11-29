#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.finite_commitment_reference import BranchWorld,commitment_reference
from rampd_core.finite_wait_reference import finite_criticality

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 def pair(a,b):return [BranchWorld('a','A',8,3,a),BranchWorld('b','B',9,3,b)]
 cases={'early':commitment_reference(pair(3,4)),'late':commitment_reference(pair(6,7)),'late_common':commitment_reference(pair(6,7),common_travel=10),'uncertain_silence':commitment_reference(pair(None,None)),'mixed_delivery':commitment_reference(pair(3,4)+[BranchWorld('a_loss','A',8,3,None),BranchWorld('b_loss','B',9,3,None)])}
 (a.output/'commitment.json').write_text(json.dumps(cases,indent=2,allow_nan=False));(a.output/'coalition.json').write_text(json.dumps(finite_criticality((5,7,8),14,coalitions=True),indent=2,allow_nan=False));print({k:(v['D_defer_ticks'],v['T_sep_ticks'],v['ICG_positive'],v['finite_viable']) for k,v in cases.items()})
if __name__=='__main__':main()
