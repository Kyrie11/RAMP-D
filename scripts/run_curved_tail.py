#!/usr/bin/env python3
import argparse,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_tail_reference import run,rank_zero
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.output);r['sc_kernel']=rank_zero([json.loads((a.output/f'control_{i}.json').read_text()) for i in range(3)]);(a.output/'summary.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='rows'});raise SystemExit(0 if r['viability_declared_positive'] else 2)
