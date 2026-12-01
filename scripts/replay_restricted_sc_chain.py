#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.restricted_sc_chain import run_chain,WORLDS
from rampd_core.continuous_corridor_reference import CorridorWorld
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--certificates',type=Path,required=True);p.add_argument('--scenario',type=Path,help='explicit external declared scenario');p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 try:
  cfg=json.loads(a.scenario.read_text()) if a.scenario else None;worlds=tuple(CorridorWorld(**w) for w in cfg['worlds']) if cfg else WORLDS;r=run_chain(a.source,a.certificates,worlds,Q(cfg['deadline']) if cfg else Q(16),Q(cfg['tick']) if cfg else Q(1,2))
 except (ValueError,KeyError,RuntimeError,OSError,ImportError,AssertionError,TypeError) as exc:
  r=dict(status='UNKNOWN_RESTRICTED_CHAIN_REPLAY_UNPROVED',reason=str(exc),formal_sc=False,full_joint_training_allowed=False)
 (a.output/'summary.json').write_text(json.dumps(r,indent=2));print(r['status'],r.get('root_rank'),[(k,v['post_segments'],v['collision_lower']) for k,v in r.get('worlds',{}).items()]);sys.exit(0 if r.get('post') else 2)
