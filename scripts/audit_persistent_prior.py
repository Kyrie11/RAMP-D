#!/usr/bin/env python3
import argparse,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.persistent_prior import fit_factorized,probability
from rampd_core.datasets.joint_response_reference import rollout,IDS
from rampd_core.datasets.factual_dataset import file_sha
from itertools import product
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rs=list(map(json.loads,a.source.open()));train=[];val=[]
 for r in rs:
  cfg={k:r[k] for k in ('family','wait','ack','release','reaction','green','steps')};cfg['initial_ack']=r.get('initial_ack',0)
  if rollout(**cfg)!=r:raise ValueError('source replay')
  (train if r['family']<6 else val).append(r)
 q=fit_factorized(train,{i:range(4) for i in IDS[1:]});grid=[dict(zip(IDS[1:],c)) for c in product(range(4),repeat=3)];mass=sum(probability(q,c) for c in grid);assert abs(mass-1)<1e-10
 q.update(source_sha256=file_sha(a.source),train_runs=len(train),validation_runs=len(val),combinations=len(grid),prior_mass=mass,min_proposal=min(probability(q,c) for c in grid),validation_profile_NLL=-sum(math.log(probability(q,dict(zip(IDS[1:],r['reaction'][1:])))) for r in val)/len(val),scope='DECLARED_FACTORIAL_PRIOR_NOT_REAL_CORRELATION')
 a.output.mkdir(parents=True,exist_ok=False);(a.output/'summary.json').write_text(json.dumps(q,indent=2));print(q)
