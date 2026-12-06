#!/usr/bin/env python3
"""Fresh Native verification of proposed policies. No optimality or physical claim."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL
from rampd_core.multistage_resource_planner import check_public,verify_candidate

def run(source,reference):
 p=source/'rows.json';q=reference/'rows.json';rows=json.loads(p.read_text());ref={r['family']:r['task'] for r in json.loads(q.read_text())};seen=set();checks=[]
 for r in rows:
  i=r['family'];task=r['task'];policy=r['policy'];support=tuple(task['worlds'])
  if i in seen or task!=ref[i]:raise ValueError('task identity')
  seen.add(i)
  if policy is None:
   if r['augmented'].startswith('CERTIFIED'):raise ValueError('missing policy')
   continue
  if not r['augmented'].startswith('CERTIFIED'):raise ValueError('authorization scope')
  check_public(task,support,{w:z['path'] for w,z in policy.items()},0)
  for w,z in policy.items():
   v=verify_candidate(task,INITIAL,z['path'],z['certificates'],w)
   if v['status']!='PASS':raise ValueError('independent policy replay rejected')
   checks.append(dict(family=i,world=w,status=v['status'],endpoint=v['endpoint'],slabs=len(v['rows']),margin=v['margin']))
 return dict(scope='DECLARED_POLICY_REPLAY_NOT_CONTINUOUS_OPTIMALITY_OR_CARLA',source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(q.read_bytes()).hexdigest(),tasks=len(rows),world_replays=len(checks),checks=checks,physical_authorization=False,training_allowed=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source,a.reference);a.output.write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='checks'})
