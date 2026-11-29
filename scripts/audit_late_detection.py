#!/usr/bin/env python3
"""Stopping-distance diagnostic for previously delivered projected pairs.
No collision certification; compares only an ideal constant brake bound.
"""
import argparse,json,zipfile,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from fractions import Fraction as Q
from rampd_core.datasets.incident_response import audit_pair

def main():
 p=argparse.ArgumentParser();p.add_argument('--pairs',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 if a.pairs.suffix=='.zip':
  with zipfile.ZipFile(a.pairs) as z:lines=z.read(next(n for n in z.namelist() if n.endswith('/pairs.jsonl'))).splitlines()
 else:lines=a.pairs.read_bytes().splitlines()
 rows=[]
 for line in lines:
  pair=json.loads(line);spec=pair['spec'];assert audit_pair(pair)['ok'];lag=float(Q(spec.get('reaction_delay_s','0')));start=spec['closure']['start'];frames=pair['runs']['A']['frames']
  for i,rec in spec['receipts'].items():
   if rec is not None:continue
   f=next((f for f in frames if f['public'][i].get('local_blocked') is True),None)
   if f is None:continue
   s,v,l=f['state'][i];gap=start-s-l/2
   # Optimistic stopping bound at observed state with coast during delay;
   # actual driver may already be braking or accelerate, so not proof.
   need=v*lag+v*v/8.;rows.append(dict(family=spec['family_id'],actor=i,ego=i==spec['ego_id'],detected=f['t'],gap_m=gap,coast_then_brake_m=need,short_of_diagnostic_distance=gap>=0 and gap<need,already_at_or_inside=gap<0,closed_entry=any(v['kind']=='CLOSED_ENTRY' and v.get('actor')==i for v in pair['runs']['A']['violations'])))
 out=dict(scope='IDEALIZED_COAST_THEN_BRAKE_DIAGNOSTIC_NOT_SAFE_STOP_CERTIFICATE',rows=len(rows),short_of_distance=sum(r['short_of_diagnostic_distance'] for r in rows),already_at_or_inside=sum(r['already_at_or_inside'] for r in rows),closed_entries=sum(r['closed_entry'] for r in rows));(a.output/'summary.json').write_text(json.dumps(out,indent=2));(a.output/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));print(out)
if __name__=='__main__':main()
