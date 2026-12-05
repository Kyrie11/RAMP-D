#!/usr/bin/env python3
"""Bind general polygon resource outer projection to replayed Native tubes."""
import argparse,json,sys,hashlib
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import verify_candidate,geometry_for
from rampd_core.curved_branch_reference import box
from rampd_core.footprint import SweptFootprint
from rampd_core.continuous_resource_contract import resource_specs
from rampd_core.continuous_resource_evidence import capacity_slabs

def run(source):
 s=json.loads((source/'summary.json').read_text())
 for name,h in s['hashes'].items():
    if hashlib.sha256((source/name).read_bytes()).hexdigest()!=h:raise ValueError('source hash')
 t=json.loads((source/'task.json').read_text());task=t['task'];p=json.loads((source/'root.json').read_text())['full']['policy'];rows=[];counts=dict(paths=0,slabs=0,resource_cells=0,new_clear=0,old_clear=0)
 for w,z in p.items():
    if task['worlds'][w]['obstacles']:raise ValueError('this receipt only supports an empty declared other roster')
    r=verify_candidate(task,t['initial'],z['path'],z['certificates'],w)
    if r['status']!='PASS':raise ValueError('policy replay')
    poly={i:[(x,y) for x,y in ((a[0],b[0]),(a[1],b[0]),(a[1],b[1]),(a[0],b[1]))] for i,(a,b),_,_ in resource_specs(task['worlds'][w],task['road'])};tubes=[]
    for k,c in enumerate(z['certificates']):
        for seg in c['segments']:
            a,b=(Q(k)+Q(*map(int,seg[x])) for x in ('start_time_exact','end_time_exact'));tubes.append(SweptFootprint(box(seg['tube']),geometry_for(task),a,b,'ego'))
    out=capacity_slabs({'ego':tubes},poly,{'all_resources':list(poly)},['ego'],0,task['horizon'],roster_complete=True)
    if len(out)!=len(r['rows']):raise ValueError('slab count')
    for a,b in zip(out,r['rows']):
        if Q(a['start'])!=Q(b['start']) or Q(a['end'])!=Q(b['end']):raise ValueError('clock alignment')
        for cell in b['resources']:
            clear=not cell['possible_occupied'];new=a['clear'][cell['id']]
            if clear and not new:raise ValueError('old clear lost')
            counts['resource_cells']+=1;counts['old_clear']+=clear;counts['new_clear']+=new
    counts['paths']+=1;counts['slabs']+=len(out);rows.append(dict(world=w,rows=out))
 return dict(scope='DECLARED_NATIVE_TUBES_POLYGON_RESOURCE_OUTER_ONLY',counts=counts,worlds=rows,physical_authorization=False,formal_sc=False,training_allowed=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source);a.output.write_text(json.dumps(r,indent=2));print(r['counts'])
