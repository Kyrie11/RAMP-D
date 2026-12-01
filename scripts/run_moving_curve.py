#!/usr/bin/env python3
"""Bounded translating obstacle SC example, not full road traffic support."""
import argparse,json,sys
from pathlib import Path
from copy import deepcopy
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import solve,WORLDS
from rampd_core.datasets.factual_dataset import file_sha
from replay_curved_execution import run as execute
import math

def run(certpath,out):
    out.mkdir(parents=True,exist_ok=False);certs=json.loads(certpath.read_text());worlds=deepcopy(WORLDS);worlds['upper']['obstacle_velocity']=[[.02,.05],[-.02,-.01]];worlds['lower']['obstacle_velocity']=[[-.05,-.02],[.01,.02]]
    early=solve(certs,Q(1),worlds_override=worlds);late=solve(certs,Q(2),worlds_override=worlds)
    if early['status']!='VERIFIED_RESTRICTED_CURVED_CONDITIONAL_POLICY' or late['status']!='NO_COMMON_TAIL_AT_FIXED_PREFIX':raise ValueError('moving obstacle verification did not pass scoped case')
    execution=execute(certs,out/'execution',worlds_override=worlds)
    # Independent sampled polygon check of representative moving obstacle
    # realizations. Native continuous separation is still the certificate.
    from shapely.geometry import Polygon,box as rect
    samples=0
    for e in execution['episodes']:
        cfg=worlds[e['world']];vel=[(v[0]+v[1])/2 for v in cfg['obstacle_velocity']]
        for j,seg in enumerate(e['trace']):
            for k,x in enumerate(seg['samples'],1):
                t=j+k/32;px,py,psi=x[:3];c,si=math.cos(psi),math.sin(psi);foot=Polygon([(px+c*a-si*b,py+si*a+c*b) for a,b in ((-1,-1),(3,-1),(3,1),(-1,1))]);r=cfg['obstacle'];obs=rect(r[0][0]+vel[0]*t,r[1][0]+vel[1]*t,r[0][1]+vel[0]*t,r[1][1]+vel[1]*t)
                if foot.intersects(obs):raise ValueError('sampled moving obstacle collision')
                samples+=1
    slabs=[z for w in WORLDS for z in early['prefix'][w]['rows']+early['checks'][w][w]['rows']];r=dict(scope='DECLARED_CURVED_BOUNDED_AXIS_ALIGNED_TRANSLATING_OBSTACLES_POSITION_DISTURBANCE',worlds=worlds,early=early,late=late,road_lower=min(z['road_lower'] for z in slabs),collision_lower=min(z['collision_lower'] for z in slabs),world_slabs=len(slabs),executed_episodes=len(execution['episodes']),sampled_moving_obstacle_checks=samples,certificate_sha256=file_sha(certpath),formal_sc=False,full_joint_training_allowed=False,real_simulator=False);(out/'summary.json').write_text(json.dumps(r,indent=2));print({k:r[k] for k in ('road_lower','collision_lower','world_slabs')});return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--certificates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.certificates,a.output)
