#!/usr/bin/env python3
"""Declared actuated resource smoke using existing controller in joint rollout."""
import argparse,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.collate import collate
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.joint_response_rollout import JointResponseRollout
from rampd_core.learning.persistent_actor_modes import PersistentActorModes,materialize_top_worlds
from rampd_core.learning.actuated_world_context import ActuatedRegionContext
from probe_joint_response_rollout import fixtures

def run(a):
    torch.manual_seed(7);torch.set_num_threads(1);row=fixtures()['validation'][0];b=collate([row]);x=b['inputs'];c=b['candidate'];base=FactualJointModel(16,3,4);m=PersistentActorModes(base,local_modes=5).eval();adapter=JointResponseRollout(base).eval();ids=tuple(row['actor_ids']);cur=x['history'][:,:,-1];out=[]
    # This is a known synthetic polygon and declared ACK/delivery process.
    # No swept evidence case must not grant green even when sampled empty.
    for use_proxy in (False,True):
        for label in ('base','changed_suffix'):
            cand=c.clone()
            if label!='base':cand[:,10:,0]+=(cand[:,10:,2]-1)*.5
            with torch.no_grad():
                p=materialize_top_worlds(m(x,cand),budget=4);wids=tuple(str((r['scene_mode'],r['local_modes'])) for r in p['worlds']);ctx=ActuatedRegionContext(scene_id=row['scenario_id'],actor_ids=ids,world_ids=wids,cutoff=0.,polygon=[(20,-2),(25,-2),(25,2),(20,2)],heading=cur[:,:,[3,2]],dimensions=cur[...,6:8],directions={i:'A' if j%2==0 else 'B' for j,i in enumerate(ids)},delivery_ticks={i:1+j%2 for j,i in enumerate(ids)},linear_translation_proxy=use_proxy);rr=adapter.refine_worlds(x,cand,p,context_step=ctx,context_identity=dict(scene_id=row['scenario_id'],actor_ids=ids,world_ids=wids,cutoff=0.))
            if not use_proxy:assert all(w['controller']['permit'] is None for r in ctx.audit for w in r['worlds'])
            out.append(dict(case=label,linear_translation_proxy=use_proxy,represented_mass=p['represented_mass'],rows=ctx.audit,world_ids=wids))
        assert out[-1]['rows'][:11]==out[-2]['rows'][:11] # current states through unchanged prefix
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(dict(scope='DECLARED_ACTUATED_CONTROLLER_COMMON_PATH_NOT_CALIBRATED_REA',cases=out,formal_sc=False,training_allowed=False,online_allowed=False),f,indent=2,allow_nan=False)
    print('cases',len(out),'world-ticks',sum(sum(len(r['worlds']) for r in t['rows']) for t in out),'permits',[sum(w['controller']['permit'] is not None for r in t['rows'] for w in r['worlds']) for t in out])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args())
