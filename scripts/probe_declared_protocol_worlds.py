#!/usr/bin/env python3
"""Smoke common motion/protocol/receipt/occupancy paths under paired ego prefix.
No real sensor observation or actuated event model. No trained protocol residual.
"""
import argparse,json,sys,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.collate import collate
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.joint_response_rollout import JointResponseRollout
from rampd_core.learning.persistent_actor_modes import PersistentActorModes,materialize_top_worlds
from rampd_core.learning.protocol_world_rollout import rollout_declared_closure
from rampd_core.learning.world_context import ClosureHypothesis
from probe_joint_response_rollout import fixtures

def run(a):
    torch.manual_seed(7);torch.set_num_threads(1);row=fixtures()['validation'][0];b=collate([row]);x=b['inputs'];base=FactualJointModel(16,3,4);m=PersistentActorModes(base,local_modes=5);adapter=JointResponseRollout(base).eval();m.eval()
    h=[ClosureHypothesis('early',.3,2.,0.,receipt_at=.4,actor_receipts=(('ego',.4),('B',.5))),ClosureHypothesis('late',.3,2.,0.,receipt_at=1.2,actor_receipts=(('ego',1.2),('B',None))),ClosureHypothesis('unresolved',.8,2.5,0.,actor_receipts=(('B',.9),))]
    q=[[.5,.3,.2]]*3;poly=[(-2,-2),(2,-2),(2,2),(-2,2)];results=[];raw=[]
    for kind in ('original','changed_after_1s'):
        c=b['candidate'].clone()
        if kind!='original':c[:,10:,0]+=(c[:,10:,2]-1)*.5
        with torch.no_grad():p=m(x,c);prop=materialize_top_worlds(p,budget=8);r=rollout_declared_closure(adapter,x,c,prop,scene_id=row['scenario_id'],actor_ids=row['actor_ids'],cutoff=0.,polygon=poly,hypotheses=h,conditional_probabilities=q)
        raw.append(r);results.append(dict(kind=kind,worlds=len(r['rows']),represented_mass=r['represented_mass'],residual=r['residual'],marks=r['marks'],rows=r['rows'],context_audit=r['context_audit']))
    # External clocks and assigned receipt paths do not change with candidate.
    r,s=raw
    assert [(z['world_id'],z['event'],z['ego_message_received']) for z in r['rows']]==[(z['world_id'],z['event'],z['ego_message_received']) for z in s['rows']]
    assert torch.equal(r['xy'][...,:10,:],s['xy'][...,:10,:]);assert r['marks']==s['marks']
    # At closure t=.3 early and late have not yet received it. At .4 early has.
    assert r['marks'][3]['event_closed_mass']>0 and all(z['observation']==0 for z in r['marks'][3]['joint'])
    assert r['marks'][4]['unknown_observation_mass']>0 and any(z['observation']==1 for z in r['marks'][4]['joint'])
    # Each path must carry one clock and one set of derived events, no double factor.
    out=dict(scope='DECLARED_EXTERNAL_CLOCK_COMMON_WORLD_SMOKE_NOT_REAL_REA',cases=results,external_clock_invariant=True,shared_prefix_equal=True,protocol_weights_learned=False,protocol_projection_nonzero=bool(adapter.protocol.weight.abs().sum()),actuated_events_connected=False,formal_sc=False,training_allowed=False,online_allowed=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print({k:v for k,v in out.items() if k!='cases'},'worlds',len(r['rows']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args())
