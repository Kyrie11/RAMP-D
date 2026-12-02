#!/usr/bin/env python3
"""Generate a coherent, finite set of declared persistent motion paths, score
with actual review V3 GRU. No normalized probability, real traffic or SC claim.
"""
import argparse,json,sys,math,itertools
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
from probe_physical_response_proposal import inputs_for
from rampd_core.learning.response_world_proposal import Actor,Action,V3Checkpoint,rollout
from rampd_core.datasets.response_evidence import projected_gap
from rampd_core.datasets.factual_dataset import file_sha
from shapely.geometry import box
import torch


def follower(i,lead,gap_target,v_target,*,delay):
    # Simple DECLARED feedback, not an estimate of real driver's law. Delay
    # parameter defines an initial motion mode; never passed to the network.
    def policy(t,states):
        s=states[i];p=states[lead];gap=projected_gap(s.proxy(),p.proxy())
        # Gap response can brake or restart. Lead turn alters projected gap.
        desired=min(v_target,max(0.,p.v+.8*(gap-gap_target))) if t>=delay else 0.
        a=max(-3.,min(2.,(desired-s.v)/.5))
        return (Action(a),)
    return policy


def run(weights,out):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False)
    initial={'ego':Actor(-6,-5,0.,.6),'A':Actor(0,0,0.,0.),'B':Actor(-6,0,0.,0.),'C':Actor(-12,0,0.,0.),'cross':Actor(2,-6,math.pi/2,2.)}
    inputs={i:inputs_for(initial,i,leaders) for i,leaders in [('B',['A']),('C',['B','A'])]};res=[]
    for seed in (7,17,27):
        path=weights/f'reversible_oracle_{seed}.pt';m=V3Checkpoint(path)
        for mode,delay in itertools.product((0,1,2),(0,4)):
            actions={'A':tuple((Action(0.),) if t<delay else (Action(2. if t<delay+12 else -2. if t<delay+24 else 0.,.04),) for t in range(30)),
                     'cross':tuple((Action(0.,-.05),) for t in range(30)),
                     'B':follower('B','A',1.5+mode*.3,2.5,delay=mode*2),
                     'C':follower('C','B',1.5+mode*.3,2.5,delay=mode*2)}
            r=rollout(initial,inputs,actions,[Action(0.)]*30,m,resource=box(-1,-2,3,2),external_tick=2,receipt_delay=3,score_only=True)
            r['mode']=mode;r['lead_delay_ticks']=delay;r['seed']=seed
            res.append(dict(mode=mode,seed=seed,lead_delay_ticks=delay,first_sampled_hit=r['first'],response_nll=r['response_nll'],sampled_collision_frames=sum(bool(t['sampled_contacts']) for t in r['trace']),checkpoint_sha256=file_sha(path)))
            (out/f'path_{seed}_{mode}_{delay}.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    result=dict(scope='DECLARED_PERSISTENT_PATH_COMPATIBILITY_NOT_JOINT_PROBABILITY',results=res,formal_sc=False,online_allowed=False,unknown_mass=None);(out/'summary.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.weights_dir,a.output))
