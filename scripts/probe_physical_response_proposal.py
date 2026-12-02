#!/usr/bin/env python3
"""Actual V3 checkpoint on declared synthetic kinematic proposals, not WOMD rollout accuracy."""
import argparse,json,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.response_world_proposal import Actor,Action,V3Checkpoint,rollout
from rampd_core.datasets.response_evidence import projected_gap
from rampd_core.datasets.factual_dataset import file_sha
from shapely.geometry import box
import torch


def inputs_for(initial,i,leaders):
    def hist(s):return dict(speed_mps=s.v,stationary_age_lower_s=3. if s.v<.3 else 0.,age_left_censored=s.v<.3,accel_proxy_mps2=0.,history_motion_m=.5*s.v)
    return dict(history=hist(initial[i]),lane_hypotheses=['declared_lane'],lane_candidates_truncated=False,leader_candidates_truncated=False,
                leader_candidates=[dict(actor_id=q,history=hist(initial[q]),shared_lane_hypotheses=['declared_lane'],relative_speed_mps=initial[q].v-initial[i].v,projected_gap_m=projected_gap(initial[i].proxy(),initial[q].proxy())) for q in leaders])


def run(weights,out,beam=12,particles=None):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False)
    initial={'ego':Actor(-6,-5,0.,.6),'A':Actor(0,0,0.,0.),'B':Actor(-6,0,0.,0.),'C':Actor(-12,0,0.,0.),'cross':Actor(2,-6,math.pi/2,2.)}
    inputs={i:inputs_for(initial,i,leaders) for i,leaders in [('B',['A']),('C',['B','A'])]}
    # A and crossing participant use declared trajectories, never hidden
    # parameters as learned-model inputs. One action for A per tick not exposed
    # to B/C until it affects generated current state. Delay intervention via
    # separate per-tick scenario (rollout supports scheduled action dictionaries).
    base={i:(Action(0.,weight=2),Action(2.),Action(-2.)) for i in ('B','C')}
    results=[]
    for seed in (7,17,27):
        path=weights/f'reversible_oracle_{seed}.pt';m=V3Checkpoint(path)
        for delay in (0,4):
            actions={**base,'A':tuple((Action(0.),) if t<delay else (Action(2. if t<delay+12 else -2. if t<delay+24 else 0.,.04),) for t in range(30)), 'cross':tuple((Action(0.,-.05),) for t in range(30))}
            r=rollout(initial,inputs,actions,[Action(0.)]*30,m,resource=box(-1,-2,3,2),external_tick=2,receipt_delay=3,beam=beam,particles=particles,sample_seed=seed)
            lo={i:math.fsum(w['weight'] for w in r['paths'] if w['first'][i] is not None) for i in ('B','C')}
            results.append(dict(seed=seed,lead_delay_ticks=delay,checkpoint_sha256=file_sha(path),source_sha256=m.source,unknown_mass=r['unknown_mass'],end=r['steps'][-1],represented_first_hit_mass=lo,first_hit_envelope={i:[p,min(1.,p+r['unknown_mass'])] for i,p in lo.items()},mass_scope=r['mass_scope'],first_step=r['steps'][0],represented_paths=len(r['paths'])))
            if particles is not None:r['paths']=r['paths'][:3] # preserve examples only; report all sampled weights in summary
            (out/f'proposal_{seed}_{delay}.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    result=dict(scope='ACTUAL_V3_WEIGHTS_DECLARED_KINEMATIC_PROPOSAL_NOT_REAL_DRIVER_OR_SC',results=results,formal_sc=False,online_allowed=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--beam',type=int,default=12);p.add_argument('--particles',type=int);a=p.parse_args();print(run(a.weights_dir,a.output,a.beam,a.particles))
