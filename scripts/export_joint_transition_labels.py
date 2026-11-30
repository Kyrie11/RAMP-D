#!/usr/bin/env python3
"""Generate independent initial ACK grid with declared-only public prefix labels.
No ground-truth hidden configuration appears in public inputs.
"""
import argparse,json,sys
from pathlib import Path
from itertools import product
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.joint_response_reference import rollout,IDS
from rampd_core.datasets.world_distribution import first_mark
from rampd_core.datasets.split_manifest import canonical_digest
PROFILES=((0,0,1,2),(0,2,0,1),(0,3,2,0))
def run(out,h):
    if not 1<=h<=32:raise ValueError('horizon')
    out.mkdir(parents=True,exist_ok=False);stats=Counter()
    with (out/'source_runs.jsonl').open('w') as raw,(out/'training.jsonl').open('w') as train,(out/'validation.jsonl').open('w') as val:
        for f,w,a,i,l,p in product(range(9),(0,8),(1,3),(0,5),((0,0,0,0),(0,2,0,1)),PROFILES):
            r=rollout(family=f,wait=w,ack=a,initial_ack=i,release=l,reaction=p,green=16 if f<6 else 19,steps=120);raw.write(json.dumps(r,separators=(',',':'))+'\n');split='training' if f<6 else 'validation';stats[split+'_runs']+=1;frames=r['frames']
            for k in range(len(frames)-h):
                public=[dict(tick=g['tick'],progress=[g['state'][a] for a in IDS],ego_signal=g['observed']['e']) for g in frames[max(0,k-7):k+1]]
                target=dict(command_mark=first_mark(frames,k,h,'event'),observation_mark=first_mark(frames,k,h,'observation'),occupancy=[[frames[k+j]['occupancy'][a] for a in IDS] for j in range(1,h+1)],response_causes=frames[k]['cause_flags'])
                row=dict(source_run_digest=r['digest'],family=f,split=split,cutoff_tick=k,horizon=h,actor_ids=list(IDS),inputs=dict(public_history=public,green_ticks=r['green'],candidate_ego_wait=w),targets=target,domain='DECLARED_EXACT_OBSERVATION_COMPLIANT_RESPONSE',model_training_allowed=split=='training',real_world_training_allowed=False,formal_sc=False);row['digest']=canonical_digest(row);(train if split=='training' else val).write(json.dumps(row,separators=(',',':'))+'\n');stats[split+'_rows']+=1;stats[split+'_event_changes']+=target['command_mark']!=0;stats[split+'_observation_changes']+=target['observation_mark']!=0
    (out/'summary.json').write_text(json.dumps(stats,indent=2));print(stats)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--horizon',type=int,default=8);a=p.parse_args();run(a.output,a.horizon)
