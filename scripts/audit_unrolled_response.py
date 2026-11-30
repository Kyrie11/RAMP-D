#!/usr/bin/env python3
"""Independent geometric and matched intervention audit of declared response runs."""
import argparse,json,sys
from itertools import combinations
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction as Q
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.joint_response_reference import IDS,supervision
from rampd_core.datasets.shared_resource_scenario import ROSTER,rectangle,RESOURCE
from rampd_core.finite_joint_reference import contact

@lru_cache(maxsize=50000)
def pair(d,s,m,e,t,n):return contact(rectangle(d,Q(s)),rectangle(d,Q(s+m)),rectangle(e,Q(t)),rectangle(e,Q(t+n))) is not None
@lru_cache(maxsize=512)
def res(d,s,m):return contact(rectangle(d,Q(s)),rectangle(d,Q(s+m)),RESOURCE,RESOURCE)

def run(source,out):
    groups=defaultdict(dict);intervals=entries=exits=collisions=conflicts=unpermitted=0;count=0
    for line in source.open():
        r=json.loads(line);list(supervision(r,'training' if r['family']<6 else 'validation'));count+=1;key=(r['family'],r['ack'],r.get('initial_ack',0),tuple(r['release']),tuple(r['reaction']),r['green'],r['steps']);assert r['wait'] not in groups[key];groups[key][r['wait']]=r
        for f in r['frames']:
            intervals+=1;spans={}
            for i in IDS:
                d=ROSTER[i];s=f['state'][i];m=f['actions'][i];span=res(d,s,m);spans[i]=span;current=res(d,s,0) is not None;future=res(d,s+m,0) is not None
                assert f['occupancy'][i]==current and f['next_state'][i]==s+m and f['spans'][i]==(None if span is None else list(map(str,span)))
                if not current and span is not None:entries+=1;unpermitted+=int(f['permit']!=d or f['observed'][i]!=d)
                exits+=int(span is not None and not future)
            for i,j in combinations(IDS,2):
                collisions+=int(pair(ROSTER[i],f['state'][i],f['actions'][i],ROSTER[j],f['state'][j],f['actions'][j]));a,b=spans[i],spans[j];conflicts+=int(ROSTER[i]!=ROSTER[j] and a is not None and b is not None and max(a[0],b[0])<=min(a[1],b[1]))
    pairs=[]
    for key,g in groups.items():
        assert set(g)=={0,8};a,b=g[0],g[8];assert a['frames'][0]['state']==b['frames'][0]['state'];assert all(a['frames'][0]['actions'][i]==b['frames'][0]['actions'][i] for i in IDS[1:]);q=dict(family=key[0],a_digest=a['digest'],b_digest=b['digest'],same_initial=True,same_non_ego_first_action=True,other_state_difference_ticks=sum(any(f['state'][i]!=h['state'][i] for i in IDS[1:]) for f,h in zip(a['frames'],b['frames'])),actuated_command_difference_ticks=sum(f['command']['direction']!=h['command']['direction'] for f,h in zip(a['frames'],b['frames'])),scope='MODEL_CONDITIONAL_PAIR_NOT_REAL_COUNTERFACTUAL',formal_sc=False);pairs.append(q)
    out.mkdir(parents=True,exist_ok=False);(out/'pairs.jsonl').write_text(''.join(json.dumps(q)+'\n' for q in pairs));r=dict(runs=count,intervals=intervals,entries=entries,exits=exits,collisions=collisions,opposing_resource_conflicts=conflicts,unpermitted_entries=unpermitted,pairs=len(pairs),pairs_other_response=sum(q['other_state_difference_ticks']>0 for q in pairs),pairs_actuated_change=sum(q['actuated_command_difference_ticks']>0 for q in pairs),scope='DECLARED_AFFINE_GEOMETRY_NOT_NATIVE',formal_sc=False);(out/'summary.json').write_text(json.dumps(r,indent=2));print(r)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
