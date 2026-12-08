#!/usr/bin/env python3
"""Reuse source runs: paired response and controller changes on several horizons.
No new simulator calls. Actuated command differences are not external events.
"""
import argparse,collections,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.joint_response_reference import IDS
from rampd_core.datasets.world_distribution import first_mark
from rampd_core.datasets.split_manifest import canonical_digest

def run(source,receipt,out,horizons=(8,30,60,119)):
    g=json.loads(receipt.read_text());p=source/'source_runs.jsonl'
    if g.get('status')!='DECLARED_LABEL_REPLAY_PASS' or g.get('domain')!='DECLARED_EXACT_OBSERVATION_COMPLIANT_RESPONSE' or g.get('formal_sc') is not False or g.get('files',{}).get(p.name)!=file_sha(p):raise ValueError('source audit binding')
    groups=collections.defaultdict(dict);seen=set()
    for r in map(json.loads,p.open()):
        key=(r['family'],r['ack'],r.get('initial_ack',0),tuple(r['release']),tuple(r['reaction']),r['green'],r['steps'])
        if r['digest'] in seen or r['wait'] in groups[key] or canonical_digest({k:v for k,v in r.items() if k!='digest'})!=r['digest']:raise ValueError('pair identity')
        seen.add(r['digest']);groups[key][r['wait']]=r
    out.mkdir(parents=True,exist_ok=False);counts=collections.defaultdict(lambda:collections.Counter());n=0
    with (out/'pairs.jsonl').open('w') as f:
        for key,pair in groups.items():
            if set(pair)!={0,8}:raise ValueError('missing pair')
            a,b=pair[0],pair[8];x,y=a['frames'],b['frames'];family=key[0];split='training' if family<6 else 'validation'
            if x[0]['state']!=y[0]['state']:raise ValueError('initial state mismatch')
            for h in horizons:
                if not 0<h<min(len(x),len(y)):raise ValueError('horizon')
                delta=[[y[k]['state'][i]-x[k]['state'][i] for i in IDS[1:]] for k in range(1,h+1)];cmd=[x[k]['command']!=y[k]['command'] for k in range(1,h+1)];obs=[x[k]['observed']['e']!=y[k]['observed']['e'] for k in range(1,h+1)]
                row=dict(family=family,split=split,pair_id=canonical_digest(key),source_run_digests=[a['digest'],b['digest']],cutoff=0,horizon=h,intervention_wait=[0,8],actor_ids=list(IDS[1:]),motion_delta=delta,actuated_command_diff=cmd,ego_observation_diff=obs,command_marks=[first_mark(x,0,h,'event'),first_mark(y,0,h,'event')],observation_marks=[first_mark(x,0,h,'observation'),first_mark(y,0,h,'observation')],external_event_invariance_target=None,scope='DECLARED_PAIRED_CONTROLLER_RESPONSE_NOT_EXTERNAL_EVENT_OR_REAL_CAUSAL',training_allowed=False,online_allowed=False,formal_sc=False)
                row['digest']=canonical_digest(row);f.write(json.dumps(row,separators=(',',':'))+'\n');n+=1;c=counts[f'{split}:{h}'];c['pairs']+=1;c['motion_changed']+=int(any(v for q in delta for v in q));c['command_changed']+=int(any(cmd));c['observation_changed']+=int(any(obs));c['sum_abs_mean_motion_delta']+=sum(abs(v) for q in delta for v in q)/(h*len(IDS[1:]))
    result=dict(scope='MULTIHORIZON_SOURCE_REUSE_NOT_NEW_RUNS',rows=n,unique_pairs=len(groups),source_sha256=file_sha(p),audit_sha256=file_sha(receipt),pairs_sha256=file_sha(out/'pairs.jsonl'),counts={k:dict(v,mean_abs_motion_delta=v['sum_abs_mean_motion_delta']/v['pairs']) for k,v in counts.items()},training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--audit-receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.audit_receipt,a.output))
