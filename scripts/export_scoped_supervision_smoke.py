#!/usr/bin/env python3
"""Export heterogeneous REVIEW evidence with typed targets, never a trainable
unified tensor dataset. Do not promote a simulator/declared source to real labels.
"""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import canonical_digest
from build_supervision_catalog import register_native

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def bound_rows(p,digest):
    if sha(p)!=digest:raise ValueError('source hash mismatch')
    return lines(p)
def run(a):
    rows=[];sources={};counts=Counter();objective=Counter()
    def add(path,idx,scope,family,source,targets):
        h=sha(path) if path not in sources else sources[path];sources[path]=h
        d=dict(schema='rampd.scoped_smoke.v1',scope=scope,family=family,source_sha256=h,source_row=idx,source=source,targets=targets,formal_sc=False,training_allowed=False,online_allowed=False)
        d['digest']=canonical_digest(d);rows.append(d)
        for k,t in targets.items():counts[k]+=1;objective[t['objective']]+=1
    def t(objective,value):return dict(objective=objective,value=value)
    p=a.rolling/'cell_evidence.jsonl';s=json.loads((a.rolling/'summary.json').read_text());
    for i,x in enumerate(bound_rows(p,s['hashes'][p.name])):
        copy=dict(x);digest=copy.pop('digest');assert canonical_digest(copy)==digest and x['formal_sc'] is False and x['training_allowed'] is False;z=x['targets'];targets={'finite_task_viability':t('viability',z['task_viability']),'finite_critical_roles':t('sc_critical',z['critical_roles'])}
        if z['latest_forced_wait_grid_point'] is not None:targets['finite_forced_wait_grid_point']=t('deadline',z['latest_forced_wait_grid_point'])
        add(p,i,'DECLARED_ROLLING_SAFE_WAIT_CELL',f"finite:{x['family']}",x,targets)
    p=a.actuated;d=json.loads(p.read_text());assert d['scope']=='DECLARED_ACTUATED_CONTROLLER_COMMON_PATH_NOT_CALIBRATED_REA' and not d['training_allowed'];idx=0
    for case in d['cases']:
        prev={}
        for r in case['rows']:
            for w in r['worlds']:
                wid=w['world_id'];command=w['controller']['command'];event=dict(command=command,changed=prev.get(wid)!=command if wid in prev else None,permit=w['controller']['permit']);prev[wid]=command
                add(p,idx,'DECLARED_CONTROLLER_PROXY_NOT_SENSOR_OR_NATIVE',f"actuated:shared_fixture",dict(case=case['case'],proxy=case['linear_translation_proxy'],step=r['step'],**w),{'declared_event':t('event',event),'sampled_occupancy_proxy':t('occupancy',w['occupancy']),'declared_message':t('observation',w['public_messages'])});idx+=1
    native=register_native(a.native,a.native_audit);p=a.native/'policy_evidence.jsonl'
    for i,x in enumerate(bound_rows(p,native['rows_sha256'])):
        targets={'known_observation_clock':t('observation_clock',x['observation_clock'])}
        if x['candidate_viability'] is not None:targets['fixed_candidate_verdict']=t('viability',x['candidate_viability'])
        if x['margin_component_lower'] is not None:targets['certified_component_lower']=t('margin',x['margin_component_lower'])
        if x['blocking_worlds']:targets['verified_blocking_worlds']=t('sc_critical',x['blocking_worlds'])
        add(p,i,'REPLAYED_FIXED_CLASS_NATIVE',f"native:{x['family']}",x,targets)
    p=a.sumo_rows;s=json.loads(a.sumo_summary.read_text())
    for i,x in enumerate(bound_rows(p,s['labels_sha256'])):
        copy=dict(x);digest=copy.pop('digest');assert canonical_digest(copy)==digest and x['training_allowed'] is False and x['formal_sc'] is False
        targets={'simulator_paired_trajectory':t('joint',{k:x['arms'][k]['trajectory'] for k in ('A','B')}),'simulator_sampled_occupancy':t('occupancy',{k:x['arms'][k]['sampled_occupancy'] for k in ('A','B')}),'simulator_paired_intervention':t('causal',x['intervention'])};add(p,i,'HISTORICAL_SUMO_PAIR_REVIEW',f"sumo:{x['seed']}",x,targets)
    a.output.mkdir(parents=True,exist_ok=False);p=a.output/'evidence.jsonl';p.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in rows));summary=dict(scope='HETEROGENEOUS_SMOKE_REVIEW_NOT_PRODUCTION_OR_TRAINING',rows=len(rows),target_counts=dict(counts),objective_record_counts=dict(objective),source_hashes={str(k.name)+'@'+v[:12]:v for k,v in sources.items()},output_sha256=sha(p),general_deferral_labels=0,real_sensor_observation_labels=0,full_sc_task_labels=0,formal_sc=False,training_allowed=False,online_allowed=False);(a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary);return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for x in ('rolling','actuated','native','native-audit','sumo-rows','sumo-summary','output'):p.add_argument('--'+x,type=Path,required=True)
    run(p.parse_args())
