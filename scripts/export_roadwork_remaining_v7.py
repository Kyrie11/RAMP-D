#!/usr/bin/env python3
"""Bind remaining visual mechanisms to the EXISTING declared 2D affine corridor.
Not metric reconstruction, not human flagger truth or realistic acceleration.
Each physical family stays in one split; only controller/geometry evidence.
"""
import argparse,json,sys
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.shared_resource_scenario import simulate,audit

SUBTYPES={'NARROW_OR_SHIFT':'DECLARED_SINGLE_LANE_ALTERNATING_NARROWING_NOT_ARBITRARY_SHIFT','DIRECTION_CUE':'DECLARED_DIRECTION_PERMISSION_SIGNAL_NOT_ARROW_RECONSTRUCTION','HUMAN_CONTROL_CUE':'DECLARED_STOP_GO_CONTROLLER_PROXY_NOT_HUMAN_BEHAVIOR'}
# Different initial geometry seeds across splits, shared geometry family within
# split even when the source video or mechanism differs.
SEEDS={'training':(0,1,3,4,6,7),'validation':(2,5,8)}
def build(r,index):
    split=r['development_split'];mech=r['mechanism'];seed=SEEDS[split][index%len(SEEDS[split])];j=index//len(SEEDS[split]);config=dict(seed=seed,ego_wait_ticks=0,ack_delay_ticks=1+j%3,clearance_ticks=2,green_ticks=16+2*(j%3),steps=200,release_delays={'e':j%3,'a':1,'b':2,'c':0})
    trace=simulate(**config);proof=audit(trace)
    if not proof['ok']:raise ValueError('affine replay '+str(proof['errors']))
    return dict(source_template=r,source_digest=canonical_digest(r),split=split,physical_family='affine_corridor_geometry_'+str(seed),declared_subtype=SUBTYPES[mech],config=config,trace=trace,audit=proof,allowed_targets=['DECLARED_CONTROLLER_COMMAND_READBACK_PERMISSION','AFFINE_RESOURCE_CONTACT','DECLARED_LOCAL_SIGNAL_ACCESS'],human_awareness=None,physical_acceleration=None,real_motion_truth=None,formal_rule_from_image=None,training_allowed=False,online_allowed=False,formal_sc=False)

def run(source,out):
    source,out=map(Path,(source,out));p=source/'templates.jsonl';s=json.loads((source/'summary.json').read_text());h=file_sha(p);rows=list(map(json.loads,p.open()))
    if h!=s['templates_sha256'] or len(rows)!=s['rows'] or s['formal_rule_labels'] is not False:raise ValueError('template binding')
    groups={};used=set();counts=Counter();geometry={};instances=[];ledger=[]
    for r in rows:
        t=r['template'];group=t['source']['source_group'];split=r['development_split'];mech=r['mechanism'];key=(group,mech)
        if split not in SEEDS or groups.setdefault(group,split)!=split or r['training_allowed'] is not False or r['formal_rule_labels'] is not False or any(t[k] is not None for k in ('physical_world_positions','resource_geometry','formal_traffic_rule','authority_effectivity','message_issue_receipt','counterfactual_response','teacher_safety_label')):raise ValueError('visual provenance')
        status='EXISTING_V6_CLOSURE' if mech=='CLOSURE_OR_ALTERNATIVE' else 'UNSUPPORTED_MECHANISM'
        if mech in SUBTYPES:
            if key in used:status='RELATED_SAME_VIDEO_MECHANISM'
            else:
                used.add(key);idx=counts[split+':attempted'];counts[split+':attempted']+=1
                try:z=build(r,idx)
                except ValueError as e:status='AFFINE_REPLAY_FAILED';ledger.append(dict(group=group,split=split,mechanism=mech,status=status,reason=str(e)));counts[split+':'+status]+=1;continue
                if geometry.setdefault(z['physical_family'],split)!=split:raise ValueError('physical family leakage')
                z['digest']=canonical_digest(z);instances.append(z);status='DECLARED_AFFINE_CONTROLLER_REPLAY_PASS';counts[split+':'+mech]+=1;counts[split+':completed']+=z['audit']['completed']
        ledger.append(dict(group=group,split=split,mechanism=mech,status=status));counts[split+':'+status]+=1
    if file_sha(p)!=h:raise ValueError('source changed')
    out.mkdir(parents=True,exist_ok=False);a,b=out/'rows.jsonl',out/'admission.jsonl';a.write_text(''.join(json.dumps(z,allow_nan=False)+'\n' for z in instances));b.write_text(''.join(json.dumps(z)+'\n' for z in ledger));report=dict(scope='ROADWORK_INSPIRED_EXISTING_AFFINE_CONTROLLER_SUBTYPES_NOT_REAL_GEOMETRY_OR_KINEMATICS',counts=dict(counts),instances=len(instances),physical_geometry_families={s:sum(v==s for v in geometry.values()) for s in SEEDS},source_sha256=h,files={x.name:file_sha(x) for x in (a,b)},training_allowed=False,online_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.source,a.output),indent=2))
