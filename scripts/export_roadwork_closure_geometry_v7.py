#!/usr/bin/env python3
"""Bounded deterministic geometry diversity using V6 closure simulator/clocks.
Optional small supplement, not random relabeling of WOMD or actual construction.
One geometry per source group; no new ego intervention contract.
"""
import argparse,json,random,sys,math
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.incident_response import paired,audit_pair,reaction_evidence,Closure
from rampd_core.datasets.projected_labels import export_pair,sampled_projected_2d
from export_roadwork_physical_v6 import spec_for,separation,CLOCK_PROFILES

def build(row,profile,seed):
    r=random.Random(seed);spec=spec_for(row,profile);L=r.choice((100.,120.,140.));size=r.choice((8.,12.,20.));x=r.uniform(43.,min(60.,L-size-20.));lead_v=r.choice((4.,5.,6.));ego_v=r.choice((4.,5.,6.));follower_v=r.choice((4.,5.,6.));d=r.choice((4.,8.,12.));gap1=r.choice((6.,8.,10.));gap2=r.choice((6.,8.,10.));length=4.5;lead=x-d-length/2;ego=lead-length-gap1;follow=ego-length-gap2
    spec['lane'].update(centerline=[[0.,0.],[L,0.]],centerline_length_m=L);spec['closure'].update(start=x,end=x+size);Closure(**spec['closure']).validate();spec['vehicles']=[dict(id=i,s=s,v=v,length=length) for i,s,v in [('lead',lead,lead_v),('ego',ego,ego_v),('follow',follow,follower_v)]];spec['observation_model']['range_m']=r.choice((8.,12.,16.));spec['scope']='ROADWORK_DECLARED_GEOMETRY_VARIANT_EXISTING_CLOCK_AND_RESPONSE';
    # Keep frozen clock fields exactly as in original spec.
    old=spec_for(row,profile)['closure'];assert all(spec['closure'][k]==old[k] for k in old if k not in ('start','end'))
    if follow-length/2<0 or x+size>L-20 or min(gap1,gap2)<=0:raise ValueError('physical initialization')
    pair=paired(spec);audit=audit_pair(pair)
    if not audit['ok']:raise ValueError('source physics replay '+str(audit))
    geom=sampled_projected_2d(pair,spec['projected_widths']);targets=export_pair(pair)
    return dict(seed=seed,profile=profile,source_template=row,source_digest=canonical_digest(row),split=row['development_split'],family=str(row['template']['source']['source_group']),pair=pair,clock_observation_targets=targets,geometry=geom,reaction=reaction_evidence(pair),separation=separation(pair),initial_stop_screen=dict(lead_front_distance_m=d,lead_constant_speed_reaction_then_4mps2_stop_distance_m=lead_v*.5+lead_v**2/8,scope='KINEMATIC_SCREEN_NOT_CERTIFICATE'),declared_work_length_m=size,rule_window_duration_s=str(Q(spec['closure']['effective_off'])-Q(spec['closure']['effective_on'])),actual_construction_duration_s=None,training_allowed=False,online_allowed=False,formal_sc=False)

def run(source,out):
    source,out=map(Path,(source,out));p=source/'templates.jsonl';s=json.loads((source/'summary.json').read_text());h=file_sha(p);rr=list(map(json.loads,p.open()))
    if h!=s['templates_sha256'] or len(rr)!=s['rows'] or s['formal_rule_labels'] is not False:raise ValueError('template binding')
    groups={};used=set();rows=[];ledger=[];counts=Counter();profiles=list(CLOCK_PROFILES)
    for r in rr:
        t=r['template'];g=t['source']['source_group'];split=r['development_split'];mech=r['mechanism']
        if split not in ('training','validation') or groups.setdefault(g,split)!=split or r['training_allowed'] is not False or r['formal_rule_labels'] is not False or any(t[k] is not None for k in ('physical_world_positions','resource_geometry','formal_traffic_rule','authority_effectivity','message_issue_receipt','counterfactual_response','teacher_safety_label')):raise ValueError('visual provenance')
        if mech!='CLOSURE_OR_ALTERNATIVE' or g in used:continue
        used.add(g);seed=int(canonical_digest({'source_group':g,'version':'v7_geometry'})[:16],16);profile=profiles[counts[split+':attempted']%len(profiles)];counts[split+':attempted']+=1
        try:z=build(r,profile,seed)
        except ValueError as e:ledger.append(dict(group=g,split=split,seed=seed,profile=profile,status='REPLAY_OR_GEOMETRY_FAILED',reason=str(e)));counts[split+':failed']+=1;continue
        z['digest']=canonical_digest(z);rows.append(z);counts[split+':admitted']+=1;counts[split+':truncated_arms']+=sum(v['stop']!='HORIZON' for v in z['pair']['runs'].values());ledger.append(dict(group=g,split=split,seed=seed,profile=profile,status='REPLAY_PASS'))
    if file_sha(p)!=h:raise ValueError('source changed')
    out.mkdir(parents=True,exist_ok=False);a,b=out/'rows.jsonl',out/'admission.jsonl';a.write_text(''.join(json.dumps(z,allow_nan=False)+'\n' for z in rows));b.write_text(''.join(json.dumps(z)+'\n' for z in ledger));res=dict(scope='BOUNDED_DECLARED_CLOSURE_GEOMETRY_VARIATION_EXISTING_CLOCKS',rows=len(rows),counts=dict(counts),source_sha256=h,files={x.name:file_sha(x) for x in (a,b)},training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(res,indent=2));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.source,a.output),indent=2))
