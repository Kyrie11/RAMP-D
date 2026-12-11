#!/usr/bin/env python3
"""ROADWork visual mechanism -> explicitly declared closure world, not image calibration.
Reuse the frozen incident clocks, projected rollout and evidence exporter.
"""
import argparse,json,sys,math
from pathlib import Path
from fractions import Fraction as Q
from dataclasses import asdict
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.incident_scenarios import CLOCK_PROFILES
from rampd_core.datasets.incident_response import Closure,paired,audit_pair,reaction_evidence
from rampd_core.datasets.projected_labels import export_pair,sampled_projected_2d


def spec_for(row,profile):
    t=row['template'];src=t['source'];cp=CLOCK_PROFILES[profile]
    # Explicit synthetic metric quantities, independent of any image bbox.
    code=int(canonical_digest(str(src['source_group']))[:8],16) if src['source_group']!='DEMO' else 0
    x=40.+2*(code%4);gap=1.*((code//4)%3);cue_range=(12.,8.,16.)[(code//12)%3]
    c=Closure(x,x+8.,**{k:cp[k] for k in ('generation','issue','publication','planned_on','planned_off','effective_on','effective_off')});c.validate()
    return dict(family_id=str(src['source_group']),split=row['development_split'],source_digest=canonical_digest(row),cutoff='0',scope='ROADWORK_INSPIRED_DECLARED_METRIC_CLOSURE_NOT_IMAGE_MEASUREMENT',ego_id='ego',lane=dict(lane_id='declared_lane',centerline=[[0.,0.],[120.,0.]],centerline_length_m=120.),vehicles=[dict(id='ego',s=x-17.-gap,v=5.,length=4.5),dict(id='lead',s=x-7.,v=4.,length=4.5),dict(id='follow',s=x-28.-gap,v=5.,length=4.5)],excluded_current=[],receipts={'ego':cp['ego_receipt'],'lead':cp['other_receipt'],'follow':None},closure=asdict(c),closure_lane_ids=['declared_lane'],projected_widths={i:1.8 for i in ('ego','lead','follow')},observation_model=dict(physical_on=c.effective_on,physical_off=c.effective_off,range_m=cue_range),reaction_delay_s='1/2',clock_profile=profile,roadwork_template_id=t['template_id'])


def separation(pair):
    """Exact first distinguishing tick in these TWO declared public traces,
    only while the past ego controls agree. Not a global T_sep guarantee."""
    a=pair['runs']['A']['frames'];b=pair['runs']['NO_EVENT']['frames'];eid=pair['spec']['ego_id'];last=None
    for k,(x,y) in enumerate(zip(a,b)):
        if x['t']!=y['t']:raise ValueError('clock')
        if k and x['controls_from_previous'][eid]!=y['controls_from_previous'][eid]:return dict(first_distinguishing_tick_s=None,common_through_s=last,status='UNKNOWN_CONTROL_PREFIX_DIVERGED')
        if x['state'][eid]!=y['state'][eid]:return dict(first_distinguishing_tick_s=None,common_through_s=last,status='UNKNOWN_EGO_STATE_DIVERGED')
        if x['public'][eid]!=y['public'][eid]:return dict(first_distinguishing_tick_s=x['t'],common_through_s=last,status='EXACT_TWO_DECLARED_MESSAGE_LOCAL_TRACES')
        last=x['t']
    return dict(first_distinguishing_tick_s=None,common_through_s=last,status='RIGHT_CENSORED_TWO_DECLARED_TRACES')


def build(row,profile):
    spec=spec_for(row,profile);pair=paired(spec);audit=audit_pair(pair)
    if not audit['ok']:raise ValueError(audit)
    targets=export_pair(pair);geo=sampled_projected_2d(pair,spec['projected_widths']);reaction=reaction_evidence(pair)
    # A semantic cue is a declaration, not an estimate of human awareness.
    c=spec['closure'];on,off=Q(c['effective_on']),Q(c['effective_off'])
    for name,rr in reaction.items():
        for actor,v in rr.items():
            seen=v['first_local_positive_tick'];received=v['message_available_at_tick'];change=v['first_control_difference_vs_no_event_tick'];lag=Q(v['declared_response_delay_s'])
            if seen is not None and not on<=Q(seen)<off:raise ValueError('local observation outside physical activation')
            if received is not None and Q(received)<Q(c['publication']):raise ValueError('early receipt')
            cues=[Q(t) for t in (seen,received) if t is not None]
            # Other vehicles may respond INDIRECTLY to a predecessor before
            # personal notice; this is not evidence of their own awareness.
            v['own_cue_mature_at_first_control_difference']=None if change is None else any(t+lag<=Q(change) for t in cues)
    return dict(source_template=row,profile=profile,pair=pair,clock_observation_targets=targets,geometry=geo,reaction=reaction,separation=separation(pair),formal_sc=False,training_allowed=False,online_allowed=False)


def run(source,out):
    source,out=map(Path,(source,out));p=source/'templates.jsonl';s=json.loads((source/'summary.json').read_text());h=file_sha(p)
    if h!=s['templates_sha256'] or s.get('formal_rule_labels') is not False:raise ValueError('template binding')
    rows=list(map(json.loads,p.open()));
    if len(rows)!=s['rows']:raise ValueError('template count')
    out.mkdir(parents=True,exist_ok=False);counts=Counter();groups={};used=set();dst=out/'rows.jsonl';ledger=out/'admission.jsonl'
    with dst.open('x') as f,ledger.open('x') as g:
        for r in rows:
            t=r['template'];src=t['source'];group=src['source_group'];split=r['development_split'];key=(split,group)
            if split not in ('training','validation') or groups.setdefault(group,split)!=split or r['training_allowed'] is not False or r['formal_rule_labels'] is not False or any(t[k] is not None for k in ('physical_world_positions','resource_geometry','formal_traffic_rule','authority_effectivity','message_issue_receipt','counterfactual_response','teacher_safety_label')):raise ValueError('visual provenance')
            status='UNSUPPORTED_BY_EXISTING_LONGITUDINAL_CLOSURE_MODEL'
            if r['mechanism']=='CLOSURE_OR_ALTERNATIVE':
                status='RELATED_SAME_VIDEO_NOT_INDEPENDENT'
                if key not in used:
                    used.add(key);status='DECLARED_CLOSURE_REPLAY_PASS'
                    for profile in CLOCK_PROFILES:
                        z=build(r,profile);z['digest']=canonical_digest(z);f.write(json.dumps(z,allow_nan=False)+'\n');counts[split+':instances']+=1;counts[split+':separation_known']+=z['separation']['first_distinguishing_tick_s'] is not None;counts[split+':truncated_runs']+=sum(a['stop']!='HORIZON' for a in z['pair']['runs'].values())
            g.write(json.dumps(dict(group=group,split=split,template_id=t['template_id'],mechanism=r['mechanism'],status=status))+'\n');counts[split+':'+status]+=1
    if file_sha(p)!=h:raise ValueError('source changed')
    report=dict(scope='DECLARED_CLOSURE_SCENARIOS_INSPIRED_BY_VISUAL_TEMPLATES_NOT_REAL_LABELS',counts=dict(counts),source_sha256=h,files={x.name:file_sha(x) for x in (dst,ledger)},source_video_groups=len(used),physical_parameterization='DECLARED_GROUP_HASH_NOT_CALIBRATION_OR_PHYSICAL_INDEPENDENCE',training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(report,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.source,a.output),indent=2))
