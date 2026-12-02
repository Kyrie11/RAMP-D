#!/usr/bin/env python3
"""Independent exported-evidence consistency review, not raw truth/SC certification.
Hash binding, original sampled times, target support and sampled occupancy are
checked without training. A visual/raw-source audit remains necessary.
"""
import argparse,json,sys,math
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.response_clock import POLICY,window_clock
from rampd_core.datasets.sampled_label_contract import first_sample_support,enrich_geometry
from rampd_core.datasets.occupancy_review import sampled_count_bounds
from rampd_core.datasets.response_evidence import support_outcome
from rampd_core.datasets.response_path import SCHEMA

def checked_digest(r):
    if r.get('digest')!=canonical_digest({k:v for k,v in r.items() if k!='digest'}):raise ValueError('label digest mismatch')

def run(root):
    s=json.loads((root/'summary.json').read_text());counts=Counter();sources={};anchors={};digests=set();rosters=set();rows_per_scene=Counter()
    if s.get('clock_policy')!=POLICY or s.get('training_allowed') is not False or s.get('formal_sc') is not False:raise ValueError('scope/clock policy')
    for name,key in [('response_v3.jsonl','output_sha256'),('geometry_review.jsonl','geometry_sha256'),('clock_review.jsonl','clock_sha256')]:
        if file_sha(root/name)!=s[key]:raise ValueError('output hash mismatch: '+name)
    for line in (root/'clock_review.jsonl').open():
        r=json.loads(line);sid=r['scenario_id'];sp=r['split'];sd=r['source_digest'];t=r['sample_times'];key=(sid,t[0]);q=window_clock(t,0)
        if sp not in ('training','validation') or sources.get(sid,(sp,sd))!=(sp,sd) or key in anchors:raise ValueError('clock identity')
        if any(q[k]!=r[k] for k in ('policy','accepted','reason','min_dt_s','max_dt_s','actual_horizon_s','max_phase_error_s')):raise ValueError('clock replay mismatch')
        sources[sid]=(sp,sd);anchors[key]=r;counts[sp+'/anchors']+=1
        if r['accepted']:counts[sp+'/clock_accepted']+=1
        else:counts[sp+'/clock_rejected/'+r['reason']]+=1
    for k,v in counts.items():
        if s['counts'].get(k)!=v:raise ValueError('summary clock count mismatch: '+k)
    for line in (root/'response_v3.jsonl').open():
        r=json.loads(line);checked_digest(r);key=(r['scenario_id'],r['cutoff']);a=anchors.get(key);roster=(*key,r['actor_id']);ref=r['offline_reference'];d=ref['displacement_distances_m'];h=ref['displacement_hits'];sp=r['split']
        if r['schema']!=SCHEMA or r['training_allowed'] is not False or r['formal_sc'] is not False or r['digest'] in digests or roster in rosters or a is None or not a['accepted'] or r['sample_times']!=a['sample_times'] or (sp,r['source_digest'])!=sources[key[0]]:raise ValueError('response roster or scope')
        if len(d)!=30 or len(h)!=30 or ref['displacement_threshold_m']!=.5 or ref['tightening_applied'] is not False or any(x is not None and (type(x) not in (int,float) or not math.isfinite(x) or x<0) for x in d):raise ValueError('displacement contract')
        if [None if x is None else x>=.5 for x in d]!=h or first_sample_support(h)!=ref['targets']['first_sampled_start']:raise ValueError('sampled target replay')
        lead=r['inputs']['leader_candidates'];paths=ref['leader_paths'];sig=ref['signal_paths']
        if [q['actor_id'] for q in lead]!=[p['actor_id'] for p in paths] or [p['lane_id'] for p in sig]!=r['inputs']['lane_hypotheses']:raise ValueError('condition identity')
        for q,p in zip(lead,paths):
            if len(p['samples'])!=31 or p['samples'][0]!=q['anchor_condition']:raise ValueError('anchor path replay')
            for x in p['samples']:
                if x is None:continue
                base=q['projected_gap_m'];opening=None if base is None else x['gap_m']-base
                if x['opening_m']!=opening or x['opening_proxy']!=(None if not x['related'] or opening is None else opening>=.5):raise ValueError('gap proxy replay')
        for p in sig:
            if len(p['samples'])!=31 or any(x is not None and type(x) is not bool for x in p['samples']):raise ValueError('signal tri-state')
        counts[sp+'/outcome/'+str(support_outcome(ref['targets']['first_sampled_start']))]+=1;rows_per_scene[r['scenario_id']]+=1;digests.add(r['digest']);rosters.add(roster)
    if dict(rows_per_scene)!=s['rows_per_scene']:raise ValueError('summary row count mismatch')
    for k,v in counts.items():
        if s['counts'].get(k)!=v:raise ValueError('summary count mismatch: '+k)
    geocount=Counter();geoanchors=set()
    for line in (root/'geometry_review.jsonl').open():
        r=json.loads(line)
        if 'error' in r:
            key=next((k for k,a in anchors.items() if k[0]==r['scenario_id'] and a['anchor_index']==r['cutoff']),None)
            if key is None or not anchors[key]['accepted'] or (r['split'],r['source_digest'])!=sources[key[0]]:raise ValueError('geometry rejection identity')
            geocount['rejected']+=1
        else:
            g=r['raw'];key=(g['scenario_id'],g['cutoff']);checked_digest(g)
            if key not in anchors or not anchors[key]['accepted'] or g['sample_times']!=anchors[key]['sample_times'] or (g['split'],g['source_digest'])!=sources[key[0]]:raise ValueError('geometry identity')
            if r['derived']!=enrich_geometry(g):raise ValueError('geometry transition replay')
            b=sampled_count_bounds({a['actor_id']:a['sampled_contact'] for a in g['occupancy']}) if g['occupancy'] else None
            if r['count_bounds']!=b:raise ValueError('occupancy bounds replay')
            geocount['resource' if g['resource_id'] is not None else 'no_resource']+=1
        if key in geoanchors:raise ValueError('duplicate geometry anchor')
        geoanchors.add(key)
    if geoanchors!={k for k,v in anchors.items() if v['accepted']}:raise ValueError('incomplete geometry roster')
    for name,d in s['samples'].items():
        r=json.loads((root/'samples'/f'{name}.json').read_text());checked_digest(r)
        if d!=r['digest'] or d not in digests or not (root/'samples'/f'{name}.png').is_file():raise ValueError('sample evidence binding')
    return dict(status='EXPORTED_CONSISTENCY_PASS_NOT_RAW_LABEL_OR_TRAINING_AUTHORIZATION',clock_policy=POLICY,anchors=len(anchors),response_rows=len(rosters),geometry=dict(geocount),sample_strata=len(s['samples']),counts=dict(counts),formal_sc=False,training_allowed=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sample-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.sample_dir)
    with a.output.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps(r,indent=2))
