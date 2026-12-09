#!/usr/bin/env python3
"""Versioned staged dataset catalog. Full production means all *admitted* rows
of each declared source, not all possible data, not joint-training release.
No optional source can silently fill an unavailable objective. Bind bytes and
carry exact quantity/scope/permissions; raw evidence remains at its source.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import cache_metadata,file_sha
from rampd_core.datasets.split_manifest import canonical_digest
HEADS=('joint','event','occupancy','observation','viability','margin','deadline','causal')


def register(path,kind):
    d=Path(path).resolve();s=json.loads((d/'summary.json').read_text());p={};targets={};consumer=None;replay=None;permissions='REVIEW_ONLY'
    if kind=='factual':
        if s['schema']!='rampd.frozen_factual_views_release.v1' or s['scope']!='ALL_ACCEPTED_EXISTING_ROSTER_NOT_ALL_WOMD' or s['auxiliary_training_allowed'] is not False:raise ValueError('factual scope')
        cache=Path(s['cache_path']);m,meta,expected=cache_metadata(cache)
        if s['cache_summary_sha256']!=file_sha(cache/'summary.json') or s['cache_manifest_sha256']!=meta['manifest_sha256'] or s['source_files']!=meta['files'] or s['accepted']!=len(expected):raise ValueError('factual cache binding')
        p={k+'.jsonl':v for k,v in s['files'].items()};seen=set()
        for name in p:
            for line in (d/name).open():
                r=json.loads(line);sid=r['scenario_id'];e=expected.get(sid)
                if sid in seen or e is None or r['split']!=e['split'] or name!=r['split']+'.jsonl' or r['source_digest']!=e['record_sha256'] or r['auxiliary_training_allowed'] is not False or r['online_allowed'] is not False:raise ValueError('factual view identity')
                seen.add(sid)
        if seen!=set(expected):raise ValueError('incomplete factual views')
        targets={'joint':'existing logged-action factual trajectory; derived sampled motion and speed views audit-only'};consumer='scripts/train_factual.py --cache '+str(cache);permissions='EXISTING_FACTUAL_CACHE_RIGHTS_ONLY';replay='FULL_ACCEPTED_ROSTER_FEATURE_AND_EVENT_REPLAY'
    elif kind=='raw_motion':
        from export_raw_motion_evidence import audit
        audit(d,cache=Path(s['cache_path']))
        p={'rows.jsonl':s['rows_sha256']};targets={'joint':'raw observed vehicle motion, actual clocks and derived motion events; overlaps existing roster; not extra independent examples'};replay='FULL_REQUESTED_MAPFREE_RAW_MOTION_REVIEW'
    elif kind=='geometry':
        if s['scope']!='SOURCE_REFERENCES_NOT_A_UNIFIED_FEATURE_TENSOR_OR_TRAINING_RELEASE' or s['training_allowed'] is not False:raise ValueError('geometry scope')
        p={'references.jsonl':s['index_sha256']};targets={'occupancy':'sampled footprint/declared swept geometry with masks','joint':'sampled motion proxies only'}
        for x in s['sources']:
            if file_sha(x['path'])!=x['sha256']:raise ValueError('geometry underlying source bytes')
        replay='EXISTING_INDEX_NOT_NEW_GEOMETRY_TRUTH'
    elif kind=='declared':
        if s['status']!='DECLARED_RESPONSE_EPISODES_AND_PAIRS_REPLAY_PASS' or s['real_world_training_allowed'] is not False or s['online_allowed'] is not False:raise ValueError('declared scope')
        p=s['files'];targets={'joint':'declared longitudinal paths and conditional motion','event':'declared actuated controller complete commands','occupancy':'declared resource lifecycle','observation':'declared recipient perception not human awareness','causal':'declared paired wait intervention; no exogenous invariance target'};permissions='EXISTING_DECLARED_TRAIN_SPLIT_ONLY';consumer='scripts/train_four_layer_response.py (requires original audit and source replay)';replay='DECLARED_SOURCE_REPLAY_RECEIPT'
    elif kind=='sumo':
        if s['scope']!='OBSERVABLE_TRANSITION_VIEWS_REVIEW_ONLY' or s['eligibility_labels']!=0 or s['training_allowed'] is not False:raise ValueError('SUMO scope')
        p={'pairs.jsonl':s['labels_sha256']};targets={'joint':'sampled longitudinal velocity/position transitions','occupancy':'straight lane interval sample geometry','causal':'matched simulator ego-release intervention'};replay='EXPORTED_PAIR_RECEIPT_NOT_RAW_SIMULATOR_REPLAY'
    elif kind=='projected':
        if s['scope']!='EXACT_DECLARED_PROJECTED_REPLAY_ONLY' or s['training_allowed'] is not False:raise ValueError('projected scope')
        p={'pairs.jsonl':s['labels_sha256']};targets={'joint':'projected declared path, not logged counterfactual','event':'declared external rule lifecycle','occupancy':'projected sample geometry','observation':'declared local/receipt evidence','causal':'paired projected intervention and exogenous invariance'};replay='DECLARED_PROJECTED_SOURCE_REPLAY'
    elif kind=='ray':
        if s['scope']!='STATIC_SEMANTIC_RECEIPT_REVIEW' or any(s[k]!=0 for k in ('detection_labels','occlusion_labels','free_space_labels')) or s['training_allowed'] is not False:raise ValueError('ray scope')
        p={'rows.jsonl':s['rows_sha256']};targets={'observation':'sampled semantic return count only'};replay='SENSOR_RECEIPT_REPLAY'
    elif kind=='task':
        if s['scope']!='ARCHIVED_CERTIFICATE_LABEL_BANK_SHADOW_NOT_LIVE_VERIFIER' or s['general_deferral_labels']!=0 or s['training_allowed'] is not False:raise ValueError('task scope')
        p={'banks.jsonl':s['output_sha256']};targets={'viability':'fixed candidate and complete enumerated candidate bank only','margin':'road/collision lower bounds for positive fixed candidates','deadline':'fixed candidate and public observation clocks, general deferral unavailable'};replay='CERTIFICATE_REDERIVED' if s['certificate_rederived'] else 'ARCHIVED_LABELS_ONLY'
    elif kind=='crossing':
        if s['scope']!='SUMO_CROSSING_PAIR_REVIEW_ONLY' or s['training_allowed'] is not False:raise ValueError('crossing scope')
        p={'pairs.jsonl':s['labels_sha256']};targets={'joint':'sampled 2D motion and speed transitions','occupancy':'sampled oriented rectangle and junction polygon contact','causal':'matched SUMO ego-release intervention only'};replay='RAW_CROSSING_CAPTURE_REPLAY_ONLY'
    elif kind=='finite':
        if s['scope']!='FULL_EXISTING_DECLARED_SAFE_WAIT_ROSTER_NOT_CONTINUOUS_SC' or s['general_deferral_labels']!=0 or s['physical_margin_labels']!=0 or s['training_allowed'] is not False or s['independent_refined_grid_all_cells'] is not True:raise ValueError('finite task scope')
        p=s['files'];targets={'viability':'complete declared safe-staging route class at a public information cell','deadline':'restricted forced wait deadline and common option start intervals only'};replay='INDEPENDENT_REFINED_GRID_FINITE_CLASS'
    elif kind=='mechanisms':
        if s['scope']!='FULL_DECLARED_MECHANISM_ROSTER_NOT_REAL_OR_NATIVE' or s['training_allowed'] is not False:raise ValueError('mechanism scope')
        p=s['files'];targets={'joint':'declared response motion transitions','event':'actuated command versions','occupancy':'exact affine contact fractions','observation':'declared per-agent received permit','causal':'shared initial condition paired response, actuated event differences','margin':'exact declared affine axis separation only, not native margin'};replay='EXACT_DECLARED_MECHANISM_REGENERATION'
    elif kind=='native_components':
        if s['scope']!='NATIVE_REPLAYED_FIXED_CANDIDATE_COMPONENTS_NOT_GENERAL_SC' or s['training_allowed'] is not False or s['general_deferral_labels']!=0:raise ValueError('native component scope')
        p=s['files'];targets={'viability':'complete fixed curved candidate bank only','margin':'native certificate per-constraint lower bounds, separate units','deadline':'fixed candidate start, exact declared receipt and completion slack, not general deferral'};replay='NATIVE_CERTIFICATE_COMPONENT_REPLAY'
    elif kind=='dynamic_ray':
        if s['scope']!='DYNAMIC_SCRIPTED_SENSOR_EVIDENCE_REVIEW_ONLY' or s['training_allowed'] is not False or any(s[k]!=0 for k in ('detection_labels','occlusion_labels','free_space_labels','awareness_labels')):raise ValueError('dynamic ray scope')
        p=s['files'];targets={'observation':'actual sampled returns and offline scripted geometry; not detection/occlusion/awareness'};replay='DYNAMIC_RAW_SENSOR_REPLAY'
    else:raise ValueError('unknown kind')
    if s.get('formal_sc') is not False or not p or any(Path(n).name!=n or file_sha(d/n)!=h for n,h in p.items()):raise ValueError('source integrity/scope')
    return dict(kind=kind,path=str(d),summary_sha256=file_sha(d/'summary.json'),files=p,targets=targets,permission=permissions,consumer=consumer,replay=replay,online_allowed=False)


def run(out,**sources):
    entries=[register(v,k) for k,v in sources.items() if v is not None]
    if not any(x['kind']=='factual' for x in entries):raise ValueError('factual full-roster views required')
    if len({x['path'] for x in entries})!=len(entries):raise ValueError('duplicate source')
    result=dict(schema='rampd.scoped_dataset_catalog.v1',scope='STAGED_FULL_ADMITTED_ROSTERS_NOT_FINAL_JOINT_TRAINING_AUTHORIZATION',sources=entries,objectives={h:[dict(kind=x['kind'],quantity=x['targets'][h],permission=x['permission']) for x in entries if h in x['targets']] for h in HEADS},missing_required_evidence=['real paired 2D intervention generalization','calibrated public observation likelihood/detection','general same-prefix continuous deferral','fixed-budget full Planner incremental value'],full_joint_training_allowed=False,physical_authorization=False,formal_sc=False)
    result['digest']=canonical_digest(result);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--factual',type=Path,required=True)
    for k in ('geometry','declared','sumo','projected','ray','task','finite','crossing','raw_motion','mechanisms','native_components','dynamic_ray'):p.add_argument('--'+k.replace('_','-'),type=Path)
    a=p.parse_args();print(run(a.output,**{k:v for k,v in vars(a).items() if k!='output'}))
