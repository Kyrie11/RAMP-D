#!/usr/bin/env python3
"""Review existing V6/V7 physical evidence and target applicability.
No new simulation, Native integration, label definition or training grant.
Small exact teachers are independently replayed using their existing solver.
Native cells: archived certificate byte binding and finite public policy table,
not a new continuous certificate. Sensor data: existing replay receipt + target
reconstruction, not a new raw sensor acquisition or detection model.
"""
import argparse,json,sys,math
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest


def require(ok,msg):
    if not ok:raise ValueError(msg)


def load(d,filename='rows.jsonl'):
    d=Path(d);s=json.loads((d/'summary.json').read_text())
    require(s.get('training_allowed') is False and s.get('formal_sc') is False,'review source permission: '+str(d))
    for name,h in s['files'].items():
        require(Path(name).name==name and file_sha(d/name)==h,'source bytes: '+str(d/name))
    rows=list(map(json.loads,(d/filename).open()))
    for r in rows:
        require(r['digest']==canonical_digest({k:v for k,v in r.items() if k!='digest'}),'row digest: '+str(d))
        require(all(r.get(k) is False for k in ('training_allowed','online_allowed','formal_sc')),'row permission: '+str(d))
    return s,rows


def teacher(d):
    from rampd_core.continuous_corridor_reference import CorridorWorld
    from export_physical_deferral_v7 import build
    from rampd_core.learning.supervision_objectives import viability_term,deadline_term
    import torch
    s,rows=load(d);counts=Counter();seen=set();cells=Counter();labels=[];bounds=[];diagnostic=[]
    for r in rows:
        require(r['family'] not in seen and r['split'] in ('training','validation'),'teacher family');seen.add(r['family'])
        worlds=[CorridorWorld(w['name'],w['opens'],w['receipt'],w['actor_delay']) for w in r['worlds']]
        actual=build(worlds,[w['closes'] for w in r['worlds']],r['deadline_s'])
        require(actual=={k:v for k,v in r.items() if k not in ('family','split','digest')},'restricted teacher replay')
        require(r['general_deferral'] is None,'unrestricted deadline fabricated')
        label=r['restricted_viability'];lo=r['restricted_irreversible_deferral_lower_s'];hi=r['restricted_irreversible_deferral_upper_s']
        counts[r['split']+':families']+=1;counts[r['split']+':viability:'+str(label)]+=1;counts[r['split']+':decision_relevant']+=r['disjoint_possible_start_sets'];counts[r['split']+':exact_restricted_deferral']+=lo is not None and lo==hi
        cells.update(x['status'] for x in r['cells']);labels.append(label);bounds.append((lo,hi))
        # Same exact rest-WAIT prefix and decision-relevant pair, not a join
        # with the unrelated ROADWork stationary observation experiments.
        times=list(map(Q,r['decision_grid_s']));sep=next((t for t in times if worlds[0].observed(t)!=worlds[1].observed(t)),None)
        diagnostic.append(dict(family=r['family'],split=r['split'],restricted_viability=label,first_disjoint_deterministic_wait_history_s=None if sep is None else str(sep),restricted_deferral_lower_s=lo,restricted_deferral_upper_s=hi,restricted_gap_interval_s=[str(sep-Q(hi)),str(sep-Q(lo))] if label==1 and r['disjoint_possible_start_sets'] and sep is not None and lo is not None and hi is not None else None))
    require(len(rows)==s['rows'] and dict(counts)==s['counts'],'teacher count receipt')
    # Local gradient test only, with dummy logits and an appended UNKNOWN.
    # It is intentionally NOT a model fit or source authorization.
    lab=torch.tensor(labels+[-1]);x=torch.zeros(len(lab),requires_grad=True);v=viability_term(x,lab,torch.ones_like(lab,dtype=torch.bool));v.value.backward();require(x.grad[-1]==0,'UNKNOWN viability gradient')
    bounds.append((None,None));l=torch.tensor([float(Q(a)) if a is not None else 0. for a,b in bounds]);u=torch.tensor([float(Q(b)) if b is not None else 0. for a,b in bounds]);lk=torch.tensor([a is not None for a,b in bounds]);uk=torch.tensor([b is not None for a,b in bounds]);p=torch.zeros(len(l),requires_grad=True);t=deadline_term(p,l,u,lk,uk,torch.ones_like(lk));t.value.backward();require(p.grad[-1]==0,'UNKNOWN deadline gradient')
    return dict(rows=len(rows),cells=dict(cells),counts=dict(counts),viability_denominator=v.denominator,deadline_denominator=t.denominator,unknown_viability_gradient=float(x.grad[-1]),unknown_deadline_gradient=float(p.grad[-1]),same_prefix_restricted_diagnostics=diagnostic,scope='EXACT_RESTRICTED_POLICY_CLASS_REPLAY_NOT_GENERAL_CONTINUOUS_TRUTH')


def common_go(d):
    from rampd_core.continuous_corridor_reference import CorridorWorld,verify,solve
    s,rows=load(d);counts=Counter();seen=set()
    for r in rows:
        require(r['family'] not in seen and r['general_deferral'] is None,'common GO scope');seen.add(r['family']);worlds=[CorridorWorld(**w) for w in r['worlds']];deadline=Q(r['deadline_s']);upper=deadline-8
        proofs={w.name:verify(w,upper,deadline,substep=Q(1,8)) for w in worlds};policy=solve(worlds,deadline);attained=all(x['ok'] for x in proofs.values())
        require(proofs==r['at_upper'] and policy==r['policy'] and r['upper_attained_by_common_go']==attained and Q(r['latest_common_go_start_upper_s'])==upper,'common GO replay')
        if attained:require(Q(r['latest_common_go_start_lower_s'])==upper,'common GO lower')
        elif r['latest_common_go_start_lower_s'] is not None:require(all(verify(w,Q(r['latest_common_go_start_lower_s']),deadline,substep=Q(1,8))['ok'] for w in worlds),'common GO lower proof')
        require(r['viability_positive'] is (True if attained or policy['status']=='VERIFIED_RESTRICTED_CONTINUOUS_POLICY' else None),'common GO viability')
        sp=r['split'];counts[sp+':families']+=1;counts[sp+':positive']+=r['viability_positive'] is True;counts[sp+':exact_latest_common_go_start']+=attained
    require(len(rows)==s['rows'] and dict(counts)==s['counts'],'common GO count receipt')
    return dict(rows=len(rows),counts=dict(counts),scope='FIXED_COMMON_GO_LATEST_START_NOT_BRANCH_DEFERRAL')


def observation(d,closure):
    from export_declared_observation_support_v7 import build
    from rampd_core.datasets.incident_scenarios import CLOCK_PROFILES
    s,rows=load(d);cs,cr=load(closure);h=file_sha(Path(closure)/'rows.jsonl');require(s['source_sha256']==h,'observation source binding');groups={}
    for r in cr:
        spec=r['pair']['spec'];key=(spec['split'],spec['family_id']);g=groups.setdefault(key,{});require(r['profile'] not in g,'duplicate profile');g[r['profile']]=spec
    counts=Counter();seen=set()
    for r in rows:
        key=(r['split'],r['family']);cond=r['condition'];specs=groups[key];require(set(specs)==set(CLOCK_PROFILES) and (key,cond) not in seen and r['source_sha256']==h,'observation family');seen.add((key,cond))
        actual=build(specs,r['position_m'],steps=len(r['times_s'])-1);require(canonical_digest(actual)==canonical_digest({k:v for k,v in r.items() if k not in ('split','family','condition','source_sha256','digest')}),'observation support replay')
        require(r['general_Tobs_plus'] is None and not r['decision_relevance_proved'] and not r['physical_prefix_certified'],'observation scope');counts[r['split']+':'+cond+':'+r['separation']['status']]+=1
    require(len(rows)==s['rows'] and seen=={(k,c) for k in groups for c in ('within_declared_cue','outside_declared_cue')} and dict(counts)==s['counts'],'observation coverage')
    return dict(rows=len(rows),counts=dict(counts),scope='FINITE_DECLARED_HISTORY_SUPPORT_NOT_GENERAL_TOBS')


def sensor(d):
    from export_ray_temporal_v7 import episode
    s,rows=load(d,'episodes.jsonl');counts=Counter();roads={};seen=set();captures=set()
    for r in rows:
        key=(r['family'],r['arm']);require(key not in seen and roads.setdefault(r['road_group'],r['split'])==r['split'],'sensor identity/split');seen.add(key)
        ep=episode(r['sample_times_s'],r['semantic_hit_counts'],r['proposal_association_positive']);require(all(r[k]==v for k,v in ep.items()),'sensor target replay')
        require(r['first_actual_detection_s'] is None and r['awareness'] is None and r['guaranteed_separation_s'] is None,'unsupported detection target')
        source=Path(r['source_path']);require(file_sha(source/'summary.json')==r['source_summary_sha256'],'sensor source summary');require([q['time_s'] for q in r['public_raw_references']]==r['sample_times_s'],'sensor clock')
        # Verify existing raw reference bytes without simulating or recasting rays.
        for q in r['public_raw_references']:
            require(Path(q['file']).name==q['file'] and file_sha(source/q['file'])==q['sha256'],'raw sensor bytes')
        sp=r['split'];counts[sp+':episodes']+=1;counts[sp+':frames']+=len(r['sample_times_s']);counts[sp+':transitions']+=r['transition_count'];counts[sp+':proposal_positive']+=sum(x is True for x in r['proposal_association_positive']);captures.add((sp,r['family']))
    for sp,f in captures:counts[sp+':captures']+=1;require({a for fam,a in seen if fam==f}=={'A','AA','B'},'sensor arm roster')
    admitted={sp:sum(x==sp for x in roads.values()) for sp in ('training','validation')}
    require(dict(counts)==s['counts'] and all(admitted[sp]<=s['road_groups'][sp] for sp in admitted),'sensor receipt counts')
    return dict(rows=len(rows),counts=dict(counts),admitted_road_groups=admitted,planned_road_groups=s['road_groups'],scope='RAW_BYTE_AND_SAMPLED_TARGET_REPLAY_NOT_DETECTION')


def roadwork(d,kind,templates=None):
    from rampd_core.datasets.shared_resource_scenario import audit,simulate
    from export_roadwork_closure_geometry_v7 import build
    s,rows=load(d);counts=Counter();families={}
    source_rows=None
    if templates is not None:
        source=Path(templates)/'templates.jsonl';meta=json.loads((Path(templates)/'summary.json').read_text())
        require(file_sha(source)==meta['templates_sha256']==s['source_sha256'] and meta['formal_rule_labels'] is False,'ROADWork template source')
        source_rows={canonical_digest(r) for r in map(json.loads,source.open())}
    for r in rows:
        require(r['source_digest']==canonical_digest(r['source_template']) and (source_rows is None or r['source_digest'] in source_rows),'ROADWork source row')
        if kind=='controller':
            require(canonical_digest(r['trace'])==canonical_digest(simulate(**r['config'])) and canonical_digest(r['audit'])==canonical_digest(audit(r['trace'])) and r['audit']['ok'],'controller replay')
            require(all(r[k] is None for k in ('human_awareness','physical_acceleration','real_motion_truth','formal_rule_from_image')),'controller overclaim');f=r['physical_family']
        else:
            actual=build(r['source_template'],r['profile'],r['seed']);require(canonical_digest(actual)==canonical_digest({k:v for k,v in r.items() if k!='digest'}),'closure geometry replay');require(r['actual_construction_duration_s'] is None,'real construction duration fabricated');f=r['family']
        require(families.setdefault(f,r['split'])==r['split'],'physical family split leakage');counts[r['split']]+=1
    require(len(rows)==s['instances' if kind=='controller' else 'rows'],'roadwork row count')
    return dict(rows=len(rows),families=len(families),counts=dict(counts),scope='DECLARED_MECHANISM_REPLAY_NOT_REAL_IMAGE_METRIC_TRUTH')


def native(d,source=None):
    from export_native_prefix_v6 import common_prefix_cells
    s,rows=load(d);counts=Counter();certs={};seen=set();prior={}
    if source is not None:
        base,old=load(source);require(file_sha(Path(source)/'rows.jsonl')==s['source_sha256'],'native prior source')
        prior={r['family']:r for r in old}
    for r in rows:
        f=r['family'];require(f not in seen and r['general_deferral'] is None,'native family/scope');seen.add(f)
        if source is not None and r['split']!='evaluation_only':
            a=prior[f];require(r['source_row_digest']==a['digest'] and r['task']==a['task'] and r['initial']==a['initial'] and r['paths'][:len(a['paths'])]==a['paths'],'native old task/path binding')
            oldcells=[dict(c,certificate=dict(c['certificate'],root=str(Path(source).resolve()))) for c in a['evidence']]
            require(r['evidence'][:len(oldcells)]==oldcells,'native old cell proof binding')
        if r['split']=='evaluation_only':require(r['source_row_digest'] is None,'native anchor scope')
        table={(c['world'],c['path_index']):c['status'] for c in r['evidence']};require(len(table)==len(r['evidence']),'native duplicate cell')
        for c in r['evidence']:
            ref=c['certificate'];counts[r['split']+':cell:'+c['status']]+=1
            if ref['status']=='GENERATED':
                path=Path(ref['root'])/ref['file'];h=ref['sha256']
                if path not in certs:certs[path]=file_sha(path)
                require(certs[path]==h,'native certificate bytes')
            require(c['status']=='PASS' if c['margin_components'] is not None else c['status']!='PASS','native margin scope')
        q=common_prefix_cells({w:x['observations'] for w,x in r['task']['worlds'].items()},r['paths'],table);require(q==r['common_control_prefix_cells'],'native finite policy replay');good=[c for c in q if c['verdict']=='PASS'];possible=[c for c in q if c['verdict']!='FAIL'];require(r['restricted_bank_viability']==(1 if good else -1 if possible else 0) and r['declared_task_viability_positive']==(1 if good else None),'native viability scope')
        counts[r['split']+':families']+=1;counts[r['split']+':positive_families']+=bool(good)
    require(len(rows)==s['families'] and all(counts[k]==v for k,v in s['counts'].items() if k.endswith((':families',':positive_families'))),'native receipt')
    return dict(rows=len(rows),counts=dict(counts),certificate_files=len(certs),scope='ARCHIVED_CERTIFICATE_BYTES_AND_FINITE_POLICY_REPLAY_NOT_NEW_NATIVE_PROOF')


def run(v6,v7,out,roadwork_templates=None):
    v6,v7,out=map(Path,(v6,v7,out));out.mkdir(parents=True,exist_ok=False);result={}
    checks=[('physical_deferral',lambda:teacher(v7/'physical_deferral')),('restricted_continuous_time',lambda:common_go(v7/'restricted_continuous_time')),('observation_support',lambda:observation(v7/'observation_support',v6/'roadwork_declared')),('ray_temporal',lambda:sensor(v7/'ray_temporal')),('roadwork_controller',lambda:roadwork(v7/'roadwork_controller','controller',roadwork_templates)),('roadwork_geometry',lambda:roadwork(v7/'roadwork_geometry','geometry',roadwork_templates)),('native_bank_extension',lambda:native(v7/'native_bank_extension',v6/'native_prefix'))]
    failed=False
    for name,fn in checks:
        print('Review',name,flush=True)
        try:result[name]=dict(status='SCOPED_REVIEW_PASS',summary_sha256=file_sha(v7/name/'summary.json'),**fn())
        except Exception as e:result[name]=dict(status='REVIEW_FAILED',error_type=type(e).__name__,error=str(e));failed=True
    report=dict(scope='V6_V7_EXISTING_LABEL_CONSUMPTION_AND_SCOPED_PHYSICAL_REVIEW_NOT_NEW_TRAINING_AUTHORIZATION',sources=result,all_configured_reviews_pass=not failed,all_paper_labels_complete=False,full_joint_training_allowed=False,formal_sc=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--v6',type=Path,required=True);p.add_argument('--v7',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--roadwork-templates',type=Path,required=True);a=p.parse_args();r=run(a.v6,a.v7,a.output,a.roadwork_templates);print(json.dumps(r,indent=2));raise SystemExit(0 if r['all_configured_reviews_pass'] else 1)
