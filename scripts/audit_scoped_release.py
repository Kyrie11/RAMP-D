#!/usr/bin/env python3
"""Source replay plus coverage audit of materialized supervision, independent
of whether a neural model improves. No permission changes. A missing source is
explicitly reported, never inferred as a negative label or a successful replay.
"""
import argparse,json,sys,tempfile,math
from pathlib import Path
from collections import Counter
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from build_scoped_final_catalog import register

KINDS=('factual','geometry','declared','sumo','ray','projected','task','finite','crossing','raw_motion','mechanisms','native_components','dynamic_ray')

def rows(p):
    with Path(p).open() as f:
        for line in f:yield json.loads(line)

def demand(ok,msg):
    if not ok:raise ValueError(msg)

def same_files(entry,replay):
    for name,h in entry['files'].items():demand(file_sha(replay/name)==h,'source replay byte mismatch: '+name)

def factual_stats(d):
    c=Counter()
    for split in ('training','validation'):
        for r in rows(d/(split+'.jsonl')):
            demand(r['schema']=='rampd.factual_event_views.v1' and r['split']==split and r['scope']=='OBSERVED_SAMPLED_VEHICLE_MOTION_NOT_INTENT_OR_COUNTERFACTUAL','factual scope')
            t=np.asarray(r['actual_dt']);q=np.asarray(r['query_dt']);demand(t.ndim==1 and len(t)>0 and t.shape==q.shape and np.isfinite(t).all() and np.isfinite(q).all() and t[0]>0 and q[0]>0 and (np.diff(t)>0).all() and (np.diff(q)>0).all(),'factual time grid')
            c[split+':scenes']+=1;seen=set()
            for a in r['actors']:
                aid=a['actor_id'];demand(aid not in seen,'duplicate factual actor');seen.add(aid)
                x=a['first_sampled_displacement'];v=a['terminal_recorded_speed_change'];p=a['last_window_path_speed']
                demand(any(z is not None for z in (x,v,p)),'empty actor view')
                if x is not None:
                    A=x['allowed'];demand(len(A)==len(t)+1 and all(type(z)is bool for z in A) and any(A) and x['informative']==(not all(A)),'invalid first-hit support')
                    state='unknown' if A[0] and any(A[1:]) else 'negative' if A[0] else 'positive';c[split+':start_'+state]+=1;c[split+':start_all_bins']+=all(A);c[split+':start_exact_time']+=sum(A)==1
                if v is not None:
                    v0,ve=v['initial_mps'],v['terminal_mps'];demand(math.isfinite(v0) and math.isfinite(ve) and v0>=1 and ve>=0 and abs(v['delta_mps']-(ve-v0))<1e-9 and v['drop_ge_1mps']==(ve<=v0-1),'terminal speed target')
                    c[split+':terminal_speed']+=1;c[split+':terminal_drop']+=v['drop_ge_1mps']
                if p is not None:
                    v0,poly,ch=p['initial_mps'],p['mean_path_mps'],p['mean_chord_mps'];demand(len(t)>=6 and all(math.isfinite(z) for z in (v0,poly,ch)) and min(poly,ch)>=0 and v0>=1-1e-6 and poly+1e-5>=ch and abs(p['duration_s']-(t[-1]-t[-6]))<1e-8,'path speed geometry')
                    # Float32 original comparisons at exact thresholds are replayed
                    # against raw/cache via the exporter, not rounded in this check.
                    c[split+':path_speed']+=1;c[split+':path_drop']+=p['drop_ge_1mps'];c[split+':path_chord_disagree']+=p['drop_ge_1mps']!=p['legacy_chord_drop_ge_1mps']
                    if v is not None:c[split+':terminal_path_disagree']+=v['drop_ge_1mps']!=p['drop_ge_1mps']
    return dict(c)

def sumo_stats(d):
    c=Counter();seeds={};seen=set()
    for r in rows(d/'pairs.jsonl'):
        s=r['split'];key=r['source_pair_digest'];demand(key not in seen and seeds.setdefault(r['seed'],s)==s and r['training_allowed'] is False and r['scope']=='DECLARED_STRAIGHT_LANE_OBSERVED_MOTION_PHASE_NOT_ELIGIBILITY' and set(r['arms'])=={'A','B'},'SUMO split/scope');seen.add(key);c[s+':pairs']+=1;c[s+':min_gap_bound_pairs']+=r['min_gap_bound_in_pair'];dt=r['dt_s'];L=r['vehicle_length_m'];lo,hi=r['region']['interval_m'];a,b=[np.array(r['arms'][k]['state_center_m_speed_mps']) for k in ('A','B')]
        demand(dt>0 and L>0 and lo<hi and a.shape==b.shape and a.ndim==3 and a.shape[1:]==(3,2) and np.isfinite([a,b]).all(),'SUMO state grid')
        for k,z in [('A',a),('B',b)]:
            v=r['arms'][k];dv=np.diff(z[:,1:,1],axis=0);occ=(z[:,:,0]+L/2>=lo)&(z[:,:,0]-L/2<=hi);gap=z[:-1,:-1,0]-z[:-1,1:,0]-L
            demand(np.allclose(v['speed_delta_mps'],dv,atol=1e-10,rtol=0) and np.allclose(v['sampled_acceleration_mps2'],dv/dt,atol=1e-10,rtol=0) and np.allclose(v['gap_m'],gap,atol=1e-10,rtol=0) and np.array_equal(v['occupancy'],occ) and np.array_equal(v['sampled_entry'],~occ[:-1]&occ[1:]) and np.array_equal(v['sampled_exit'],occ[:-1]&~occ[1:]),'SUMO derived quantities')
            c[s+':intervals']+=dv.size;c[s+':sampled_entry']+=int((~occ[:-1,1:]&occ[1:,1:]).sum());c[s+':sampled_exit']+=int((occ[:-1,1:]&~occ[1:,1:]).sum());c[s+':resource_positive_knots']+=int(occ[:,1:].sum());c[s+':resource_knots']+=occ[:,1:].size;c[s+':speed_up_cross']+=int(((z[:-1,1:,1]<.3)&(z[1:,1:,1]>=.3)).sum());c[s+':speed_down_cross']+=int(((z[:-1,1:,1]>=.3)&(z[1:,1:,1]<.3)).sum());c[s+':negative_gap_knots']+=int((gap<0).sum())
            for actor in ('B','C'):
                for e in v['low_speed_phase_windows'][actor]:c[s+':low_speed_'+e['termination']]+=1
        demand(np.allclose(r['paired_non_ego_position_delta_m'],b[:,1:,0]-a[:,1:,0],atol=1e-10,rtol=0) and np.allclose(r['paired_non_ego_speed_delta_mps'],b[:,1:,1]-a[:,1:,1],atol=1e-10,rtol=0),'SUMO paired effects')
    return dict(c)

def declared_stats(d):
    c=Counter();families={};seen=set();runs=set()
    for r in rows(d/'pairs.jsonl'):
        s=r['split'];demand(r['digest']==canonical_digest({k:v for k,v in r.items() if k!='digest'}) and r['pair_id'] not in seen and families.setdefault(r['family'],s)==s and not r['external_event_mask'],'declared pair identity/scope');seen.add(r['pair_id']);runs.update(r['source_run_digests']);c[s+':pairs']+=1
        a,b=r['arms'];demand(len(a)==len(b)==119 and np.array_equal(r['motion_delta'],np.array([x['progress'][1:] for x in b])-np.array([x['progress'][1:] for x in a])),'declared paired motion')
        for arm in (a,b):
            c[s+':occupancy_positive']+=sum(sum(x['occupancy'][1:]) for x in arm);c[s+':occupancy_knots']+=sum(len(x['occupancy'])-1 for x in arm);c[s+':entry']+=sum(sum(x['entry'][1:]) for x in arm);c[s+':exit']+=sum(sum(x['exit'][1:]) for x in arm);c[s+':command_changes']+=sum(x['command_change'] for x in arm)
    seen=set()
    for r in rows(d/'episodes.jsonl'):
        s=r['split'];demand(r['digest']==canonical_digest({k:v for k,v in r.items() if k!='digest'}) and r['digest'] not in seen and r['run_digest'] in runs and families[r['family']]==s,'declared episode identity');seen.add(r['digest']);y=r['target'];n=len(y);hit=r['termination']=='MOVE_OBSERVED';demand(n==r['observed_risk_steps']==len(r['at_risk_features']) and n>0 and y==[0]*(n-int(hit))+([1] if hit else []) and r['first_move_tick']==(r['cutoff_tick']+n-1 if hit else None),'declared risk target');c[s+':episodes']+=1;c[s+':risk_steps']+=n;c[s+':'+r['termination']]+=1;c[s+':max_risk_steps']=max(c[s+':max_risk_steps'],n)
    return dict(c)

def task_stats(d):
    from export_task_bank_views import group_rows,bank_target
    c=Counter();flat=[]
    for r in rows(d/'banks.jsonl'):
        g=r['candidates'];demand(bank_target(g)==r['bank_viability'] and r['general_deferral'] is None and r['bank_digest']==canonical_digest([x['binding'] for x in g]),'task bank label');flat.extend(g);s=r['split'];c[s+':banks']+=1;c[s+':bank_'+str(r['bank_viability'])]+=1
        for x in g:c[s+':candidate_'+str(x['viability'])]+=1;c[s+':margin_components']+=sum(y is not None for y in x['margin_components']);c[s+':fixed_decision']+=x.get('fixed_candidate_decision') is not None
    group_rows(flat);return dict(c)

def audit(kind,path,entry,args,tmp):
    d=Path(path);s=json.loads((d/'summary.json').read_text());p=tmp/kind;status='INTEGRITY_ONLY_SOURCE_NOT_SUPPLIED';coverage=s.get('counts',s.get('arm_counts',{}));
    if kind=='factual':
        coverage=factual_stats(d)
        from export_frozen_factual_views import run
        run(Path(s['cache_path']),p,legacy='numeric_target_source' not in s);same_files(entry,p);status='FULL_RAW_FEATURE_AND_TARGET_REPLAY'
    elif kind=='raw_motion':
        from export_raw_motion_evidence import run, audit as raw_audit
        coverage=raw_audit(d,cache=Path(s['cache_path']));run(Path(s['cache_path']),p);same_files(entry,p);status='FULL_MAPFREE_RAW_MOTION_REPLAY_NOT_MAP_ADMISSION'
    elif kind=='geometry' and args.geometry_raw and args.recovery_raw:
        from audit_consolidated_index import run
        r=run(d,args.geometry_raw,args.recovery_raw);coverage=r;status='FULL_INDEX_REFERENCE_REPLAY_NOT_INDEPENDENT_GEOMETRY'
    elif kind=='declared':
        coverage=declared_stats(d)
        if args.protocol_source and args.protocol_audit:
            from rampd_core.datasets.response_four_layer import source_runs,verify_export
            verify_export(args.protocol_source,args.protocol_audit,d,source_runs(args.protocol_source,args.protocol_audit));status='FULL_DECLARED_SOURCE_REPLAY'
    elif kind=='sumo':
        coverage=sumo_stats(d)
        if args.sumo_train and args.sumo_dev:
            from export_sumo_transition_views import run
            run(args.sumo_train,args.sumo_dev,p);same_files(entry,p);status='FULL_EXPORTED_RECEIPT_REPLAY_NOT_RAW_SIMULATOR'
    elif kind=='ray' and args.ray_source:
        from audit_semantic_visibility import audit as replay
        coverage=replay(args.ray_source,p);same_files(entry,p);status='FULL_RAW_SENSOR_REPLAY_NOT_DETECTION'
    elif kind=='projected':
        from audit_independent_label_links import projected_stats
        coverage=projected_stats(d)
        if args.projected_source and args.projected_manifest:
            from export_four_layer_projected import run
            run(args.projected_source,args.projected_manifest,p);same_files(entry,p);status='FULL_DECLARED_PROJECTED_REPLAY'
    elif kind=='mechanisms':
        from export_declared_mechanism_views import run
        coverage=run(p)['counts'];same_files(entry,p);status='FULL_DECLARED_MECHANISM_AND_AFFINE_GEOMETRY_REPLAY'
    elif kind=='native_components':
        from audit_model_independent_round import native_stats
        coverage=native_stats(d)
        if args.certificates:
            from export_native_task_components import run
            run(args.certificates,p,s['certificate_sha256']);same_files(entry,p);coverage['native_certificate_replayed_here']=True;status='NATIVE_CERTIFICATE_COMPONENT_REPLAY_NOT_GENERAL_DEFERRAL'
    elif kind=='dynamic_ray':
        from export_dynamic_ray_views import run
        sources=[Path(x['path']) for x in s['source_roster']]
        demand(all(file_sha(Path(x['path'])/'summary.json')==x['summary_sha256'] for x in s['source_roster']),'dynamic capture receipt changed')
        from audit_model_independent_round import dynamic_stats
        coverage=dynamic_stats(d);run(sources,p,raw_only=s.get('raw_only',False));same_files(entry,p);coverage['source_replay']=True;status='FULL_DYNAMIC_RAW_SENSOR_REPLAY_NOT_DETECTION'
    elif kind=='task':
        coverage=task_stats(d)
        if args.task_source:
            from export_task_bank_views import run
            result=run(args.task_source,p,args.certificates,args.score_receipt);same_files(entry,p);demand(result['certificate_rederived']==s['certificate_rederived'],'task certificate scope mismatch');status='CERTIFICATE_REDERIVED_NOT_LIVE_VERIFIER' if result['certificate_rederived'] else 'ARCHIVED_TASK_LABEL_REPLAY_ONLY'
    elif kind=='crossing':
        from export_sumo_crossing_views import run
        coverage=run([Path(x) for x in s['source_roster']['training']],[Path(x) for x in s['source_roster']['validation']],p,retain_footprints=s.get('retain_footprints',False))['counts'];same_files(entry,p);from audit_portable_scoped import crossing_stats;coverage=crossing_stats(d);status='RAW_2D_CROSSING_REPLAY_NOT_CONTINUOUS'
    elif kind=='finite':
        from export_finite_task_views import run
        coverage=run(p)['counts'];same_files(entry,p);status='INDEPENDENT_FINITE_CLASS_REPLAY'
    return dict(kind=kind,source_path=str(d.resolve()),summary_sha256=entry['summary_sha256'],files=entry['files'],calculation=status,coverage=coverage,learning='SEPARATE_MODEL_EXPERIMENT_REQUIRED',planning='SEPARATE_FIXED_SUPPORT_EXPERIMENT_REQUIRED',permission=entry['permission'])

def run(args):
    entries={}
    if args.catalog:
        c=json.loads(args.catalog.read_text());demand(c['digest']==canonical_digest({k:v for k,v in c.items() if k!='digest'}) and c['full_joint_training_allowed'] is False and c['physical_authorization'] is False,'catalog binding')
        for e in c['sources']:
            k=e['kind'];demand(k not in entries and register(e['path'],k)==e,'catalog source changed');entries[k]=e
    for k in KINDS:
        p=getattr(args,k,None)
        if p is not None:
            e=register(p,k);demand(k not in entries or entries[k]==e,'conflicting source');entries[k]=e
    demand(bool(entries),'no production source')
    with tempfile.TemporaryDirectory(prefix='rampd-replay-') as t:
        result=[audit(k,e['path'],e,args,Path(t)) for k,e in entries.items()]
    z=dict(scope='PRODUCTION_CALCULATION_AND_COVERAGE_AUDIT_NOT_MODEL_OR_PLANNER_AUTHORIZATION',sources=result,missing_sources=[k for k in KINDS if k not in entries],full_joint_training_allowed=False,physical_authorization=False,formal_sc=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(z,f,indent=2,allow_nan=False)
    return z

def parser():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    for k in ('catalog',*KINDS,'geometry_raw','recovery_raw','protocol_source','protocol_audit','sumo_train','sumo_dev','ray_source','projected_source','projected_manifest','task_source','certificates','score_receipt'):p.add_argument('--'+k.replace('_','-'),type=Path)
    return p
if __name__=='__main__':
    print(run(parser().parse_args()))
