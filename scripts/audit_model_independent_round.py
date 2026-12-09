#!/usr/bin/env python3
"""Portable audit for the Phase7C repair round. Never grants training rights.
Raw simulator capture replay is not a new simulator run or native proof.
"""
import argparse,itertools,json,math,sys
from collections import Counter,defaultdict
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from audit_scoped_release import demand,rows

UNITS={'road':'m','collision_axis':'m','friction_slack':'dimensionless','speed':'m/s','acceleration':'m/s^2','steering':'rad','jerk':'m/s^3','steering_rate':'rad/s','terminal_resource_clearance':'m','terminal_px':'m','terminal_py':'m','terminal_psi':'rad','terminal_v':'m/s','terminal_a':'m/s^2','terminal_delta':'rad'}

def native_stats(d):
    d=Path(d);s=json.loads((d/'summary.json').read_text());c=Counter();seen=set();bind=set();values=defaultdict(list);per_split=defaultdict(list);resource=[];completion=[]
    demand(file_sha(d/'banks.jsonl')==s['files']['banks.jsonl'] and s['scope']=='NATIVE_REPLAYED_FIXED_CANDIDATE_COMPONENTS_NOT_GENERAL_SC' and s['general_deferral_labels']==0 and all(s[k] is False for k in ('training_allowed','online_allowed','formal_sc')),'native component receipt')
    from export_native_task_components import bank_value
    for r in rows(d/'banks.jsonl'):
        f=r['family'];sp=r['split'];t=r['receipt'];deadline=r['deadline'];g=r['candidates'];key=(f,t,deadline)
        demand(type(f) is int and 0<=f<9 and sp==('training' if f%3!=2 else 'validation') and t in (1,2) and deadline in (3,4,5) and key not in seen and r['digest']==canonical_digest({k:v for k,v in r.items() if k!='digest'}) and r['certificate_sha256']==s['certificate_sha256'] and r['schema']=='rampd.native_fixed_candidate_components.v1' and r['scope']=='CERTIFIED_FIXED_CURVED_CANDIDATE_BANK_ONLY' and r['general_deferral'] is None and Q(r['observation_separation_s'])==t and all(r[k] is False for k in ('training_allowed','online_allowed','formal_sc')),'native bank binding');seen.add(key)
        options={'upper','lower'};expected=set(itertools.product(options,repeat=2)) if t==1 else {(o,o) for o in options};demand(len(g)==len(expected) and {tuple(x['choices']) for x in g}==expected and r['bank_viability']==bank_value(g),'native finite candidate roster');c[sp+':banks']+=1;c[sp+':bank_'+str(r['bank_viability'])]+=1
        for x in g:
            y=x['viability'];z=x['component_evidence'];demand((x['family'],x['split'],x['receipt'],x['deadline'])==(f,sp,t,deadline) and x['binding'] not in bind and x['general_deferral'] is None and x['formal_sc'] is False and x['scope']=='FIXED_CURVED_PREFIX_AND_TWO_TAIL_CANDIDATES' and x['observation_separation']==t,'native candidate identity');bind.add(x['binding']);c[sp+':candidate_'+str(y)]+=1
            demand((z is not None)==(y==1),'native nonpositive margin mask');demand((deadline>=4 or y==0) and x['fixed_candidate_decision']==(1. if y==1 and deadline==4 else None),'native fixed deadline mask')
            if z is None:
                demand(x['margin_components']==[None,None],'native unknown/negative margin must be null');continue
            lower=z['continuous_lower_bounds'];demand(set(lower)==set(UNITS) and z['general_deferral'] is None and Q(z['fixed_start_s'])==1 and Q(z['completion_deadline_slack_s'])==deadline-4 and x['margin_components']==[lower['road']['value'],lower['collision_axis']['value']],'native positive components')
            if z['resource_opening_slack_lower_s'] is not None:
                q=Q(z['resource_opening_slack_lower_s']);demand(q>=0,'native resource slack sign');resource.append(float(q))
            completion.append(float(Q(z['completion_deadline_slack_s'])))
            for k,v in lower.items():
                a=v['value'];demand(type(a) in (int,float) and math.isfinite(a) and a>=0 and v['unit']==UNITS[k] and v['witness_scope']=='ALL_VERIFIED_WORLDS_AND_RELEVANT_SLABS','native margin component/unit');c[sp+':margin:'+k]+=1;values[k].append(a);per_split[sp,k].append(a)
    demand(seen==set(itertools.product(range(9),(1,2),(3,4,5))) and len(bind)==162 and s['candidates']==162 and s['banks']==54 and dict(c)==s['counts'],'native candidate totals')
    def stat(v):return dict(count=len(v),minimum=min(v),maximum=max(v),unique=len(set(v)))
    return dict(counts=dict(c),components={k:dict(unit=UNITS[k],**stat(v),by_split={sp:stat(per_split[sp,k]) for sp in ('training','validation') if per_split[sp,k]}) for k,v in values.items()},resource_slack=stat(resource) if resource else None,completion_slack=stat(completion),native_certificate_replayed_here=False,scope='TRANSPORTED_FIXED_CANDIDATE_SEMANTICS_NOT_NATIVE_REDERIVATION')

def projected_source_stats(source,views):
    """Exact pair/label replay independent of the external WOMD manifest.
    Roster membership against original raw manifest still requires server.
    """
    source=Path(source);views=Path(views);s=json.loads((views/'summary.json').read_text());from rampd_core.datasets.projected_pair_contract import paired_labels
    from audit_independent_label_links import projected_stats
    demand(file_sha(source)==s['source_sha256'] and file_sha(views/'pairs.jsonl')==s['labels_sha256'],'projected bytes')
    n=0;stop=Counter();profile=Counter();seen=set();source_keys={};it=iter(rows(views/'pairs.jsonl'))
    for p in rows(source):
        sha=p['spec_sha256'];demand(sha not in seen,'projected source duplicate');seen.add(sha);sp=p['spec'];source_keys[sha]=(sp['family_id'],sp['split'],sp['source_digest'],sp.get('clock_profile'),p['runs']['A']['requested_steps']);profile[sp['split']+':'+sp.get('clock_profile','unknown')+':'+str(p['runs']['A']['requested_steps'])]+=1
        for expected in paired_labels(p):
            demand(next(it,None)==expected,'projected exact source row mismatch');n+=1
        for name,v in p['runs'].items():
            if name=='AA':continue
            stop[v['stop']]+=1
            stop['final_tick_noncompletion']+=v['stop']!='HORIZON' and len(v['frames'])==v['requested_steps']+1
    demand(next(it,None) is None and len(seen)==s['source_pairs'],'projected roster length')
    ledger=None
    if (source.parent/'admission.jsonl').exists():
        q=json.loads((source.parent/'summary.json').read_text());a=source.parent/'admission.jsonl';demand(q['files']['pairs.jsonl']==file_sha(source) and q['files']['admission.jsonl']==file_sha(a) and q['manifest_sha256']==s['manifest_sha256'],'transported projected ledger binding')
        counts=Counter();admitted={};requested=defaultdict(set);keys=set();roster={}
        for x in rows(a):
            f=x['scenario_id'];sp=x['split'];identity=x['source_digest'];profile0=x['profile'];H=x['horizon_ticks'];k=(f,profile0,H);status=x['status'];demand(k not in keys and roster.setdefault(f,(sp,identity))==(sp,identity) and status in ('ACCEPTED','REJECTED_GEOMETRY','REJECTED_PROJECTED_CONTRACT'),'projected portable ledger identity');keys.add(k);requested[f].add((profile0,H));counts[sp+':'+profile0+':'+str(H)+':'+status]+=1
            if status=='ACCEPTED':
                sha=x['spec_sha256'];demand(sha not in admitted and x['reason'] is None,'projected admission positive');admitted[sha]=(f,sp,identity,profile0,H)
            else:demand(x['spec_sha256'] is None and bool(x['reason']),'projected admission negative')
        demand(admitted==source_keys and dict(counts)==q['counts'] and all(v=={tuple(z) for z in q['profiles']} for v in requested.values()) and len(keys)==q['attempts'] and len(requested)==q['requested_scenes'] and len(admitted)==q['accepted'],'transported projected admission coverage')
        ledger=dict(attempts=len(keys),accepted=len(admitted),requested_scenes=len(requested),scope=q['scope'],counts=dict(counts))
    return dict(exact_source_rows=n,profiles=dict(profile),stop_reasons=dict(stop),**projected_stats(views),admission_ledger=ledger,exact_source_replay=True,original_womd_manifest_replayed=False)

def dynamic_stats(d):
    d=Path(d);s=json.loads((d/'summary.json').read_text());demand(file_sha(d/'rows.jsonl')==s['files']['rows.jsonl'],'dynamic row bytes');c=Counter();families=defaultdict(dict);sites=set();max_delta=0.
    for r in rows(d/'rows.jsonl'):
        demand(r['digest']==canonical_digest({k:v for k,v in r.items() if k!='digest'}) and r['scope']=='SCRIPTED_DYNAMIC_SAMPLE_RETURN_AND_OFFLINE_GEOMETRY_ONLY' and all(r[k] is False for k in ('training_allowed','online_allowed','formal_sc','paired_supervision_allowed')) and all(r[k] is None for k in ('detection','occlusion','free_space','awareness')) and r['raw_only']==s['raw_only'],'dynamic row contract');n=r['target_hit_count'];demand(type(n) is int and n>=0 and r['target_positive_hit'] is (True if n else None),'dynamic hit semantics');k=(r['arm'],r['step']);f=families[r['family']];demand(k not in f,'dynamic duplicate frame');f[k]=r;sites.add(r['site_family']);c['frames']+=1;c['raw_points']+=r['raw_point_count'];c[r['arm']+':hit_positive']+=bool(n);c[r['arm']+':zero_returns']+=not n;max_delta=max(max_delta,r['max_reported_pose_delta_m'])
    from export_dynamic_ray_views import pose_error,pose_close,pose
    for f in families.values():
        H=sum(a=='A' for a,j in f);demand(set(f)==set(itertools.product(('A','AA','B'),range(H))) and H>1,'dynamic roster')
        for j in range(H):
            a=f['A',j];matches={};bad_fields={};max_d=0.;max_r=0.
            for arm in ('AA','B'):
                b=f[arm,j];g=a['offline_geometry'];h=b['offline_geometry'];bad=[]
                for k in ('target_id','target_bbox','ego_bbox','scripted_target_distance_m'):
                    if g[k]!=h[k]:bad.append(k)
                for k,u,v in [('target_pose',g['target_pose'],h['target_pose']),('ego_pose',g['ego_pose'],h['ego_pose']),('sensor_transform',a['sensor_transform'],b['sensor_transform']),('raw_sensor_transform',a['raw_sensor_transform'],b['raw_sensor_transform'])]:
                    err,ang=pose_error(u,v);max_d=max(max_d,err);max_r=max(max_r,ang)
                    if not (pose_close(u,v) if a['snapshot_bound'] else u==v):bad.append(k)
                if a['snapshot_bound'] and not pose_close(g['commanded_target_pose'],h['commanded_target_pose']):bad.append('commanded_target_pose')
                matches[arm]=not bad;bad_fields[arm]=bad;c[arm+':reported_pose_mismatch_steps']+=bool(bad)
            matched=all(matches.values());verified=a['snapshot_bound'] and matched and not s['raw_only'];c['reported_triplet_match_steps']+=matched;c['reported_triplet_mismatch_steps']+=not matched;c['snapshot_verified_triplet_steps']+=verified;c['AA_semantic_byte_matches']+=a['semantic_sha256']==f['AA',j]['semantic_sha256']
            for arm in ('A','AA','B'):
                b=f[arm,j];g=b['offline_geometry']
                if b['snapshot_bound']:
                    demand(g['snapshot_frame']==b['frame'] and all(pose(g[k]) for k in ('commanded_target_pose','semantic_snapshot_pose','raw_snapshot_pose')) and pose_close(g['target_pose'],g['commanded_target_pose']) and pose_close(b['sensor_transform'],g['semantic_snapshot_pose']) and pose_close(b['raw_sensor_transform'],g['raw_snapshot_pose']),'portable dynamic snapshot binding')
                demand(b['snapshot_bound']==a['snapshot_bound'] and b['reported_triplet_pose_match']==matched and b['reported_pair_pose_matches']==matches and b['reported_pose_mismatch_fields']==bad_fields and b['snapshot_verified_triplet']==verified and math.isclose(b['max_reported_pose_delta_m'],max_d,rel_tol=0,abs_tol=1e-10) and math.isclose(b['max_reported_angle_delta_deg'],max_r,rel_tol=0,abs_tol=1e-10),'dynamic pair mask/geometry')
            demand(s['raw_only'] or matched,'strict dynamic geometry mismatch')
    demand(dict(c)==s['counts'] and len(families)==s['geometry_profile_families'],'dynamic counts')
    return dict(counts=dict(c),physical_sites=len(sites),profile_families=len(families),max_reported_pose_delta_m=max_delta,source_replay=False,scope='DYNAMIC_MATERIALIZED_REVIEW_NOT_DETECTION_OR_ONLINE_AUTHORIZATION')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--dynamic',type=Path);p.add_argument('--projected-source',type=Path);p.add_argument('--projected-views',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.root
    if bool(a.projected_source)!=bool(a.projected_views):p.error('both projected paths required')
    if not (root or a.dynamic or a.projected_source):p.error('at least one audit source required')
    z=dict(full_joint_training_allowed=False,physical_authorization=False,formal_sc=False)
    if root:
        from audit_portable_scoped import crossing_stats
        z.update(native=native_stats(root/'native_task_components'),junction=crossing_stats(root/'junction_pilot_views'))
    if a.projected_source:z['projected']=projected_source_stats(a.projected_source,a.projected_views)
    elif root:z['projected']=projected_source_stats(root/'projected_pilot'/'pairs.jsonl',root/'projected_pilot_views')
    if a.dynamic:z['dynamic']=dynamic_stats(a.dynamic)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(z,indent=2,allow_nan=False));print(a.output)
if __name__=='__main__':main()
