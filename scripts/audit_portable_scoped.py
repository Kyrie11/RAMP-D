#!/usr/bin/env python3
"""Audit transported scoped data without trusting server absolute paths.
Byte binding is not raw-source rederivation; missing evidence stays explicit.
No changes to training/online/physical permissions.
"""
import argparse,json,sys,math,tempfile
from collections import Counter
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest,validate_manifest
from audit_scoped_release import rows,demand,factual_stats,declared_stats,sumo_stats,task_stats
from build_scoped_final_catalog import register
from shapely.geometry import Polygon
from export_sumo_crossing_views import footprint
DIRS=dict(factual='factual_views',declared='declared_response',sumo='sumo_views',ray='ray_views',task='task_banks',finite='finite_task_views',crossing='crossing',projected='projected_views',raw_motion='raw_motion_evidence',mechanisms='declared_mechanisms',native_components='native_task_components',dynamic_ray='dynamic_ray_views')

def crossing_stats(d):
    counts=Counter();seeds={};seen=set();details=[]
    for r in rows(d/'pairs.jsonl'):
        s=r['split'];seed=r['seed'];key=canonical_digest(r['source_hashes']);demand(r['digest']==canonical_digest({k:v for k,v in r.items() if k!='digest'}) and key not in seen and seeds.setdefault(seed,s)==s,'crossing identity');seen.add(key)
        demand(s in ('training','validation') and r['actor_ids']==['ego','cross','follow'] and r['dt_s']==.1 and r['scope']=='SAMPLED_2D_JUNCTION_RESOURCE_NOT_CONTINUOUS_OR_LEGAL_ELIGIBILITY' and all(r[k] is False for k in ('training_allowed','online_allowed','formal_sc')) and set(r['arms'])=={'A','B'},'crossing scope')
        poly=Polygon(r['resource_polygon_xy']);demand(poly.is_valid and poly.area>0,'crossing resource');a0,b0=r['intervention_release_ticks'];ps=[];vs=[];hs=[];os=[];arm_detail={}
        for arm in ('A','B'):
            a=r['arms'][arm];p=np.asarray(a['center_xy_m'],float);v=np.asarray(a['speed_mps'],float);h=np.asarray(a['heading_deg'],float);o=np.asarray(a['occupancy']);n=len(p)
            demand(p.shape==(n,3,2) and v.shape==h.shape==o.shape==(n,3) and o.dtype==bool and np.isfinite(p).all() and np.isfinite(v).all() and np.isfinite(h).all() and (v>=0).all() and (v<=20).all() and (h>=0).all() and (h<=360).all() and 0<=a0<b0<n-1,'crossing arrays')
            demand(np.allclose(a['position_delta_m'],np.diff(p,axis=0),atol=1e-10,rtol=0) and np.allclose(a['speed_delta_mps'],np.diff(v,axis=0),atol=1e-10,rtol=0) and np.array_equal(a['sampled_entry'],~o[:-1]&o[1:]) and np.array_equal(a['sampled_exit'],o[:-1]&~o[1:]),'crossing derived targets')
            # v1 omits actual dimensions and front coordinates. Nominal route geometry is
            # a diagnostic only; v2 retains raw footprint inputs for independent replay.
            bound='footprint_inputs' in a
            if bound:
                raw=a['footprint_inputs'];times=np.asarray(a['actual_times_s']);release=a0 if arm=='A' else b0;demand(len(raw)==n and times.shape==(n,) and np.isfinite(times).all() and np.allclose(times-times[0],np.arange(n)*r['dt_s'],atol=1e-7,rtol=0) and a['ego_command_previous_interval']==[None]+[0. if k<release else -1. for k in range(n-1)],'footprint evidence time/control')
            wrong=0;overlap=0
            for k in range(n):
                boxes=[]
                for i in range(3):
                    if bound:
                        state=raw[k][i];demand(abs(state['speed_mps']-v[k,i])<1e-9 and abs(state['angle_deg']-h[k,i])<1e-9,'footprint speed/heading')
                    else:
                        u=np.array([math.sin(math.radians(h[k,i])),math.cos(math.radians(h[k,i]))]);state=dict(front_xy=(p[k,i]+2.25*u).tolist(),angle_deg=h[k,i],speed_mps=v[k,i],length_m=4.5,width_m=1.8)
                    center,box=footprint(state);demand(np.allclose(center,p[k,i],atol=1e-8,rtol=0),'footprint center');boxes.append(box);wrong+=int(box.intersects(poly)!=o[k,i])
                overlap+=int(any(x.intersects(y) for j,x in enumerate(boxes) for y in boxes[j+1:]))
            if bound:demand(wrong==overlap==0,'crossing raw footprint geometry')
            demand(bound==(r['schema']=='rampd.sumo_crossing_views.v2'),'crossing schema/evidence scope')
            counts[s+':pairs_arms']+=1;counts[s+':intervals']+=2*(n-1);counts[s+':entry']+=int((~o[:-1,1:]&o[1:,1:]).sum());counts[s+':exit']+=int((o[:-1,1:]&~o[1:,1:]).sum());counts[s+':occupancy_positive']+=int(o[:,1:].sum());counts[s+':occupancy_knots']+=o[:,1:].size;counts[s+':speed_up']+=int(((v[:-1,1:]<.3)&(v[1:,1:]>=.3)).sum());counts[s+':speed_down']+=int(((v[:-1,1:]>=.3)&(v[1:,1:]<.3)).sum());counts[s+':nominal_or_bound_geometry_mismatches']+=wrong;counts[s+':nominal_or_bound_overlap_knots']+=overlap;counts[s+':bound_geometry_arms']+=int(bound)
            counts[s+':reentry']+=int(sum(sum(not o[k,i] and o[k+1,i] and bool((o[:k,i]&~o[1:k+1,i]).any()) for k in range(n-1)) for i in (1,2)))
            counts[s+':turning_actor_arms']+=sum(float(np.ptp(np.unwrap(np.deg2rad(h[:,i]))))>=math.radians(15.) for i in range(3))
            arm_detail[arm]=dict(entry_ticks=[(np.flatnonzero(~o[:-1,i]&o[1:,i])+1).astype(int).tolist() for i in range(3)],exit_ticks=[(np.flatnonzero(o[:-1,i]&~o[1:,i])+1).astype(int).tolist() for i in range(3)],occupancy_knots=o.sum(0).tolist(),geometry_inputs_bound=bound)
            ps.append(p);vs.append(v);hs.append(h);os.append(o)
        a,b=ps;demand(a.shape==b.shape and all(np.allclose(z[0][:a0+1],z[1][:a0+1],atol=1e-7,rtol=0) for z in (ps,vs,hs)) and np.array_equal(os[0][:a0+1],os[1][:a0+1]),'crossing common prefix');delta=b[:,1:]-a[:,1:];demand(np.allclose(r['paired_non_ego_position_delta_m'],delta,atol=1e-10,rtol=0),'crossing paired effects');counts[s+':pairs']+=1;counts[s+':effect_pairs']+=int(np.max(np.abs(delta))>1e-6)
        details.append(dict(seed=seed,split=s,mechanism=r.get('mechanism','perpendicular'),horizon_s=(len(a)-1)*r['dt_s'],max_delta_m=np.linalg.norm(delta,axis=-1).max(0).tolist(),mean_delta_m=np.linalg.norm(delta,axis=-1).mean(0).tolist(),arms=arm_detail))
    return dict(counts=counts,details=details,geometry_scope='v1 nominal dimensions 4.5m x 1.8m only; v2 row inputs if present; not independent raw simulator replay')

def ray_stats(d):
    counts=Counter();keys=set();fam=set();arms={}
    for r in rows(d/'rows.jsonl'):
        key=(r['arm'],r['step']);demand(key not in keys and r['digest']==canonical_digest({k:v for k,v in r.items() if k!='digest'}) and r['scope']=='SAMPLED_SEMANTIC_RETURN_COUNT_ONLY' and all(r[k] is None for k in ('detection','occlusion','free_space')) and all(r[k] is False for k in ('training_allowed','online_allowed','formal_sc')),'ray scope/identity');keys.add(key);fam.add(r['family']);n=r['target_hit_count'];demand(type(n)==int and n>=0 and r['target_positive_hit'] is (True if n>0 else None),'ray return count');counts[r['arm']+':frames']+=1;counts[r['arm']+':hits']+=n;arms[key]=r
    for arm in ('A','AA','B'):
        a=sorted((v for (k,_),v in arms.items() if k==arm),key=lambda r:r['step']);demand(a and [r['step'] for r in a]==list(range(len(a))) and all(y['time_s']>x['time_s'] for x,y in zip(a,a[1:])),'ray time/order')
    demand(all(arms['A',k]['raw_sha256']==arms['AA',k]['raw_sha256'] for a,k in keys if a=='A'),'ray AA');return dict(counts=counts,families=len(fam))

def factual_extra(d,manifest=None):
    seen=set();digests=set();max_dt=0.;c=Counter();m=json.loads((d/'summary.json').read_text());reject={r['scenario_id']:r for r in m['rejected']};demand(len(reject)==len(m['rejected']),'duplicate rejects')
    for split in ('training','validation'):
        for r in rows(d/(split+'.jsonl')):
            sid=r['scenario_id'];h=r['source_digest'];demand(sid not in seen and h not in digests and sid not in reject and r['auxiliary_training_allowed'] is False and r['online_allowed'] is False,'factual scene identity/scope');seen.add(sid);digests.add(h);max_dt=max(max_dt,float(np.max(np.abs(np.array(r['actual_dt'])-np.array(r['query_dt'])))));c[split]+=1
    demand(dict(c)==m['split_counts'] and len(seen)==m['accepted'] and len(seen)+len(reject)==m['requested'],'factual roster count')
    res=dict(max_record_query_difference_s=max_dt,accepted=len(seen),rejected=len(reject),rejected_reasons=Counter(r['reason'] for r in reject.values()))
    if manifest:
        validate_manifest(manifest);demand(manifest.get('base_manifest_sha256')==m['cache_manifest_sha256'],'fresh manifest base binding');old={r['scenario_id'] for r in manifest['records'] if r['split']=='training'}|{r['scenario_id'] for r in manifest['excluded_validation_records']};fresh={r['scenario_id'] for r in manifest['records'] if r['split']=='validation'};demand(not ((seen|set(reject))&fresh) and (seen|set(reject))<=old,'fresh roster overlap or base roster missing');res['fresh_manifest_exact_id_disjoint']=True
    return res

def run(root,out,manifest=None):
    root=Path(root);c=json.loads((root/'catalog.json').read_text());demand(c['digest']==canonical_digest({k:v for k,v in c.items() if k!='digest'}) and all(c[k] is False for k in ('full_joint_training_allowed','physical_authorization','formal_sc')),'catalog digest/permission');entries={}
    for e in c['sources']:
        k=e['kind'];demand(k not in entries and e['online_allowed'] is False,'catalog entry');entries[k]=e
    result={};external=[]
    for k,e in entries.items():
        if k not in DIRS:external.append(k);continue
        d=root/DIRS[k];demand(d.is_dir(),'missing registered source '+k);demand(file_sha(d/'summary.json')==e['summary_sha256'],'summary hash '+k)
        for n,h in e['files'].items():demand(Path(n).name==n and file_sha(d/n)==h,'file hash '+k+':'+n)
    for k,name in DIRS.items():
        d=root/name
        if not d.is_dir():continue
        e=entries.get(k);s=json.loads((d/'summary.json').read_text())
        if k not in ('factual','raw_motion'):
            local=register(d,k)
            if e:demand({x:v for x,v in local.items() if x!='path'}=={x:v for x,v in e.items() if x!='path'},'catalog source contract '+k)
        if k=='factual':
            demand(s['schema']=='rampd.frozen_factual_views_release.v1' and s['auxiliary_training_allowed'] is False and s['formal_sc'] is False and e is not None and e['permission']=='EXISTING_FACTUAL_CACHE_RIGHTS_ONLY' and e['files']=={n+'.jsonl':h for n,h in s['files'].items()},'factual receipt scope')
            stats=dict(labels=factual_stats(d),roster=factual_extra(d,manifest))
        elif k=='raw_motion':
            from export_raw_motion_evidence import audit
            stats=audit(d)
        elif k=='declared':stats=declared_stats(d)
        elif k=='sumo':stats=sumo_stats(d)
        elif k=='task':stats=task_stats(d)
        elif k=='ray':stats=ray_stats(d)
        elif k=='crossing':stats=crossing_stats(d)
        elif k=='projected':
            from audit_independent_label_links import projected_stats
            stats=projected_stats(d)
        elif k=='mechanisms':
            from export_declared_mechanism_views import run as regenerate
            with tempfile.TemporaryDirectory() as t:
                p=Path(t)/'regenerated';regenerate(p);demand(file_sha(p/'pairs.jsonl')==s['files']['pairs.jsonl'],'mechanism replay mismatch')
            stats=dict(counts=s['counts'],independent_regeneration=True)
        elif k=='finite':
            from export_finite_task_views import run as regenerate
            with tempfile.TemporaryDirectory() as t:
                p=Path(t)/'regenerated';regenerate(p);demand(all(file_sha(p/n)==h for n,h in s['files'].items()),'finite independent regeneration mismatch')
            stats=dict(counts=s['counts'],independent_regeneration=True)
        elif k=='native_components':
            from audit_model_independent_round import native_stats
            stats=native_stats(d)
        elif k=='dynamic_ray':
            from audit_model_independent_round import dynamic_stats
            stats=dynamic_stats(d)
        else:stats={'scope':'file integrity only'}
        result[k]=dict(registered=e is not None,permission=e['permission'] if e else 'NOT_REGISTERED',source_replay='EXACT_FINITE_REGENERATION' if k=='finite' else 'EXACT_DECLARED_REGENERATION' if k=='mechanisms' else 'MATERIALIZED_SEMANTIC_CHECK_ONLY_EXTERNAL_RAW_NOT_REPLAYED',statistics=stats)
    z=dict(scope='PORTABLE_ARTIFACT_AUDIT_NOT_RAW_SOURCE_OR_TRAINING_AUTHORIZATION',sources=result,external_unavailable=external,unregistered_present=[k for k in result if k not in entries],missing_sources=[k for k in DIRS if k not in result],full_joint_training_allowed=False,physical_authorization=False,formal_sc=False);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(z,f,indent=2,allow_nan=False)
    return z
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--fresh-manifest',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.root,a.output,json.loads(a.fresh_manifest.read_text()) if a.fresh_manifest else None))
