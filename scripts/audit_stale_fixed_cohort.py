#!/usr/bin/env python3
"""Frozen-base missingness diagnosis, no optimizer. Common affected actors and
identical truth across ages. Offline oracle current state NEVER goes to model.
"""
import argparse,json,sys,random
from pathlib import Path
from collections import Counter
import torch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from train_stale_adapter import rolling_features
from rampd_core.datasets.split_manifest import stream_records,validate_manifest,canonical_digest
from rampd_core.datasets.factual_dataset import file_sha,cache_metadata
from rampd_core.datasets.stale_evaluation_manifest import validation_partition
from rampd_core.datasets.collate import collate
from rampd_core.learning.factual_checkpoint import load_factual_only
from rampd_core.learning.stale_residual_adapter import controlled_stale,common_stale_cohort,physical_missingness_diagnostics

DELAYS=(0,2,5,10,15)
@torch.no_grad()
def run(manifest,cache,fit,out,cap=300,seed=7,overlap_policy="error",**kwargs):
    if cap<1:raise ValueError('positive cap')
    m=json.loads(Path(manifest).read_text());validate_manifest(m);old,_,_=cache_metadata(cache);r=json.loads((Path(fit)/'training_report.json').read_text())
    if m.get('stale_evaluation_only') and m.get('base_manifest_sha256')!=canonical_digest(old):raise ValueError('fresh evaluation manifest belongs to another base cache')
    model,bind=load_factual_only(fit)
    if r['cache_summary_sha256']!=file_sha(Path(cache)/'summary.json') or bind['cache_manifest_sha256']!=canonical_digest(old):raise ValueError('cache binding')
    val,overlaps=validation_partition(old,m)
    if overlap_policy not in ('error','exclude'):raise ValueError('invalid overlap policy')
    if overlaps and overlap_policy=='error':
        raise ValueError(f'fresh validation required: {len(overlaps)} overlapping validation records, {len(val)} fresh; examples={[(x["record"]["scenario_id"],list(x["matched_by"])) for x in overlaps[:5]]}. Use --overlap-policy exclude only for a fresh subset, or build_stale_eval_manifest.py.')
    if len(val)<cap:
        hint='No fresh records remain; reducing cap cannot help. Reuse a successful stale_fresh_manifest.json or run build_stale_eval_manifest.py.' if not val else 'Build a fresh manifest or explicitly reduce cap.'
        raise ValueError(f'insufficient fresh validation: {len(val)} < requested {cap}; overlaps={len(overlaps)}; {hint}')
    chosen=set(random.Random(seed).sample(sorted(x['scenario_id'] for x in val),cap));groups={d:Counter() for d in DELAYS};rejected=[];scenes=0;cohort_scenes=0;seen=set();strata={d:{} for d in DELAYS}
    def bad(r):
        sid=r['scenario_id'];seen.add(sid);rejected.append(dict(scenario_id=sid,reason='GEOMETRY_REJECT',issues=r['issues']))
    for rec in stream_records(m,selected_ids=chosen,on_geometry_reject=bad,**kwargs):
        sid=rec['scene']['manifest']['scenario_id'];seen.add(sid)
        try:row=rolling_features(rec,25)
        except ValueError as e:rejected.append(dict(scenario_id=rec['scene']['manifest']['scenario_id'],reason=str(e)));continue
        b=collate([row]);i=b['inputs'];y=b['target'];v=b['valid'];common=common_stale_cohort(i)&v.any(-1);v=v&common[...,None];n=int(v.sum());scenes+=1
        if not n:continue
        cohort_scenes+=1
        for d in DELAYS:
            x,e=controlled_stale(i,d,actor_selection=common if d else None);p=model(x,b['candidate']);q=groups[d];q['knots']+=n;q['actors']+=int(common.sum());q['actual_age_sum_s']+=float(x['anchor_age_s'][common].sum());err=(p['xy']-y[:,None]).norm(dim=-1);q['base_expected_error_sum']+=float((err*v[:,None]*p['logits'].softmax(-1)[:,:,None,None]).sum());a=x['anchor_state'];cv=a[:,:,None,:2]+a[:,:,None,4:6]*x['dt'][:,None,:,None];q['cv_error_sum']+=float(((cv-y).norm(dim=-1)*v).sum());q['anchor_error_sum']+=float((a[...,:2]-i['history'][:,:,-1,:2]).norm(dim=-1)[common].sum())
            if d:
                diag=physical_missingness_diagnostics(i,x,e,y,v,p,p);z=diag['all']
                for name,vals in diag.items():strata[d].setdefault(name,Counter()).update(vals)
                for k in ('ca_error_sum','oracle_current_cv_error_sum','speed_delta_sum','heading_delta_rad_sum'):q[k]+=z[k]
    if seen!=chosen:raise ValueError('incomplete fresh evaluation roster')
    if not scenes or not groups[0]['knots'] or len({q['knots'] for q in groups.values()})!=1:raise ValueError('empty or different cohort')
    output={str(d):dict(q,expected_ADE=q['base_expected_error_sum']/q['knots'],CV_ADE=q['cv_error_sum']/q['knots'],mean_anchor_error=q['anchor_error_sum']/q['actors'],mean_actual_age_s=q['actual_age_sum_s']/q['actors'],oracle_current_CV_ADE=q['oracle_current_cv_error_sum']/q['knots'] if d else q['cv_error_sum']/q['knots'],CA_ADE=q['ca_error_sum']/q['knots'] if d else None) for d,q in groups.items()};res=dict(scope='OFFLINE_FIXED_CORRUPTIBLE_COHORT_NOT_ONLINE_PERCEPTION',model_binding=bind,manifest_sha256=canonical_digest(m),selected_ids=sorted(chosen),fresh_available=len(val),overlap_policy=overlap_policy,excluded_overlaps=overlaps,scenes=scenes,cohort_scenes=cohort_scenes,zero_cohort_scenes=scenes-cohort_scenes,rejected=rejected,physical_strata={str(d):{k:dict(v,**{q.replace("_error_sum","_ADE"):v[q]/v["knots"] if v["knots"] else None for q in ("cv_error_sum","ca_error_sum","oracle_current_cv_error_sum","base_error_sum")}) for k,v in g.items()} for d,g in strata.items()},results=output,optimization_steps=0,training_allowed=False,online_allowed=False,formal_sc=False);out.mkdir(parents=True,exist_ok=False);(out/'summary.json').write_text(json.dumps(res,indent=2,allow_nan=False));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cap',type=int,default=300);p.add_argument('--seed',type=int,default=7);p.add_argument('--overlap-policy',choices=('error','exclude'),default='error');a=p.parse_args();torch.set_num_threads(1);print(run(a.manifest,a.cache,a.fit,a.output,a.cap,a.seed,a.overlap_policy))
