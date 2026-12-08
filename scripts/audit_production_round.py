#!/usr/bin/env python3
"""Reconcile latest CPU treatment results with the exact prior checkpoints.
Recompute gap decomposition; summary-based evidence, not raw WOMD replay.
"""
import argparse,json,sys,math
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha


def run(old,new,out):
    p=new/'paired_cpu'/'summary.json';d=json.loads(p.read_text());raw=new/'raw_event_replay';q=json.loads((raw/'summary.json').read_text());rows=json.loads((raw/'rows.json').read_text());counts=Counter()
    for z in rows:counts.update(z['counts'])
    if len(rows)!=q['scenes'] or len({z['scenario_id'] for z in rows})!=len(rows) or dict(counts)!=q['counts'] or sum(len(z['issues']) for z in rows)!=q['start_threshold_or_support_mismatches']:raise ValueError('raw receipt disagreement')
    if q['cache_summary_sha256']!=d['cache_sha256']:raise ValueError('raw/paired cache binding')
    fits={'base17':old/'base17','mode17':old/'mode17','start17_cpu':new/'start17_cpu'};reports={};results={}
    for k,f in fits.items():
        r=json.loads((f/'training_report.json').read_text());b=d['bindings'][k];h=file_sha(f/'weights.pt');v=r['checkpoint_validation'];z=d['results'][k]
        if h!=r['weights_sha256'] or h!=b['base_binding'] or b['cache_manifest_sha256']!=r['cache_manifest_sha256'] or d['cache_sha256']!=r['cache_summary_sha256'] or not r['checkpoint_replay_match'] or abs(z['ADE']-v['top1_ADE_m'])>2e-5 or abs(z['oracle_ADE']-v['joint_minADE_m'])>2e-5 or v['valid_knots']!=d['knots'] or v['scenes']!=d['scenes']:raise ValueError('identity/metric mismatch '+k)
        reports[k]=r
        results[k]=dict(ADE=z['ADE'],oracle_ADE=z['oracle_ADE'],mode_gap=z['ADE']-z['oracle_ADE'],near_ADE=z['near_ADE'],radial_NLL=v['radial_nll_per_knot'],paired_ADE=z['paired_ADE'],paired_near=z['paired_near'],event={t:dict(known=e['known'],zero_allowed_mass=e['review']['zero_allowed_mass'],support_NLL=e['review']['support_nll'],horizon_delta_vs_base=e['paired_vs_base']['time'][-1]) for t,e in z['event'].items()},weights_sha256=h)
    base=reports['base17'];ref=results['base17']
    for k in ('mode17','start17_cpu'):
        r=reports[k];z=results[k];diff={n:[base['settings'].get(n),r['settings'].get(n)] for n in set(base['settings'])|set(r['settings']) if base['settings'].get(n)!=r['settings'].get(n)};allowed='mode_quality_weight' if k=='mode17' else 'partial_start_weight';z['settings_differences']=diff;z['controlled_config_match']=set(diff)=={allowed} and all(base[n]==r[n] for n in ('seed','torch_version','selection_metric','cache_summary_sha256','cache_manifest_sha256'));z['top1_delta_decomposition']={'oracle_change_m':z['oracle_ADE']-ref['oracle_ADE'],'mode_gap_change_m':z['mode_gap']-ref['mode_gap']}
    res=dict(scope='SERVER_RECEIPT_RECONCILIATION_NOT_NEW_WOMD_EVALUATION',paired_sha256=file_sha(p),raw_summary_sha256=file_sha(raw/'summary.json'),raw_rows_sha256=file_sha(raw/'rows.json'),raw_counts=dict(counts),raw_issues=q['start_threshold_or_support_mismatches'],results=results,base_retained=True,soft_cv_comparator_historical='SOFT_MODEL_VS_HARD_CV_NOT_LIKE_FOR_LIKE',final_admission=False);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(res,indent=2,allow_nan=False));return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.old,a.new,a.output))
