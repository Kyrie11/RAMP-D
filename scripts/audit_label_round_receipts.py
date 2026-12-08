#!/usr/bin/env python3
"""Bind uploaded reports to exact weights; never infer a treatment effect from unmatched arms."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha


def audit(root):
    root=Path(root); runs={}; reports={}
    for arm in ('base17','mode17','start17'):
        p=root/arm; r=json.loads((p/'training_report.json').read_text()); s=json.loads((root/(arm+'_signals')/'summary.json').read_text()); h=file_sha(p/'weights.pt')
        if h!=r['weights_sha256'] or not r['checkpoint_replay_match']:raise ValueError(arm+' checkpoint bytes/replay')
        m=r['checkpoint_validation']; gap=s['mode_gap']['all']; identity=h==s['model_binding']['base_binding']; cache=r['cache_summary_sha256']==s['cache_summary_sha256'] and r['cache_manifest_sha256']==s['model_binding']['cache_manifest_sha256']; parity=abs(m['top1_ADE_m']-gap['top1_ADE_m'])<2e-5 and abs(m['joint_minADE_m']-gap['global_joint_oracle_ADE_m'])<2e-5 and m['valid_knots']==gap['knots']
        runs[arm]=dict(weights_sha256=h,signals_weights_sha256=s['model_binding']['base_binding'],signals_binding_match=identity,signals_cache_match=cache,signals_metric_match=parity,signals_admitted=identity and cache and parity,device=r['settings']['device'],best_epoch=r['best_epoch'],validation=m,mode_gap=m['top1_ADE_m']-m['joint_minADE_m']);reports[arm]=r
        if identity and cache and parity:runs[arm].update(signals=s['mode_gap'],start_vs_cv=s['start_distribution']['paired_brier']['time'][-1],zero_allowed_mass=s['start_distribution']['model']['zero_allowed_mass'])
    b=reports['base17']; differences={}
    for arm in ('mode17','start17'):
        r=reports[arm]; differences[arm]={k:[b['settings'].get(k),r['settings'].get(k)] for k in set(b['settings'])|set(r['settings']) if b['settings'].get(k)!=r['settings'].get(k)}
        other={k:v for k,v in differences[arm].items() if k not in ('mode_quality_weight','partial_start_weight')}
        runs[arm]['controlled_config_match']=not other and r['seed']==b['seed'] and all(r[k]==b[k] for k in ('cache_manifest_sha256','cache_summary_sha256','selection_metric','torch_version'))
    return dict(scope='RECEIPT_AUDIT_NOT_NEW_RAW_CACHE_REPLAY',runs=runs,setting_differences=differences,final_admission=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reports',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();z=audit(a.reports);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(z,indent=2,allow_nan=False));print(json.dumps(z,indent=2))
