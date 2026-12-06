#!/usr/bin/env python3
"""Check exact bytes vs canonical JSON separately; never load a checkpoint here."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest,validate_manifest

def run(base_cache,base_run,stale_manifest,derived,derived_manifest,stale_result=None):
    base=json.loads((base_cache/'manifest.json').read_text()); stale=json.loads(stale_manifest.read_text()); dm=json.loads(derived_manifest.read_text())
    for m in (base,stale,dm):validate_manifest(m)
    report=json.loads((base_run/'training_report.json').read_text()); ds=json.loads((derived/'summary.json').read_text())
    checks={'base_weights':file_sha(base_run/'weights.pt')==report['weights_sha256'], 'base_cache_summary':file_sha(base_cache/'summary.json')==report['cache_summary_sha256'], 'base_manifest':canonical_digest(base)==report['cache_manifest_sha256'], 'derived_manifest_exact_bytes':file_sha(derived_manifest)==ds['raw_source_sha256']}
    for n,h in ds['output_sha256'].items():
        if Path(n).name!=n:raise ValueError('invalid label filename')
        checks['label:'+n]=file_sha(derived/n)==h
    prior=base['records']+base.get('excluded_validation_records',[]); ids={r['scenario_id'] for r in prior}; hs={r['record_sha256'] for r in prior};pv={r['scenario_id'] for r in prior if r['split']=='validation'}
    checks['stale_fresh_exact_ids']=not any((r['split']=='validation' and (r['scenario_id'] in ids or r['record_sha256'] in hs)) or (r['split']=='training' and r['scenario_id'] in pv) for r in stale['records'])
    if stale_result:
        d=json.loads(stale_result.read_text());checks['stale_result_base']=d['base_sha256']==file_sha(base_run/'weights.pt');checks['stale_result_manifest_canonical']=d['manifest_sha256']==canonical_digest(stale)
    return dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,stale_manifest_file_sha256=file_sha(stale_manifest),stale_manifest_canonical_sha256=canonical_digest(stale),derived_manifest_file_sha256=file_sha(derived_manifest),same_manifest_bytes=file_sha(stale_manifest)==file_sha(derived_manifest),scope='EXACT_SOURCE_BINDING_NOT_GLOBAL_LOG_FAMILY_OR_TRAINING_AUTHORIZATION')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base-cache','base-run','stale-manifest','derived','derived-manifest','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--stale-result',type=Path);a=p.parse_args();r=run(a.base_cache,a.base_run,a.stale_manifest,a.derived,a.derived_manifest,a.stale_result)
    with a.output.open('x') as f:json.dump(r,f,indent=2)
    print(r);sys.exit(0 if r['status']=='PASS' else 3)
