#!/usr/bin/env python3
"""Fail-fast path and byte identity preflight; not label authorization."""
import argparse, hashlib,json
from pathlib import Path

def check(root, output=None):
    root=Path(root).resolve(); r=root/'reports'
    p=dict(OLD=r/'phase7bc_finalize',GRID=r/'phase7bc_converge',C=r/'phase7bc_relation/factual_external',RUN=r/'local_radial_17',AD=r/'phase7bc_supervision/start_7/start_time_integrated_average.pt',PAIRS=r,PREV=r/'phase7bc_closure')
    files=[p['C']/'manifest.json',p['RUN']/'weights.pt',p['AD'],p['GRID']/'transition_labels/source_runs.jsonl',p['PREV']/'release_challenge/source_pairs.jsonl',p['PREV']/'projected_context/summary.json']+[r/f'response_{v}/pairs.jsonl' for v in ('nominal','early','late_receipt','no_ego_delivery','delayed_effect')]
    files += [p['PREV']/'continuous/summary.json',p['PREV']/'continuous_native/summary.json',p['PREV']/'restricted_branch/scenario.json',p['PREV']/'restricted_branch/continuous.json',p['PREV']/'restricted_branch/native/summary.json']
    missing=[str(f) for f in files if not f.is_file() or f.stat().st_size==0];rows=[]
    for f in files:
        if str(f) in missing:continue
        h=hashlib.sha256()
        with f.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
        rows.append(dict(path=str(f),bytes=f.stat().st_size,sha256=h.hexdigest()))
    result=dict(status='PATHS_PRESENT_NOT_LABEL_AUTHORIZATION' if not missing else 'MISSING_REQUIRED_INPUTS',paths={k:str(v) for k,v in p.items()},missing=missing,files=rows)
    if output:
        output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/home/senzeyu2/code/RAMP-D'));p.add_argument('--output',type=Path);a=p.parse_args();r=check(a.root,a.output);print(json.dumps(r,indent=2));raise SystemExit(2 if r['missing'] else 0)
