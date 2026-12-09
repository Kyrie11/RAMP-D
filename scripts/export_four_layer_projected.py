#!/usr/bin/env python3
"""Export audited source-bound projected pairs; never promote to real training."""
import argparse,json,sys,tempfile,shutil
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.projected_pair_contract import paired_labels
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import validate_manifest,canonical_digest


def run(source,manifest,out):
    m=json.loads(manifest.read_text());validate_manifest(m)
    if m.get('evaluation_only'):raise ValueError('held-out evaluation manifest cannot generate training evidence')
    roster={r['scenario_id']:r for r in m['records']};seen=set();counts=Counter();source_sha=file_sha(source);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent))
    try:
        p=tmp/'pairs.jsonl'
        with p.open('x') as f:
            for line in source.open():
                pair=json.loads(line);s=pair['spec'];r=roster.get(s['family_id'])
                if r is None or (s['source_digest'],s['split'])!=(r['record_sha256'],r['split']) or pair['spec_sha256'] in seen:raise ValueError('projected source manifest/duplicate binding')
                seen.add(pair['spec_sha256'])
                for q in paired_labels(pair):
                    counts[q['split']+':'+q['intervention']]+=1;counts['common_ticks']+=sum(q['paired_motion_mask']);counts['unknown_ticks']+=len(q['paired_motion_mask'])-sum(q['paired_motion_mask']);counts['external_invariant_pairs']+=q['external_event_invariance_mask'];f.write(json.dumps(q,allow_nan=False)+'\n')
        if not seen or file_sha(source)!=source_sha:raise ValueError('empty or changed source')
        summary=dict(scope='EXACT_DECLARED_PROJECTED_REPLAY_ONLY',source_sha256=source_sha,manifest_sha256=canonical_digest(m),labels_sha256=file_sha(p),counts=dict(counts),source_pairs=len(seen),training_allowed=False,formal_sc=False,online_allowed=False)
        (tmp/'summary.json').write_text(json.dumps(summary,indent=2));tmp.rename(out);return summary
    except BaseException:shutil.rmtree(tmp);raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.manifest,a.output))
