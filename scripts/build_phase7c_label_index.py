#!/usr/bin/env python3
"""Reference existing disjoint factual shards without copying labels or granting training rights."""
import argparse, hashlib, json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from audit_mapfree_recovery import run as audit_recovery
from rampd_core.datasets.factual_dataset import file_sha

def run(g,r,out,*,fit_diagnostic=True):
    receipt=audit_recovery(g,r,fit_diagnostic=fit_diagnostic); s=json.loads((g/'summary.json').read_text()); z=json.loads((r/'summary.json').read_text()); a=s['geometry_admission']; good=set(a['accepted_ids']); bad=set(z['recovered_ids']); sources=[]; seen=set(); split_by_scene={}; counts=Counter()
    specs=[(g/'geometry_signal.jsonl','sampled_geometry','geometry',s['output_sha256']['geometry_signal.jsonl']), (g/'raw_queue_context.jsonl','start_proxy','geometry_context',s['output_sha256']['raw_queue_context.jsonl']), (g/'raw_speed_drop.jsonl','speed_drop_proxy','geometry_admitted',s['output_sha256']['raw_speed_drop.jsonl']), (r/'mapfree_motion.jsonl',None,'mapfree',z['output_sha256'])]
    for p,_,scope,h in specs:
        if file_sha(p)!=h:raise ValueError('source hash mismatch: '+str(p))
        sources.append(dict(path=str(p.resolve()),sha256=h,scope=scope))
    out.mkdir(parents=True,exist_ok=False); tmp=out/'references.jsonl.partial'
    with tmp.open('w') as dest:
        for i,(p,kind,scope,_) in enumerate(specs):
            with p.open('rb') as f:
                while True:
                    offset=f.tell(); raw=f.readline()
                    if not raw:break
                    row=json.loads(raw); sid=row['scenario_id']; split=row['split']; k=kind or {'start':'start_proxy','speed_drop':'speed_drop_proxy'}[row['label_type']]
                    if sid not in (bad if scope=='mapfree' else good) or split not in ('training','validation') or split_by_scene.setdefault(sid,split)!=split:raise ValueError('source roster or split')
                    key=(row['source_digest'],row['cutoff'],row.get('actor_id',row.get('resource_id')),k)
                    if key in seen:raise ValueError('duplicate label identity')
                    seen.add(key)
                    if k=='start_proxy':
                        allowed=(row['first_sampled_start'] if scope=='mapfree' else row['targets']['first_sampled_start'])['allowed']; state='ambiguous' if allowed[0] and any(allowed[1:]) else 'negative' if allowed[0] else 'positive'
                    elif k=='speed_drop_proxy':state='unknown' if not row['known'] else 'positive' if row['speed_drop_proxy'] else 'negative'
                    else:state='structured_mask_required'
                    counts[f'{split}:{k}:{scope}:{state}']+=1
                    dest.write(json.dumps(dict(source=i,offset=offset,length=len(raw),sha256=hashlib.sha256(raw).hexdigest(),scenario_id=sid,split=split,kind=k,feature_scope=scope,target_state=state,training_allowed=False,online_allowed=False),separators=(',',':'))+'\n')
    tmp.rename(out/'references.jsonl'); summary=dict(status='REVIEW_INDEX_COMPLETE',scope='SOURCE_REFERENCES_NOT_A_UNIFIED_FEATURE_TENSOR_OR_TRAINING_RELEASE',sources=sources,rows=len(seen),scenes_with_rows=len(split_by_scene),requested_scenes=receipt['requested'],counts=dict(counts),index_sha256=file_sha(out/'references.jsonl'),training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(summary,indent=2));return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--geometry',type=Path,required=True);p.add_argument('--recovery',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.geometry,a.recovery,a.output))
