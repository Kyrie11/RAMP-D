#!/usr/bin/env python3
import argparse,json,sys
from collections import Counter
from pathlib import Path
from itertools import islice
from contextlib import ExitStack
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.derived_supervision import factual_motion_rows,raw_geometry_labels,factual_deceleration_rows,raw_sampled_speed_rows,raw_queue_context_rows
from rampd_core.datasets.factual_dataset import iter_cache_rows,file_sha
from rampd_core.datasets.split_manifest import stream_records,canonical_digest,validate_manifest,geometry_coverage

def main():
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path);g=p.add_mutually_exclusive_group();g.add_argument('--manifest',type=Path);g.add_argument('--inventory',type=Path);p.add_argument('--limit',type=int,default=50);p.add_argument('--all-raw',action='store_true');p.add_argument('--queue-context',action='store_true');p.add_argument('--raw-split',choices=['training','validation']);p.add_argument('--partition-count',type=int,default=1);p.add_argument('--partition-index',type=int,default=0);p.add_argument('--reuse-reviewed-manifest',type=Path);p.add_argument('--reuse-reviewed-source',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if not 1<=a.partition_count or not 0<=a.partition_index<a.partition_count or a.partition_count>1 and (not a.manifest or not a.all_raw or a.cache):raise ValueError('partition requires all-raw manifest only')
 if not (a.cache or a.manifest or a.inventory) or a.limit<1 or a.queue_context and not (a.manifest or a.inventory):raise ValueError('source/limit')
 if bool(a.reuse_reviewed_manifest)!=bool(a.reuse_reviewed_source) or a.reuse_reviewed_manifest and (not a.manifest or not a.all_raw or a.cache):raise ValueError('reuse requires both audited inputs and all-raw manifest')
 a.output.mkdir(parents=True,exist_ok=False);summary={}
 if a.cache:
  s=json.loads((a.cache/'summary.json').read_text());summary['cache_manifest']=s['manifest_sha256'];summary['cache_files']=s['files'];counts={k:Counter() for k in ('training','validation')};dc={k:Counter() for k in counts};scenes=Counter()
  with ExitStack() as stack:
   files={k:stack.enter_context((a.output/(k+'_motion.jsonl')).open('x')) for k in counts};speed={k:stack.enter_context((a.output/(k+'_deceleration.jsonl')).open('x')) for k in counts}
   for split,r in iter_cache_rows(a.cache):
    scenes[split]+=1
    for q in factual_motion_rows(r):counts[split][q['kind']]+=1;files[split].write(json.dumps(q,allow_nan=False)+'\n')
    for q in factual_deceleration_rows(r):
     c=dc[split];c['known' if q['known'] else 'unknown']+=1;c['positive']+=q['deceleration_proxy'] is True;c['partial_known']+=q['known'] and not q['fully_observed'];speed[split].write(json.dumps(q,allow_nan=False)+'\n')
  summary['motion']={k:dict(v) for k,v in counts.items()};summary['deceleration']={k:dict(v) for k,v in dc.items()};summary['cache_scenes']=dict(scenes)
 if a.manifest or a.inventory:
  manifest=json.loads(a.manifest.read_text()) if a.manifest else None
  selected=None;rejected=[]
  if manifest:
   validate_manifest(manifest);eligible=[r for r in manifest['records'] if a.raw_split is None or r['split']==a.raw_split]
   if a.reuse_reviewed_manifest:
    from rampd_core.datasets.review_reuse import reviewed_coverage
    covered,summary['reused_review']=reviewed_coverage(manifest,a.reuse_reviewed_manifest,a.reuse_reviewed_source,queue_context=a.queue_context)
    eligible=[r for r in eligible if r['scenario_id'] not in covered]
   shards=sorted({(r['split'],r['shard']) for r in eligible});assigned=set(shards[a.partition_index::a.partition_count]);selected={r['scenario_id'] for r in eligible if (r['split'],r['shard']) in assigned}
   if not selected:raise ValueError('empty manifest partition')
   def reject(row):
    rejected.append(row);print('GEOMETRY_REJECT',json.dumps(row,allow_nan=False),file=sys.stderr,flush=True)
   records=stream_records(manifest,selected_ids=selected,on_geometry_reject=reject)
  else:records=(r for r in json.loads(a.inventory.read_text())['records'] if a.raw_split is None or r['scene']['manifest']['split']==a.raw_split)
  counts=Counter();seen=set();queue=Counter()
  with ExitStack() as stack:
   f=stack.enter_context((a.output/'geometry_signal.jsonl').open('x'));speed=stack.enter_context((a.output/'raw_speed_drop.jsonl').open('x'));qf=stack.enter_context((a.output/'raw_queue_context.jsonl').open('x')) if a.queue_context else None
   for r in records if a.all_raw else islice(records,a.limit):
    q=raw_geometry_labels(r);sid=q['scenario_id'];
    if sid in seen:raise ValueError('duplicate source scene')
    seen.add(sid)
    for v in raw_sampled_speed_rows(r):
     # A normalized inventory is review-only, not a raw-byte replay.
     v['raw_source_replayed']=bool(manifest);v['training_allowed']=bool(manifest and v['training_allowed']);counts['raw_speed_known']+=v['known'];counts['raw_speed_positive']+=v['speed_drop_proxy'] is True;speed.write(json.dumps(v,allow_nan=False)+'\n')
    if qf:
     for v in raw_queue_context_rows(r):
      qf.write(json.dumps(v,allow_nan=False)+'\n');queue['actors']+=1;queue['leader_candidates']+=bool(v['leader_candidates']);queue['signal_candidates']+=bool(v['recorded_signal_hypotheses']);queue['start_known']+=v['targets']['first_sampled_start']['known'];queue['start_positive']+=not v['targets']['first_sampled_start']['allowed'][0];queue['sampled_signal_change_hypotheses']+=sum(not s['first_sampled_change']['allowed'][0] for s in v['targets']['signal_changes']);queue['stationary_leader_targets']+=len(v['targets']['leader_starts'])
      a0=v['targets']['first_sampled_start']['allowed']; outcome='ambiguous' if a0[0] and any(a0[1:]) else 'known_no_crossing' if a0[0] else 'known_crossing';queue['binary_'+outcome]+=1
    if len(seen)%100==0:print(f'accepted {len(seen)}, rejected {len(rejected)}',file=sys.stderr,flush=True)
    counts['scenes']+=1;counts['resource_scenes']+=q['resource_id'] is not None;counts['signal_lanes']+=len(q['signal_transitions']);counts['signal_changes']+=sum(x['first_sampled_change'] is not None for x in q['signal_transitions']);counts['sampled_known']+=sum(v is not None for x in q['occupancy'] for v in x['sampled_contact']);counts['sampled_occupied']+=sum(v is True for x in q['occupancy'] for v in x['sampled_contact']);counts['sampled_unknown']+=sum(v is None for x in q['occupancy'] for v in x['sampled_contact']);f.write(json.dumps(q,allow_nan=False)+'\n')
  if manifest:
   requested=selected if a.all_raw else seen|{r['scenario_id'] for r in rejected}
   summary['geometry_admission']=geometry_coverage(manifest,requested,seen,rejected)
   if not seen:raise ValueError('no admitted scenes; see GEOMETRY_REJECT diagnostics')
   # A full traversal can contain rejections, never claim full label coverage.
   summary['raw_all_requested_records_accounted']=bool(a.all_raw)
   for key in ('scenes','resource_scenes','signal_lanes','signal_changes','sampled_known','sampled_occupied','sampled_unknown','raw_speed_known','raw_speed_positive'):counts[key]+=0
   if a.queue_context:
    for key in ('actors','leader_candidates','signal_candidates','start_known','start_positive','sampled_signal_change_hypotheses','stationary_leader_targets','binary_ambiguous','binary_known_no_crossing','binary_known_crossing'):queue[key]+=0
  summary['raw']=dict(counts);summary['raw_queue']=dict(queue);summary['raw_source_replayed']=bool(manifest);summary['raw_source_sha256']=file_sha(a.manifest or a.inventory);summary['raw_all_manifest_records']=bool(a.all_raw and manifest and len(seen)==len(manifest['records']));summary['raw_all_selected_records']=bool(a.all_raw and manifest and seen==selected);summary['partition']=dict(count=a.partition_count,index=a.partition_index,split=a.raw_split,scenarios=len(seen),scenario_ids_digest=canonical_digest(sorted(seen)))
 summary['output_sha256']={p.name:file_sha(p) for p in sorted(a.output.glob('*.jsonl'))};summary['status']='SCOPED_DERIVATION_COMPLETE_WITH_GEOMETRY_REJECTIONS' if summary.get('geometry_admission',{}).get('rejected') else 'SCOPED_DERIVATION_COMPLETE';summary['formal_sc']=False;summary['full_joint_training_allowed']=False
 tmp=a.output/'summary.json.tmp';tmp.write_text(json.dumps(summary,indent=2,allow_nan=False));tmp.replace(a.output/'summary.json');print({k:v for k,v in summary.items() if k!='geometry_admission'})
 if 'geometry_admission' in summary:print({k:v for k,v in summary['geometry_admission'].items() if k.endswith('_splits')})
if __name__=='__main__':main()
