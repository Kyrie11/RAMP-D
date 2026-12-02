#!/usr/bin/env python3
"""Bind V3 cutoff inputs to existing factual cache anchors; score generated paths.
No observed future condition is passed to either model. Optional adapter review.
"""
import argparse,json,sys
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch,numpy as np
from rampd_core.datasets.factual_dataset import load_cache,file_sha,cache_metadata
from rampd_core.datasets.split_manifest import canonical_digest,validate_external_evaluation
from rampd_core.datasets.collate import collate
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.joint_response_rollout import JointResponseRollout,response_outputs
from rampd_core.datasets.sampled_label_contract import first_sample_support
from rampd_core.learning.response_world_proposal import V3Checkpoint
from rampd_core.learning.joint_v3_review import review_v3_paths
from rampd_core.learning.response_distribution_review import distribution_review,paired_brier_delta_bounds


def run(a):
    if a.limit<1:raise ValueError('limit')
    torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=False);sets,summary=load_cache(a.cache);r=json.loads((a.run/'training_report.json').read_text());old=json.loads((a.original_cache/'summary.json').read_text());w=a.run/'weights.pt';s=r['settings'];
    if file_sha(w)!=r['weights_sha256'] or file_sha(a.original_cache/'summary.json')!=r['cache_summary_sha256'] or old['manifest_sha256']!=r['cache_manifest_sha256'] or old['settings']!=summary['settings']:raise ValueError('base binding')
    om,_,_=cache_metadata(a.original_cache);nm,_,_=cache_metadata(a.cache);validate_external_evaluation(om,nm)
    m=FactualJointModel(s['d'],s['modes'],s['neighbors'],**{k:s.get(k,False) for k in ('motion_context','soft_gate','query_modes','local_history','anchor_cv','trajectory_modes')});m.load_state_dict(torch.load(w,map_location='cpu',weights_only=True));m.require_prefix_consistent_mode_prior();m.eval()
    adapter_hash=None
    if a.adapter_run:
        ar=json.loads((a.adapter_run/'summary.json').read_text());ck=a.adapter_run/f'{a.adapter_kind}_{a.adapter_seed}.pt';entry=next((x for x in ar['results'] if x['kind']==a.adapter_kind and x['seed']==a.adapter_seed),None)
        if not entry or entry['checkpoint_sha256']!=file_sha(ck) or ar['base_binding']!=file_sha(w) or ar['cache_summary_sha256']!=file_sha(a.cache/'summary.json'):raise ValueError('adapter binding')
        m=JointResponseRollout(m);m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));m.eval();adapter_hash=file_sha(ck)
    # Only review validation scenes; match exact record, actor and original cutoff.
    scenes={v['scenario_id']:v for v in sorted(sets['validation'],key=lambda x:x['scenario_id'])[:a.limit]};by=defaultdict(list);counts=Counter();sha=file_sha(a.labels);manifest=json.loads(a.summary.read_text());expected=manifest.get('output_sha256')
    if expected!=sha:raise ValueError('V3 file digest mismatch; supply actual sample summary')
    for line in a.labels.open():
        q=json.loads(line);row=scenes.get(q['scenario_id']);
        if row is None or q['split']!='validation' or abs(q['cutoff']-row['context']['decision_time_s'])>1e-7:continue
        if q['digest']!=canonical_digest({k:v for k,v in q.items() if k!='digest'}) or q['source_digest']!=row['source_digest']:raise ValueError('V3 row binding')
        by[q['scenario_id']].append(q)
    checkpoint=V3Checkpoint(a.v3_weights);P=[];Q=[];A=[];reviews=[]
    with torch.no_grad():
        for sid,qs in by.items():
            row=scenes[sid];b=collate([row]);pred=m(b['inputs'],b['candidate'],dynamic=a.adapter_kind!='history_adapter') if isinstance(m,JointResponseRollout) else m(b['inputs'],b['candidate']);# use explicit candidate ego path, not the factual model's unused ego prediction
            pred['xy']=pred['xy'].clone();pred['xy'][:,:,0]=b['candidate'][:,None,:,:2];hard=response_outputs(pred,b['inputs'])['mass'][0].tolist();ids=list(map(str,row['actor_ids']))
            for q in qs:
                i=str(q['actor_id']);ls=[str(x['actor_id']) for x in q['inputs']['leader_candidates']];
                if i not in ids or not set(ls)<=set(ids):counts['unrepresented_actor_or_leader']+=1;continue
                if i==ids[0]:raise ValueError('ego response target')
                j=ids.index(i);ref=q['offline_reference'];allowed=ref['targets']['first_sampled_start']['allowed'];target=np.asarray(row['targets']['xy'][j]);anchor=np.asarray(row['inputs']['history'][j][-1][:2]);dist=np.linalg.norm(target-anchor,axis=-1);valid=row['targets']['valid'][j];raw_dist=ref['displacement_distances_m']
                if len(raw_dist)!=len(valid) or any((v!=(d is not None)) or (v and abs(float(x)-d)>.002) for v,d,x in zip(valid,raw_dist,dist)):raise ValueError('cache/V3 sampled target mismatch')
                if first_sample_support([bool(x>=.5) if v else None for x,v in zip(dist,valid)])['allowed']!=allowed:raise ValueError('cache/V3 first-hit mismatch (inspect threshold boundary)')
                if any(abs(float(t-q['cutoff'])-d)>1e-6 for t,d in zip(q['sample_times'][1:],row['targets']['actual_dt'])):raise ValueError('cache/V3 source clock mismatch')
                result=review_v3_paths(pred,b['inputs']['history'],ids,i,q['inputs'],checkpoint);P.append(hard[ids.index(i)]);Q.append(result['mixed_conditional_mass']);A.append(allowed);reviews.append(dict(scene=sid,actor=i,source_label_digest=q['digest'],**result));counts['matched']+=1
    if not P:raise ValueError('no matched V3 cohort; do not substitute another sample')
    p,q,allowed=np.asarray(P),np.asarray(Q),np.asarray(A,dtype=bool);result=dict(scope='FACTUAL_JOINT_PATH_V3_CONDITIONAL_COMPATIBILITY_NOT_FULL_REA',counts=dict(counts),scenes=len({x['scene'] for x in reviews}),base_sha256=file_sha(w),adapter_sha256=adapter_hash,v3_checkpoint_sha256=file_sha(a.v3_weights),v3_label_sha256=sha,checkpoint_training_source=checkpoint.source,representative_path_distribution=distribution_review(p,allowed),mixed_gru_condition_distribution=distribution_review(q,allowed),paired_brier_delta_gru_vs_atoms=paired_brier_delta_bounds(q,p,allowed),formal_sc=False,training_allowed=False,online_allowed=False)
    (a.output/'rows.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in reviews));(a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for name in ('cache','original-cache','run','labels','summary','v3-weights','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--adapter-run',type=Path);p.add_argument('--adapter-kind',choices=('history_adapter','geometry_joint','geometry_joint_response'),default='geometry_joint_response');p.add_argument('--adapter-seed',type=int,default=7);p.add_argument('--limit',type=int,default=100);a=p.parse_args();run(a)
