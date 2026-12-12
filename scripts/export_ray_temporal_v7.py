#!/usr/bin/env python3
"""Combine original + adjacent-lane captures via strict existing replay.
Exact sampled SEMANTIC return and partial ordinary-proposal evidence only.
Never grants detection/awareness labels or real observation guarantees.
"""
import argparse,json,sys,math
from pathlib import Path
from collections import Counter,defaultdict
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from produce_dynamic_ray_coverage import verify_roster,verify_capture,sha
from produce_ray_lane_supplement_v6 import plan
from export_ray_proposals_v6 import proposal_evidence
from audit_existing_ray_coverage import write_observation_references
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.resource_partial_labels import transition_support

def first_support(bits):
    if not bits or any(b is not None and type(b) is not bool for b in bits):raise ValueError('sampled evidence')
    # Index zero IS the first measured frame. Tail index len(bits) = no hit
    # within observed window, not never; only compatible completions count.
    result=[]
    for i,b in enumerate(bits):
        if b is not False:result.append(i)
        if b is True:break
    else:result.append(len(bits))
    return result

def episode(times,hits,proposals):
    if len(times)!=len(hits) or len(times)!=len(proposals) or len(times)<2 or any(not math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])) or any(type(n) is not int or n<0 for n in hits):raise ValueError('episode clock/count')
    if any(p is not None and p is not True or p is True and n==0 for p,n in zip(proposals,hits)):raise ValueError('proposal scope')
    bits=[n>0 for n in hits];H=len(bits);first=first_support(bits);last=next((i for i in range(H-1,-1,-1) if bits[i]),None)
    return dict(sample_times_s=times,relative_times_s=[t-times[0] for t in times],semantic_hit_counts=hits,semantic_return_present=bits,first_sampled_return_index=first[0] if first[0]<H else None,last_sampled_return_index=last,first_return_allowed_mask=[i in first for i in range(H+1)],proposal_association_positive=proposals,first_compatible_proposal_allowed_mask=[i in first_support(proposals) for i in range(H+1)],return_onset_allowed=transition_support(bits,'enter'),return_loss_allowed=transition_support(bits,'release'),transition_count=sum(a!=b for a,b in zip(bits,bits[1:])),first_actual_detection_s=None,last_actual_detection_s=None,awareness=None,guaranteed_separation_s=None,scope='SAMPLED_SEMANTIC_RETURN_AND_PARTIAL_PROPOSAL_NOT_DETECTION')

def run(original,supplement,out):
    original,supplement,out=map(Path,(original,supplement,out));sp=original/'survey.json';survey=json.loads(sp.read_text());roster=json.loads((original/'roster.json').read_text());verify_roster(sp,roster);supp=json.loads((supplement/'roster.json').read_text())
    if supp!=plan(original):raise ValueError('supplement roster binding')
    batches=[(original,roster['cases']),(supplement,supp['cases'])];verified=[];seen=set();counts=Counter();skips=[];road_split={};new_references=[]
    site_roads={s['spawn_index']:s['road_id'] for s in roster['sites']}
    for base,cases in batches:
        ledger=list(map(json.loads,(base/'admission.jsonl').open()))
        if len(ledger)!=len(cases) or any(any(rec.get(k)!=v for k,v in c.items()) for rec,c in zip(ledger,cases)):raise ValueError('admission binding')
        for c,rec in zip(cases,ledger):
            cid=c['case_id'];road=c.get('parent_road_id',site_roads.get(c['spawn_index']));split=c['split']
            if road is None or road_split.setdefault(road,split)!=split:raise ValueError('road split')
            if rec['status']!='C1_REPLAY_PASS':skips.append(dict(case_id=cid,status=rec['status'],split=split));continue
            d=base/cid
            if rec.get('returncode')!=0 or sha(d/'summary.json')!=rec['summary_sha256'] or sha(base/rec['log'])!=rec['log_sha256']:raise ValueError('capture receipt')
            rows,receipt,fam=verify_capture(sp,survey,roster,c,d)
            if fam in seen or fam!=rec['family'] or len(rows)!=rec['frames']:raise ValueError('capture identity')
            seen.add(fam)
            if base==supplement:new_references.append((c,rows,receipt,fam))
            summary=json.loads((d/'summary.json').read_text());by=defaultdict(list);raw={(x['semantic_teacher_measurement']['arm'],x['semantic_teacher_measurement']['step']):x for x in summary['rows']}
            if len(raw)!=len(rows):raise ValueError('raw index')
            for r in rows:
                q=raw[r['arm'],r['step']];z=proposal_evidence(q)
                if r['target_hit_count']!=z['semantic_hit_count'] or r['frame']!=q['public_raw_measurement']['frame']:raise ValueError('row alignment')
                by[r['arm']].append((r,z))
            if set(by)!={'A','AA','B'}:raise ValueError('arm roster')
            for arm,seq in by.items():
                if [r['step'] for r,z in seq]!=list(range(roster['steps'])):raise ValueError('step roster')
                row=dict(split=split,road_group=road,spawn_index=c['spawn_index'],case_id=cid,family=fam,arm=arm,source_path=str(d.resolve()),source_summary_sha256=rec['summary_sha256'],target_row_digests=[r['digest'] for r,z in seq],public_raw_references=[dict(frame=r['frame'],file=f"raw_{r['frame']}.bin",time_s=r['time_s'],sha256=r['raw_sha256'],sensor_transform=r['raw_sensor_transform']) for r,z in seq],**episode([r['time_s'] for r,z in seq],[r['target_hit_count'] for r,z in seq],[z['proposal_association_positive'] for r,z in seq]),training_allowed=False,online_allowed=False,formal_sc=False)
                row['digest']=canonical_digest(row);verified.append(row);counts[split+':episodes']+=1;counts[split+':frames']+=len(seq);counts[split+':transitions']+=row['transition_count'];counts[split+':proposal_positive']+=sum(x is True for x in row['proposal_association_positive'])
            counts[split+':captures']+=1
    if not verified:raise ValueError('no replayed captures')
    out.mkdir(parents=True,exist_ok=False);p=out/'episodes.jsonl';p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in verified));s=dict(scope='COMBINED_STRICT_RAW_REPLAY_SAMPLED_RETURN_AND_PROPOSAL_SUPPORT',counts=dict(counts),road_groups={k:sum(v==k for v in road_split.values()) for k in ('training','validation')},retained_failed_cases=skips,files={p.name:sha(p)},training_allowed=False,online_allowed=False,formal_sc=False);if_new_refs = out/'supplement_observation_references'
    if new_references:
        if_new_refs.mkdir();s['supplement_observation_reference_counts']=write_observation_references(supplement,if_new_refs,new_references)['counts']
    (out/'summary.json').write_text(json.dumps(s,indent=2));return s
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--supplement',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.original,a.supplement,a.output),indent=2))
