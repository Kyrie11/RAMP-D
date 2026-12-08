#!/usr/bin/env python3
"""One exact-record-disjoint official development roster for all frozen models.
No training cache is produced, no fitting or checkpoint selection is performed.
"""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
from rampd_core.datasets.split_manifest import (_shards,decode,stream_records,validate_manifest,validate_external_evaluation,canonical_digest)
from rampd_core.record_adapters import _iter_tfrecord
from rampd_core.datasets.factual_dataset import cache_metadata,file_sha
from rampd_core.datasets.feature_contract import build_features


def common_roster(manifests,limit,max_shards,*,reader=_iter_tfrecord,decoder=decode,shards=_shards):
    if not manifests or type(limit)!=int or limit<1 or type(max_shards)!=int or max_shards<1:raise ValueError('common roster configuration')
    for m in manifests:validate_manifest(m)
    root=Path(manifests[0]['root']).resolve()
    if any(Path(m['root']).resolve()!=root for m in manifests):raise ValueError('different scenario roots')
    prior=[r for m in manifests for r in m['records']+m.get('excluded_validation_records',[])]
    ids={r['scenario_id'] for r in prior};hs={r['record_sha256'] for r in prior};loc={}
    for r in prior:
        k=(r['shard'],r['record_index']);old=loc.get(k)
        if old is not None and (old['scenario_id'],old['record_sha256'])!=(r['scenario_id'],r['record_sha256']):raise ValueError('conflicting prior identity at same location')
        loc[k]=r
    # Existing manifest contract requires both splits. One existing training row
    # is only a schema sentinel; it is never streamed or output as a feature.
    sentinel=next(r for r in manifests[0]['records'] if r['split']=='training')
    rows=[dict(sentinel)];files=shards(root,'validation');k=min(max_shards,limit,len(files));files=[files[i*(len(files)-1)//(k-1)] for i in range(k)] if k>1 else files[:1];remaining=limit
    for j,path in enumerate(files):
        if not remaining:break
        quota=(remaining+len(files)-j-1)//(len(files)-j);added=0;rel=path.relative_to(root).as_posix()
        for index,raw in enumerate(reader(path)):
            s=decoder(raw);h=hashlib.sha256(raw).hexdigest();old=loc.get((rel,index))
            if old is not None:
                if (s.scenario_id,h)!=(old['scenario_id'],old['record_sha256']):raise ValueError('prior record changed')
                continue
            if s.scenario_id in ids or h in hs:continue
            r=dict(split='validation',scenario_id=s.scenario_id,record_sha256=h,shard=rel,record_index=index);rows.append(r);ids.add(s.scenario_id);hs.add(h);remaining-=1;added+=1
            if added==quota:break
    if remaining:raise ValueError(f'common validation missing {remaining} records')
    out=dict(schema=manifests[0]['schema'],scope=manifests[0]['scope'],root=str(root),records=rows,excluded=['training_20s','testing','tf_example'],evaluation_only=True,training_sentinel_not_streamed=True,excluded_manifest_digests=[canonical_digest(m) for m in manifests]);validate_manifest(out)
    for m in manifests:validate_external_evaluation(m,out)
    return out


def run(caches,runs,extra_manifests,out,limit,max_shards):
    import torch
    from probe_prediction_resource_planner import load_factual_only
    from rampd_core.datasets.collate import collate
    from rampd_core.learning.masked_losses import metric_sums,joint_nll,mode_diagnostics,weak_motion_targets
    torch.set_num_threads(1)
    if len(caches)!=len(runs) or not caches:raise ValueError('one original cache per checkpoint')
    memo={c:cache_metadata(c) for c in dict.fromkeys(caches)};originals=[memo[c] for c in caches];settings=originals[0][1]['settings']
    if any(s['settings']!=settings for _,s,_ in originals):raise ValueError('feature contracts differ: do not silently compare different input tensors')
    models=[];bindings=[]
    for c,r,(m,s,_) in zip(caches,runs,originals):
        rr=json.loads((r/'training_report.json').read_text());model,b=load_factual_only(r)
        if rr['cache_manifest_sha256']!=canonical_digest(m) or rr['cache_summary_sha256']!=file_sha(c/'summary.json'):raise ValueError('training cache binding')
        models.append(model);bindings.append(b)
    manifests=[m for m,_,_ in originals]+[json.loads(p.read_text()) for p in extra_manifests]
    roster=common_roster(manifests,limit,max_shards);out.mkdir(parents=True,exist_ok=False);(out/'manifest.json').write_text(json.dumps(roster,indent=2));ids={r['scenario_id'] for r in roster['records'] if r['split']=='validation'};rejected=[];seen=set();records=[];event_votes=[[[],[]] for _ in models]
    def reject(r):seen.add(r['scenario_id']);rejected.append(r)
    with torch.no_grad(),(out/'per_scene.jsonl').open('w') as f:
        for record in stream_records(roster,selected_ids=ids,on_geometry_reject=reject):
            sid=record['scene']['manifest']['scenario_id'];seen.add(sid)
            try:row=build_features(record,**settings)
            except ValueError as exc:rejected.append(dict(scenario_id=sid,reason=str(exc)));continue
            b=collate([row]);v=b['valid'];y=b['target'];i=b['inputs'];res=[]
            if not v.any():rejected.append(dict(scenario_id=sid,reason='NO_VALID_TARGET'));continue
            for j,model in enumerate(models):
                p=model(i,b['candidate']);s=metric_sums(p,y,v,b['cv']);n=s['knots'];a=s['actors'];d=mode_diagnostics(p,y,v,family='radial_laplace')[0]
                if y.shape[-2]>=6:
                    labs,mask=weak_motion_targets(i,y,v);pred_valid=i['actor_mask'][...,None].expand_as(v).clone();pred_valid[:,0]=False
                    votes=torch.stack([weak_motion_targets(i,mode,pred_valid)[0].float() for mode in p['xy'].unbind(1)],1);prob=(votes*p['logits'].softmax(-1)[:,:,None,None]).sum(1)
                    for k in range(2):
                        sel=mask[...,k];event_votes[j][k].extend(zip(prob[...,k][sel].tolist(),labs[...,k][sel].tolist()))
                res.append(dict(knots=n,actors=a,top1_ADE_m=s['top1_sum']/n,cv_ADE_m=s['cv_sum']/n,minADE_m=s['joint_min_sum']/n,FDE_m=s['top1_fde_sum']/a,radial_NLL=float(joint_nll(p,y,v,family='radial_laplace')),mode=d))
            rec=dict(scenario_id=sid,models=res);records.append(rec);f.write(json.dumps(rec,allow_nan=False)+'\n')
    if seen!=ids or not records:raise ValueError('evaluation roster coverage')
    def average(j,key,weighted=True):
        w=[r['models'][j]['knots'] if weighted else 1 for r in records];return sum(v*r['models'][j][key] for v,r in zip(w,records))/sum(w)
    def event_report(rows):
        if not rows:return dict(n=0,positives=0,AP=None,recall_at_half=None)
        q=torch.tensor([a for a,b in rows]);y=torch.tensor([b for a,b in rows],dtype=torch.bool);n=int(y.sum());order=q.argsort(descending=True);p=q[order];yy=y[order].float();end=torch.cat((p[:-1]!=p[1:],torch.ones(1,dtype=torch.bool))).nonzero().flatten();cum=yy.cumsum(0)[end];inc=torch.diff(torch.cat((torch.zeros(1),cum)));return dict(n=len(rows),positives=n,AP=float((cum/(end+1)*inc).sum()/n) if n else None,recall_at_half=float(((q>=.5)&y).sum()/n) if n else None)
    report=dict(scope='COMMON_FROZEN_LOGGED_EGO_QUERY_EXACT_RECORD_DISJOINT_NOT_GEOGRAPHIC_OR_CAUSAL',requested=len(ids),accepted=len(records),rejected=rejected,feature_settings=settings,model_bindings=bindings,results=[dict(run=str(r),**{k:average(j,k) for k in ('top1_ADE_m','cv_ADE_m','minADE_m','radial_NLL')},FDE_m=sum(z['models'][j]['FDE_m']*z['models'][j]['actors'] for z in records)/sum(z['models'][j]['actors'] for z in records),scene_macro_ADE_m=average(j,'top1_ADE_m',False),mean_mode_gap_m=sum(z['models'][j]['mode']['top1_oracle_ADE_gap_m'] for z in records)/len(records),weak_motion_mode_votes={k:event_report(event_votes[j][i]) for i,k in enumerate(('start','deceleration'))},wins_vs_first=sum(z['models'][j]['top1_ADE_m']<z['models'][0]['top1_ADE_m'] for z in records)) for j,r in enumerate(runs)],optimization_steps=0,training_allowed=False,formal_sc=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));print({k:v for k,v in report.items() if k!='rejected'});return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original-cache',type=Path,action='append',required=True);p.add_argument('--run',type=Path,action='append',required=True);p.add_argument('--exclude-manifest',type=Path,action='append',default=[]);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=300);p.add_argument('--max-shards',type=int,default=40);a=p.parse_args();run(a.original_cache,a.run,a.exclude_manifest,a.output,a.limit,a.max_shards)
