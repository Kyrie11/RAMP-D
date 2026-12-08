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


# These defaults are the current build_features contract, not training hyperparameters.
FEATURE_DEFAULTS = dict(horizon=10, history_steps=11, max_agents=128,
                        max_map=256, radius=100., closest_map_crop=False)


def normalize_settings(raw):
    if not isinstance(raw, dict) or set(raw) - FEATURE_DEFAULTS.keys():
        raise ValueError(f'unknown feature settings: {raw!r}')
    # Cache schema v1 always records these four values; do not guess missing ones.
    required = {'horizon', 'history_steps', 'max_agents', 'max_map'}
    if not required <= raw.keys():
        raise ValueError(f'missing feature settings: {sorted(required - raw.keys())}')
    s = dict(FEATURE_DEFAULTS, **raw)
    if any(type(s[k]) is not int or s[k] < 1 for k in required):
        raise ValueError(f'invalid feature limits: {s!r}')
    import math
    if type(s['radius']) not in (int, float) or not math.isfinite(s['radius']) or s['radius'] <= 0 or type(s['closest_map_crop']) is not bool:
        raise ValueError(f'invalid feature settings: {s!r}')
    return s


def feature_plan(raw_settings, policy):
    if not raw_settings or policy not in ('strict', 'shared-map-ablation'):
        raise ValueError('feature policy')
    originals = [normalize_settings(s) for s in raw_settings]
    differences = {k: [s[k] for s in originals] for k in FEATURE_DEFAULTS
                   if any(s[k] != originals[0][k] for s in originals)}
    if differences and (policy == 'strict' or set(differences) != {'closest_map_crop'}):
        raise ValueError('feature contracts differ: ' + json.dumps(differences, sort_keys=True)
                         + '; shared-map-ablation permits only closest_map_crop differences')
    if policy == 'strict':
        return originals, {'shared': originals[0]}, 'shared', differences
    return originals, {'shared_closest': dict(originals[0], closest_map_crop=True),
                       'shared_midpoint': dict(originals[0], closest_map_crop=False)}, 'shared_closest', differences


def matched_batches(record, policies):
    """Build all requested input variants before any inference. Reject as a pair."""
    import torch
    from rampd_core.datasets.collate import collate
    batches = {}; reference = None; ref_row = None
    for name, settings in policies.items():
        try:
            row = build_features(record, **settings)
        except ValueError as exc:
            return None, dict(policy=name, reason=str(exc))
        b = collate([row])
        if not b['valid'].any():
            return None, dict(policy=name, reason='NO_VALID_TARGET')
        if reference is not None:
            # Only map tensors may differ. Check identity, targets, CV, query and history.
            if any(row[k] != ref_row[k] for k in ('scenario_id','source_digest','actor_ids','ego_id','frame','targets')) or any(not torch.equal(b[k], reference[k]) for k in ('target','valid','cv','candidate')) or any(not torch.equal(b['inputs'][k], reference['inputs'][k]) for k in ('history','category','actor_mask','dt')):
                raise ValueError('paired evaluation non-map tensors or actor identities differ')
        else:
            reference, ref_row = b, row
        batches[name] = b
    return batches, None


def run(caches,runs,extra_manifests,out,limit,max_shards,feature_policy='strict'):
    import torch
    from rampd_core.learning.factual_checkpoint import load_factual_only
    from rampd_core.learning.masked_losses import metric_sums,joint_nll,mode_diagnostics,weak_motion_targets
    torch.set_num_threads(1)
    if len(caches)!=len(runs) or not caches:raise ValueError('one original cache per checkpoint')
    memo={c:cache_metadata(c) for c in dict.fromkeys(caches)};originals=[memo[c] for c in caches]
    raw_settings=[s['settings'] for _,s,_ in originals]
    original_settings, policies, primary, differences = feature_plan(raw_settings, feature_policy)
    models=[];bindings=[]
    for c,r,(m,s,_) in zip(caches,runs,originals):
        rr=json.loads((r/'training_report.json').read_text())
        if rr['cache_manifest_sha256']!=canonical_digest(m) or rr['cache_summary_sha256']!=file_sha(c/'summary.json'):raise ValueError('training cache binding')
        model,b=load_factual_only(r)
        models.append(model);bindings.append(b)
    manifests=[m for m,_,_ in originals]+[json.loads(p.read_text()) for p in extra_manifests]
    roster=common_roster(manifests,limit,max_shards);out.mkdir(parents=True,exist_ok=False);(out/'manifest.json').write_text(json.dumps(roster,indent=2));ids={r['scenario_id'] for r in roster['records'] if r['split']=='validation'};rejected=[];seen=set();records=[]
    event_votes={name:[[[],[]] for _ in models] for name in policies}
    def mark(sid):
        if sid not in ids or sid in seen:raise ValueError('duplicate or unexpected evaluation identity')
        seen.add(sid)
    def reject(r):mark(r['scenario_id']);rejected.append(r)
    with torch.no_grad(),(out/'per_scene.jsonl').open('w') as f:
        for record in stream_records(roster,selected_ids=ids,on_geometry_reject=reject):
            sid=record['scene']['manifest']['scenario_id'];mark(sid)
            batches,error=matched_batches(record,policies)
            if error is not None:rejected.append(dict(scenario_id=sid,**error));continue
            all_results={}
            for name,b in batches.items():
                v=b['valid'];y=b['target'];i=b['inputs'];res=[]
                for j,model in enumerate(models):
                    p=model(i,b['candidate']);s=metric_sums(p,y,v,b['cv']);n=s['knots'];a=s['actors'];d=mode_diagnostics(p,y,v,family='radial_laplace')[0]
                    if y.shape[-2]>=6:
                        labs,mask=weak_motion_targets(i,y,v);pred_valid=i['actor_mask'][...,None].expand_as(v).clone();pred_valid[:,0]=False
                        votes=torch.stack([weak_motion_targets(i,mode,pred_valid)[0].float() for mode in p['xy'].unbind(1)],1);prob=(votes*p['logits'].softmax(-1)[:,:,None,None]).sum(1)
                        for k in range(2):
                            sel=mask[...,k];event_votes[name][j][k].extend(zip(prob[...,k][sel].tolist(),labs[...,k][sel].tolist()))
                    res.append(dict(knots=n,actors=a,top1_ADE_m=s['top1_sum']/n,cv_ADE_m=s['cv_sum']/n,minADE_m=s['joint_min_sum']/n,FDE_m=s['top1_fde_sum']/a,radial_NLL=float(joint_nll(p,y,v,family='radial_laplace')),mode=d))
                all_results[name]=res
            rec=dict(scenario_id=sid,models=all_results[primary],models_by_policy=all_results);records.append(rec);f.write(json.dumps(rec,allow_nan=False)+'\n')
    if seen!=ids or not records:raise ValueError('evaluation roster coverage')
    def event_report(rows):
        if not rows:return dict(n=0,positives=0,AP=None,recall_at_half=None,brier=None,precision_at_half=None)
        q=torch.tensor([a for a,b in rows]);y=torch.tensor([b for a,b in rows],dtype=torch.bool);n=int(y.sum());order=q.argsort(descending=True);p=q[order];yy=y[order].float();end=torch.cat((p[:-1]!=p[1:],torch.ones(1,dtype=torch.bool))).nonzero().flatten();cum=yy.cumsum(0)[end];inc=torch.diff(torch.cat((torch.zeros(1),cum)));pred=q>=.5;tp=int((pred&y).sum());np=int(pred.sum());return dict(n=len(rows),positives=n,AP=float((cum/(end+1)*inc).sum()/n) if n else None,recall_at_half=tp/n if n else None,brier=float((q-y.float()).square().mean()),precision_at_half=tp/np if np else None,scope='MODE_MEAN_INDICATOR_VOTE_NOT_FULL_DENSITY_EVENT_PROBABILITY')
    def summarize(names):
        # names[j] specifies the input policy used by model j on every accepted scene.
        rows=[[r['models_by_policy'][name][j] for r in records] for j,name in enumerate(names)]
        results=[]
        for j,(r,name,z) in enumerate(zip(runs,names,rows)):
            knots=sum(x['knots'] for x in z);actors=sum(x['actors'] for x in z)
            results.append(dict(run=str(r),feature_policy=name,valid_knots=knots,valid_actors=actors,**{k:sum(x[k]*x['knots'] for x in z)/knots for k in ('top1_ADE_m','cv_ADE_m','minADE_m','radial_NLL')},FDE_m=sum(x['FDE_m']*x['actors'] for x in z)/actors,scene_macro_ADE_m=sum(x['top1_ADE_m'] for x in z)/len(z),mean_mode_gap_m=sum(x['mode']['top1_oracle_ADE_gap_m'] for x in z)/len(z),weak_motion_mode_votes={k:event_report(event_votes[name][j][i]) for i,k in enumerate(('start','deceleration'))},wins_vs_first=sum(x['top1_ADE_m']<y['top1_ADE_m'] for x,y in zip(z,rows[0]))))
        return results
    results_by_policy={name:summarize([name]*len(models)) for name in policies}
    native_names=[next(name for name,s in policies.items() if s==original) for original in original_settings]
    report=dict(scope='COMMON_FROZEN_LOGGED_EGO_QUERY_EXACT_RECORD_DISJOINT_NOT_GEOGRAPHIC_OR_CAUSAL',requested=len(ids),accepted=len(records),rejected=rejected,feature_settings=policies[primary],feature_policy=feature_policy,primary_policy=primary,feature_settings_differences=differences,original_cache_settings=raw_settings,normalized_original_cache_settings=original_settings,feature_settings_by_policy=policies,original_cache_bindings=[dict(cache=str(c),manifest_sha256=canonical_digest(m),summary_sha256=file_sha(c/'summary.json'),strict_geometry_admission=s.get('strict_geometry_admission')) for c,(m,s,_) in zip(caches,originals)],model_bindings=bindings,results=results_by_policy[primary],results_by_policy=results_by_policy,native_contract_results=summarize(native_names),native_contract_comparison_scope='SAME_TARGETS_DIFFERENT_TRAINING_NATIVE_MAP_INPUTS_POSSIBLE_NOT_DATA_SCALE_CAUSAL',paired_admission=True,manifest_sha256=canonical_digest(roster),accepted_ids_sha256=canonical_digest(sorted(r['scenario_id'] for r in records)),optimization_steps=0,training_allowed=False,formal_sc=False,physical_authorization=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));print({k:v for k,v in report.items() if k!='rejected'});return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original-cache',type=Path,action='append',required=True);p.add_argument('--run',type=Path,action='append',required=True);p.add_argument('--exclude-manifest',type=Path,action='append',default=[]);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=300);p.add_argument('--max-shards',type=int,default=40);p.add_argument('--feature-policy',choices=('strict','shared-map-ablation'),default='strict',help='strict identical normalized settings; shared-map-ablation explicitly evaluates both crop contracts for all models on one matched roster');a=p.parse_args();run(a.original_cache,a.run,a.exclude_manifest,a.output,a.limit,a.max_shards,a.feature_policy)
