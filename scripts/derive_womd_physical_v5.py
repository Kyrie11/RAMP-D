#!/usr/bin/env python3
"""Scale only existing deterministic WOMD label contracts, never new interventions.
Freeze a disjoint extension of the local official shards; one immutable output
per partition, using the original base-cache settings. Model training deferred.
"""
import argparse,hashlib,json,sys,subprocess
from collections import Counter,defaultdict
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.split_manifest import validate_manifest,canonical_digest,_shards,_iter_tfrecord,decode,SPLITS
from rampd_core.datasets.factual_dataset import file_sha,cache_metadata,prepare


def dump(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)


def scan_new(base, *, reader=_iter_tfrecord,decoder=decode):
    validate_manifest(base)
    if base.get('evaluation_only'):raise ValueError('evaluation-only base')
    root=Path(base['root']).resolve();prior=base['records']+base.get('excluded_validation_records',[]);old={(r['shard'],r['record_index']):r for r in prior};ids={r['scenario_id'] for r in prior};hashes={r['record_sha256'] for r in prior};found=set();rows=[];shards=[];totals=Counter()
    for split in SPLITS:
        for path in _shards(root,split):
            rel=path.relative_to(root).as_posix();n=0
            for k,raw in enumerate(reader(path)):
                s=decoder(raw);h=hashlib.sha256(raw).hexdigest();r=dict(split=split,scenario_id=s.scenario_id,shard=rel,record_index=k,record_sha256=h);n+=1;totals[split]+=1;loc=(rel,k)
                if loc in old:
                    if r!=old[loc]:raise ValueError('old record bytes/location changed: '+s.scenario_id)
                    found.add(loc);continue
                if s.scenario_id in ids or h in hashes:raise ValueError('duplicate/cross-split record: '+s.scenario_id)
                ids.add(s.scenario_id);hashes.add(h);rows.append(r)
            shards.append(dict(split=split,path=rel,records=n))
    if found!=set(old):raise ValueError('prior roster records missing from local shards')
    return rows,shards,dict(totals)


def freeze_partitions(base,rows,parts):
    if type(parts) is not int or parts<1:raise ValueError('positive partition count')
    if not rows:raise ValueError('no new local records')
    groups=[[] for _ in range(parts)];shard_split={}
    for split in SPLITS:
        ss=sorted({r['shard'] for r in rows if r['split']==split})
        if len(ss)<parts:raise ValueError('partition count exceeds new-containing shards of '+split)
        shard_split.update({s:i%parts for i,s in enumerate(ss)})
    for r in rows:groups[shard_split[r['shard']]].append(r)
    prior_val=[r for r in base['records'] if r['split']=='validation']+base.get('excluded_validation_records',[])
    result=[]
    for i,rr in enumerate(groups):
        # Keep the original exact-record manifest schema. Scope is still a
        # local roster, not evidence that all official shards were downloaded.
        m=dict(schema=base['schema'],scope=base['scope'],root=base['root'],records=rr,excluded=base.get('excluded',[]),excluded_validation_records=prior_val,overlap_guarantee=base['overlap_guarantee'],base_manifest_sha256=canonical_digest(base),extension_scope='NEW_LOCAL_RECORDS_ONLY_DISJOINT_FROM_BASE',partition=dict(index=i,count=parts))
        validate_manifest(m);validate_extension(base,m);result.append(m)
    return result


def validate_extension(base,m):
    validate_manifest(base);validate_manifest(m)
    if m.get('evaluation_only') or m.get('base_manifest_sha256')!=canonical_digest(base) or Path(m['root']).resolve()!=Path(base['root']).resolve() or m.get('extension_scope')!='NEW_LOCAL_RECORDS_ONLY_DISJOINT_FROM_BASE':raise ValueError('extension ancestry')
    prior=base['records']+base.get('excluded_validation_records',[]);ids={r['scenario_id'] for r in prior};hs={r['record_sha256'] for r in prior};loc={(r['shard'],r['record_index']) for r in prior}
    if any(r['scenario_id'] in ids or r['record_sha256'] in hs or (r['shard'],r['record_index']) in loc for r in m['records']):raise ValueError('extension reuses prior record')
    want=[r for r in base['records'] if r['split']=='validation']+base.get('excluded_validation_records',[])
    if m.get('excluded_validation_records')!=want:raise ValueError('prior validation exclusions changed')


def plan(base_path,out,parts):
    base=json.loads(Path(base_path).read_text());rr,shards,counts=scan_new(base);ms=freeze_partitions(base,rr,parts);out=Path(out);out.mkdir(parents=True,exist_ok=False);files={}
    for m in ms:
        n=f"part_{m['partition']['index']:03d}.json";dump(out/n,m);files[n]=dict(sha256=file_sha(out/n),counts=validate_manifest(m))
    result=dict(scope='ALL_LOCAL_OFFICIAL_TRAIN_VALIDATION_SHARDS_NEW_RECORDS_ONLY_NOT_DOWNLOAD_COMPLETENESS_OR_GLOBAL_LOG_SPLIT',base_manifest_sha256=canonical_digest(base),scanned_records=counts,shards=shards,prior_records_excluded=len(base['records'])+len(base.get('excluded_validation_records',[])),new_records=len(rr),partitions=files,full_joint_training_allowed=False,formal_sc=False);dump(out/'summary.json',result);return result


def validate_resume_cache(out,manifest,settings):
    """Only reuse a completed immutable cache from a failed partition."""
    out=Path(out)
    if not out.is_dir() or not (out/'FAILED.json').is_file() or (out/'summary.json').exists():
        raise ValueError('resume requires failed partition without final summary')
    if {p.name for p in out.iterdir()}!={'cache','FAILED.json'}:
        raise ValueError('resume requires cache + FAILED.json only; archive downstream files separately')
    old,cm,accepted=cache_metadata(out/'cache')
    if canonical_digest(old)!=canonical_digest(manifest) or cm['settings']!=settings or cm.get('strict_geometry_admission') is not True:
        raise ValueError('resume cache manifest/settings mismatch')
    expected={r['scenario_id']:r['split'] for r in manifest['records']}
    rejected={r['scenario_id']:r['split'] for r in cm['rejected']}
    if len(rejected)!=len(cm['rejected']) or set(accepted)&set(rejected) or {**{k:v['split'] for k,v in accepted.items()},**rejected}!=expected:
        raise ValueError('resume cache roster accounting')
    return cm


def derive(base_cache,plan_dir,index,out,*,resume_cache=False):
    base,meta,_=cache_metadata(Path(base_cache));plan_dir=Path(plan_dir);plan=json.loads((plan_dir/'summary.json').read_text());n=f'part_{index:03d}.json';mp=plan_dir/n
    if plan['base_manifest_sha256']!=canonical_digest(base) or file_sha(mp)!=plan['partitions'][n]['sha256']:raise ValueError('partition plan binding')
    m=json.loads(mp.read_text());validate_extension(base,m)
    if m['partition']['index']!=index or validate_manifest(m)!=plan['partitions'][n]['counts']:raise ValueError('partition roster')
    settings=meta['settings']
    if settings['horizon']!=30 or not meta.get('strict_geometry_admission'):raise ValueError('requires original strict 30-knot factual cache contract')
    out=Path(out).resolve()
    if resume_cache:
        cm=validate_resume_cache(out,m,settings)
        (out/'FAILED.json').rename(out/'FAILED.before_v8.json')
    else:out.mkdir(parents=True,exist_ok=False)
    from export_frozen_factual_views import run as factual
    from export_raw_motion_evidence import run as raw
    from recover_mapfree_factual import run as recover
    from build_phase7c_label_index import run as make_index
    from audit_consolidated_index import run as check_index
    from audit_independent_label_links import cross_factual_raw
    from audit_scoped_release import factual_stats
    try:
        if not resume_cache:
            print('Factual cache',flush=True);cm=prepare(m,out/'cache',strict_geometry=True,**settings)
        else:print('Reuse verified factual cache',flush=True)
        print('Raw and accepted factual views',flush=True);factual(out/'cache',out/'factual_views');raw(out/'cache',out/'raw_motion_evidence')
        print('Geometry and queue context',flush=True);subprocess.run([sys.executable,str(Path(__file__).with_name('export_derived_supervision.py')),'--manifest',str(mp.resolve()),'--all-raw','--queue-context','--output',str(out/'geometry')],check=True)
        print('Map-free recovery and reference index',flush=True);recover(out/'geometry',mp,out/'mapfree');make_index(out/'geometry',out/'mapfree',out/'label_index',fit_diagnostic=False)
        geometry=check_index(out/'label_index',out/'geometry',out/'mapfree',fit_diagnostic=False);links,roster=cross_factual_raw(out)
        if links['disagreements'] or any(v for k,v in links['counts'].items() if k.endswith(':numeric_gt_1mmps')) or set(roster)!={r['scenario_id'] for r in m['records']}:raise ValueError('cross-view discrepancy')
        paths=('cache','factual_views','raw_motion_evidence','geometry','mapfree','label_index');result=dict(scope='DETERMINISTIC_WOMD_EXTENSION_PARTITION_EXISTING_CONTRACTS',partition=m['partition'],base_manifest_sha256=canonical_digest(base),manifest_sha256=canonical_digest(m),manifest_file_sha256=file_sha(mp),requested=len(m['records']),accepted=len(cm['accepted']),rejected=len(cm['rejected']),factual=factual_stats(out/'factual_views'),geometry=geometry,links=links,summary_sha256={p:file_sha(out/p/'summary.json') for p in paths},new_projected_interventions=0,full_joint_training_allowed=False,physical_authorization=False,formal_sc=False);dump(out/'summary.json',result);return result
    except BaseException as e:
        dump(out/'FAILED.json',dict(error_type=type(e).__name__,error=str(e),completed=False));raise

def seal(plan_dir,root,out):
    plan_dir,root,out=map(Path,(plan_dir,root,out));p=json.loads((plan_dir/'summary.json').read_text());seen=set();total=Counter();entries=[]
    expected=set(p['partitions']);actual={x.name+'.json' for x in root.glob('part_*') if x.is_dir()}
    if actual!=expected:raise ValueError('missing or unexpected partitions: '+repr(sorted(expected^actual)))
    for n,e in sorted(p['partitions'].items()):
        mp=plan_dir/n;d=root/mp.stem
        if file_sha(mp)!=e['sha256'] or (d/'FAILED.json').exists():raise ValueError('partition binding or failed: '+n)
        m=json.loads(mp.read_text());r=json.loads((d/'summary.json').read_text());ids={x['scenario_id'] for x in m['records']}
        if seen&ids or validate_manifest(m)!=e['counts'] or r['partition']!=m['partition'] or r['manifest_sha256']!=canonical_digest(m) or r['manifest_file_sha256']!=e['sha256'] or r['base_manifest_sha256']!=p['base_manifest_sha256'] or r['requested']!=len(ids) or r['accepted']+r['rejected']!=len(ids):raise ValueError('partition roster mismatch: '+n)
        seen.update(ids);total.update({k:r[k] for k in ('requested','accepted','rejected')})
        for sub,h in r['summary_sha256'].items():
            if file_sha(d/sub/'summary.json')!=h:raise ValueError('partition summary changed')
        # Bind all materialized bytes using each original producer receipt.
        from audit_consolidated_index import run as check_index
        cache_metadata(d/'cache')
        for sub,field in [('factual_views','files'),('geometry','output_sha256')]:
            q=json.loads((d/sub/'summary.json').read_text())
            for name,h in q[field].items():
                fn=name+'.jsonl' if sub=='factual_views' else name
                if file_sha(d/sub/fn)!=h:raise ValueError('partition data bytes changed')
        for sub,fn,field in [('raw_motion_evidence','rows.jsonl','rows_sha256'),('mapfree','mapfree_motion.jsonl','output_sha256')]:
            if file_sha(d/sub/fn)!=json.loads((d/sub/'summary.json').read_text())[field]:raise ValueError('partition data bytes changed')
        g=check_index(d/'label_index',d/'geometry',d/'mapfree',fit_diagnostic=False)
        if canonical_digest(g)!=canonical_digest(r['geometry']):raise ValueError('partition reference replay changed')
        entries.append(dict(partition=mp.stem,summary_sha256=file_sha(d/'summary.json'),manifest_sha256=e['sha256'],requested=len(ids)))
    if len(seen)!=p['new_records'] or total['requested']!=p['new_records']:raise ValueError('extension incomplete')
    result=dict(scope='ALL_FROZEN_LOCAL_EXTENSION_PARTITIONS_ACCOUNTED_NOT_ALL_PAPER_LABELS',plan_sha256=file_sha(plan_dir/'summary.json'),counts=dict(total),partitions=entries,new_projected_interventions=0,full_joint_training_allowed=False,formal_sc=False);dump(out,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True);q=sub.add_parser('plan');q.add_argument('--base-manifest',type=Path,required=True);q.add_argument('--partitions',type=int,required=True);q.add_argument('--output',type=Path,required=True);d=sub.add_parser('derive');d.add_argument('--base-cache',type=Path,required=True);d.add_argument('--plan',type=Path,required=True);d.add_argument('--index',type=int,required=True);d.add_argument('--output',type=Path,required=True);d.add_argument('--resume-cache',action='store_true');z=sub.add_parser('seal');z.add_argument('--plan',type=Path,required=True);z.add_argument('--root',type=Path,required=True);z.add_argument('--output',type=Path,required=True);a=p.parse_args();r=plan(a.base_manifest,a.output,a.partitions) if a.action=='plan' else derive(a.base_cache,a.plan,a.index,a.output,resume_cache=a.resume_cache) if a.action=='derive' else seal(a.plan,a.root,a.output);print(json.dumps(r,indent=2,allow_nan=False))
