#!/usr/bin/env python3
"""Atomic production of the configured model-independent evidence roster.
No training or model selection. Explicit scope, source replay and admission ledger.
The release is NOT a claim of coverage of all continuous or real traffic tasks.
"""
import argparse,json,sys,tempfile,shutil
from pathlib import Path
from types import SimpleNamespace
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest

PATHS=('cache','geometry','geometry_raw','recovery_raw','protocol_source','protocol_audit','sumo_train','sumo_dev','ray_source','projected_manifest','certificates')
GAPS=['more independent real turning/merge/interaction families, resource reentry and dynamic-rule response mechanism coverage','dynamic sensor geometry and actual public measurement coverage; no awareness truth','general continuous same-prefix viability/deferral and complete task constraints','independent fixed-budget planner and joint training validation']

def config(path):
    c=json.loads(Path(path).read_text()); required=set(PATHS)|{'crossing_train','crossing_dev','certificate_sha256','projected_mode'}
    allowed=required|{'projected_source','projected_roster_dir','projected_limit_per_split','dynamic_sources','dynamic_raw_only'}
    if not required<=set(c) or set(c)-allowed:raise ValueError('configuration keys mismatch: '+str(sorted(required-set(c)))+' extra '+str(sorted(set(c)-allowed)))
    if c['projected_mode'] not in ('existing','roster','roster_replay'):raise ValueError('projected_mode must be existing, roster or roster_replay')
    if c['projected_mode']=='existing' and not c.get('projected_source'):raise ValueError('existing projected source required')
    if c['projected_mode']=='roster_replay' and not c.get('projected_roster_dir'):raise ValueError('existing roster directory required')
    if c.get('projected_limit_per_split') is not None and (c['projected_mode'] not in ('roster','roster_replay') or type(c['projected_limit_per_split']) is not int or c['projected_limit_per_split']<1):raise ValueError('projected limit requires roster mode')
    for k in ('crossing_train','crossing_dev'):
        if not isinstance(c[k],list) or not c[k] or len(set(c[k]))!=len(c[k]):raise ValueError('explicit unique crossing roster required')
    if set(c['crossing_train'])&set(c['crossing_dev']):raise ValueError('crossing split overlap')
    if 'dynamic_sources' in c and (not isinstance(c['dynamic_sources'],list) or not c['dynamic_sources'] or len(set(c['dynamic_sources']))!=len(c['dynamic_sources'])):raise ValueError('dynamic source roster')
    if type(c.get('dynamic_raw_only',False)) is not bool or (c.get('dynamic_raw_only') and not c.get('dynamic_sources')):raise ValueError('dynamic_raw_only requires explicit dynamic sources')
    return c

def preflight(c):
    paths={k:Path(c[k]) for k in PATHS}; paths.update({k+':'+str(i):Path(v) for k in ('crossing_train','crossing_dev') for i,v in enumerate(c[k])})
    if c['projected_mode']=='existing':paths['projected_source']=Path(c['projected_source'])
    if c['projected_mode']=='roster_replay':
        for n in ('pairs.jsonl','admission.jsonl','summary.json'):paths['projected_roster:'+n]=Path(c['projected_roster_dir'])/n
    paths.update({'dynamic_sources:'+str(i):Path(v) for i,v in enumerate(c.get('dynamic_sources',[]))})
    missing=[k for k,p in paths.items() if not p.exists()];bad=[]
    if 'certificates' not in missing and file_sha(paths['certificates'])!=c['certificate_sha256']:bad.append('certificate_sha256')
    return dict(ready=not missing and not bad,missing=missing,invalid=bad,paths={k:str(p) for k,p in paths.items()},scope='CONFIGURED_SOURCE_PREFLIGHT_NOT_NATIVE_RUNTIME_OR_COVERAGE_PROOF',all_model_independent_labels_complete=False)

def dump(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)

def finalize(stage,out,c,catalog,quality,links):
    expected={e['kind'] for e in catalog['sources']}; actual={x['kind'] for x in quality['sources']}
    if expected!=actual or not expected or any(x['calculation'].startswith('INTEGRITY_ONLY') for x in quality['sources']):raise ValueError('configured source replay incomplete')
    if links['raw_factual']['disagreements'] or any(v for k,v in links['raw_factual']['counts'].items() if k.endswith(':numeric_gt_1mmps')):raise ValueError('cross-view labels disagree')
    def rebase(p):
        try:return str(out/Path(p).relative_to(stage))
        except ValueError:return p
    for e in catalog['sources']:e['path']=rebase(e['path'])
    catalog['digest']=canonical_digest({k:v for k,v in catalog.items() if k!='digest'})
    for x in quality['sources']:x['source_path']=rebase(x['source_path'])
    for n,z in [('catalog.json',catalog),('quality.json',quality)]:
        (stage/n).unlink();dump(stage/n,z)
    ledger=stage/'projected_source'/'summary.json'
    receipt=dict(scope='REPLAYED_CONFIGURED_MODEL_INDEPENDENT_ROSTER_NOT_ALL_PAPER_LABELS',configured_roster_produced=True,all_model_independent_labels_complete=False,unresolved=GAPS,projected_mode=c['projected_mode'],projected_limit_per_split=c.get('projected_limit_per_split'),projected_admission_sha256=file_sha(ledger) if ledger.exists() else None,configuration_digest=canonical_digest(c),files={n:file_sha(stage/n) for n in ('catalog.json','quality.json','links.json','production_config.json')},full_joint_training_allowed=False,physical_authorization=False,formal_sc=False)
    dump(stage/'release_receipt.json',receipt)
    if out.exists():raise FileExistsError(out)
    stage.rename(out);return receipt

def run(c,out, *, keep_failed_stage=False):
    report=preflight(c)
    if not report['ready']:raise ValueError('preflight failed: '+json.dumps(report))
    out=Path(out).resolve()
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent))
    p={k:Path(c[k]).resolve() for k in PATHS};src={}
    def step(k,name,fn,*args,**kwargs):
        print('PRODUCE',k,flush=True);d=stage/name;fn(*args,d,**kwargs);src[k]=d
    try:
        from export_frozen_factual_views import run as factual
        from export_raw_motion_evidence import run as raw
        from rampd_core.datasets.response_four_layer import export as declared
        from export_sumo_transition_views import run as sumo
        from audit_semantic_visibility import audit as ray
        from export_sumo_crossing_views import run as crossing
        from export_finite_task_views import run as finite
        from export_declared_mechanism_views import run as mechanisms
        from export_native_task_components import run as native
        from export_four_layer_projected import run as projected
        from generate_projected_roster import run as projected_roster
        from build_scoped_final_catalog import run as catalog_run
        from audit_scoped_release import run as quality_run,KINDS
        from audit_independent_label_links import run as link_run
        # Fail on sensor geometry or roster admission before expensive WOMD production.
        if c.get('dynamic_sources'):
            from export_dynamic_ray_views import run as dynamic
            step('dynamic_ray','dynamic_ray_views',dynamic,[Path(x).resolve() for x in c['dynamic_sources']],raw_only=c.get('dynamic_raw_only',False))
        if c['projected_mode']=='roster_replay':
            from generate_projected_roster import audit_roster
            audit_roster(p['projected_manifest'],Path(c['projected_roster_dir']),c.get('projected_limit_per_split'))
        # Check native dependency and certificate before expensive WOMD production.
        step('native_components','native_task_components',native,p['certificates'],expected_sha=c['certificate_sha256'])
        step('factual','factual_views',factual,p['cache']);step('raw_motion','raw_motion_evidence',raw,p['cache']);src['geometry']=p['geometry']
        step('declared','declared_response',declared,p['protocol_source'],p['protocol_audit']);step('sumo','sumo_views',sumo,p['sumo_train'],p['sumo_dev']);step('ray','ray_views',ray,p['ray_source'])
        step('crossing','crossing',crossing,[Path(x).resolve() for x in c['crossing_train']],[Path(x).resolve() for x in c['crossing_dev']],retain_footprints=True)
        step('finite','finite_task_views',finite);step('mechanisms','declared_mechanisms',mechanisms)
        if c['projected_mode']=='roster':
            print('PRODUCE projected raw roster',flush=True);projected_roster(p['projected_manifest'],stage/'projected_source',c.get('projected_limit_per_split'));from generate_projected_roster import audit_roster;audit_roster(p['projected_manifest'],stage/'projected_source',c.get('projected_limit_per_split'));ps=stage/'projected_source'/'pairs.jsonl'
        elif c['projected_mode']=='roster_replay':
            # Preserve the admission ledger and exact source; no silent conversion of
            # a bounded pilot into a full roster. Verify copied bytes again.
            from generate_projected_roster import audit_roster
            target=stage/'projected_source';target.mkdir()
            for n in ('pairs.jsonl','admission.jsonl','summary.json'):shutil.copy2(Path(c['projected_roster_dir'])/n,target/n)
            audit_roster(p['projected_manifest'],target,c.get('projected_limit_per_split'));ps=target/'pairs.jsonl'
        else:ps=Path(c['projected_source']).resolve()
        step('projected','projected_views',projected,ps,p['projected_manifest'])
        dump(stage/'production_config.json',c)
        catalog=catalog_run(stage/'catalog.json',**src)
        args={k:None for k in (*KINDS,'task_source','score_receipt')};args.update({k:p[k] for k in ('geometry_raw','recovery_raw','protocol_source','protocol_audit','sumo_train','sumo_dev','ray_source','projected_manifest','certificates')});args.update(catalog=stage/'catalog.json',output=stage/'quality.json',projected_source=ps)
        print('REPLAY all configured sources',flush=True);quality=quality_run(SimpleNamespace(**args));links=link_run(stage,stage/'links.json')
        return finalize(stage,out,c,catalog,quality,links)
    except BaseException as exc:
        if keep_failed_stage:
            # Diagnostic only: never publish or silently resume an incomplete stage.
            try:dump(stage/'FAILED_STAGE.json',dict(error_type=type(exc).__name__,error=str(exc),configured_roster_produced=False,physical_authorization=False,formal_sc=False))
            finally:print('UNPUBLISHED FAILED STAGE:',stage,file=sys.stderr,flush=True)
        else:shutil.rmtree(stage,ignore_errors=True)
        raise

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,required=True);a.add_argument('--output',type=Path);a.add_argument('--check',action='store_true');a.add_argument('--keep-failed-stage',action='store_true');v=a.parse_args();c=config(v.config)
    if v.check:
        r=preflight(c);print(json.dumps(r,indent=2));sys.exit(0 if r['ready'] else 2)
    if v.output is None:a.error('--output required unless --check')
    print(json.dumps(run(c,v.output,keep_failed_stage=v.keep_failed_stage),indent=2))
