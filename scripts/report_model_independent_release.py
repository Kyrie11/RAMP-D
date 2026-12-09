#!/usr/bin/env python3
"""Portable, bounded diagnostic packet for a published model-independent release.
Not a new training authorization. Metadata-only mode never implies data replay.
Full mode hashes ALL registered bytes, streams deterministic stratified samples,
collects projected rejection reasons and representative actual CARLA raw frames.
"""
import argparse, collections, hashlib, json, math, shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha

TOP=('catalog.json','quality.json','links.json','production_config.json')

def require(x,msg):
    if not x: raise ValueError(msg)

def load(p): return json.loads(Path(p).read_text())
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def metadata(root):
    root=Path(root); r=load(root/'release_receipt.json'); c,q,l,conf=[load(root/n) for n in TOP]
    require(r['configured_roster_produced'] is True and set(r['files'])==set(TOP),'not a complete configured release')
    require(all(file_sha(root/n)==r['files'][n] for n in TOP),'release metadata bytes changed')
    require(r['configuration_digest']==canonical_digest(conf) and c['digest']==canonical_digest({k:v for k,v in c.items() if k!='digest'}),'configuration/catalog identity')
    for obj in (r,c,q):require(all(obj[k] is False for k in ('full_joint_training_allowed','physical_authorization','formal_sc')),'unexpected permission')
    require(r['all_model_independent_labels_complete'] is False,'unexpected completeness assertion')
    a={x['kind']:x for x in c['sources']};b={x['kind']:x for x in q['sources']}
    require(len(a)==len(c['sources']) and len(b)==len(q['sources']) and set(a)==set(b),'catalog/quality roster mismatch')
    for k,x in a.items():
        y=b[k]; require(x['path']==y['source_path'] and x['summary_sha256']==y['summary_sha256'] and x['files']==y['files'] and x['permission']==y['permission'] and x['online_allowed'] is False,'catalog/quality entry mismatch: '+k)
    require(not l['raw_factual']['disagreements'] and not any(v for k,v in l['raw_factual']['counts'].items() if k.endswith(':numeric_gt_1mmps')),'cross-view disagreement')
    return r,c,q,l,conf

def strata(kind,name,r):
    sp=r.get('split','unassigned'); mechanism=r.get('mechanism',r.get('profile',''))
    if kind=='projected':
        marks=r['marks']; state='right_censored' if any(x['kind']=='RIGHT_CENSORED' for m in marks for x in m['message_clock_evidence'].values()) else 'other'
        return (sp,r['intervention'],str(len(r['paired_motion_mask'])),state,'complete' if all(m['complete'] for m in marks) else 'terminal')
    if kind=='crossing':return (sp,mechanism or 'perpendicular','effect' if any(any(any(abs(v)>1e-6 for v in x) for x in t) for t in r['paired_non_ego_position_delta_m']) else 'zero')
    if kind=='dynamic_ray':return (str(r['site_family']),r['profile'],r['arm'],'hit' if r['target_hit_count'] else 'zero')
    if kind=='native_components':return (sp,str(r['bank_viability']))
    if kind=='finite' and name=='cells.jsonl':return (sp,str(r['targets']['viability']))
    if kind=='declared' and name=='episodes.jsonl':return (sp,str(r.get('termination','unknown')))
    if kind in ('raw_motion','factual'):
        tags=[]
        for a in r['actors']:
            t=a['targets'] if kind=='raw_motion' else a;x=t.get('first_sampled_displacement');v=t.get('terminal_recorded_speed_change');p=t.get('last_window_path_speed')
            if x is not None:tags.append('unknown' if x['allowed'][0] and any(x['allowed'][1:]) else 'negative' if x['allowed'][0] else 'positive')
            if v is not None and p is not None and v['drop_ge_1mps']!=p['drop_ge_1mps']:tags.append('speed_definition_disagree')
        label='speed_definition_disagree' if 'speed_definition_disagree' in tags else 'positive' if 'positive' in tags else 'unknown' if 'unknown' in tags else 'negative' if 'negative' in tags else 'no_start_target'
        return (sp,str(r.get('cache_admitted','accepted')),label)
    if kind=='geometry':return (sp,str(r.get('target_state','')),str(r.get('kind','')),str(r.get('feature_scope','')))
    if kind=='ray':return (str(r.get('arm','unknown')),)
    return (sp,str(mechanism),str(r.get('cache_admitted','')))

def sample_file(path,kind,n_per=2,seed=7,max_bytes=4_000_000):
    buckets=collections.defaultdict(list); counts=collections.Counter(); total=0
    with Path(path).open('rb') as f:
        for line_no,line in enumerate(f,1):
            r=json.loads(line); key='|'.join(map(str,strata(kind,Path(path).name,r))); counts[key]+=1;total+=1
            score=hashlib.sha256(str(seed).encode()+b':'+line).hexdigest(); b=buckets[key]
            if len(b)<n_per or score<b[-1][0]:
                b.append((score,line_no,line));b.sort(key=lambda x:x[0]);del b[n_per:]
    chosen=sorted((score,k,no,line) for k,b in buckets.items() for score,no,line in b);used=0; selected=[];skipped=0
    for score,k,no,line in chosen:
        if used+len(line)>max_bytes:skipped+=1;continue
        selected.append((k,no,line));used+=len(line)
    return selected,dict(rows=total,strata=dict(counts),selected=len(selected),selected_by_stratum=dict(collections.Counter(k for k,_,_ in selected)),budget_skipped=skipped,selected_bytes=used)

def plots(out,q):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    b={x['kind']:x['coverage'] for x in q['sources']}
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    if 'dynamic_ray' in b:
        c=b['dynamic_ray']['counts'];x=['A','AA','B'];ax[0,0].bar(x,[c.get(k+':hit_positive',0) for k in x],label='Positive return');ax[0,0].bar(x,[c.get(k+':zero_returns',0) for k in x],bottom=[c.get(k+':hit_positive',0) for k in x],label='Zero return (not negative detection)');ax[0,0].set_title('Dynamic CARLA: recorded returns');ax[0,0].legend(fontsize=8)
    if 'crossing' in b:
        d=b['crossing']['details']; ax[0,1].bar([str(x['seed'])+'\n'+x['mechanism'] for x in d],[max(x['max_delta_m']) for x in d]);ax[0,1].set_ylabel('Max non-ego paired displacement (m)');ax[0,1].set_title('SUMO: zero effects retained');ax[0,1].tick_params(axis='x',labelsize=8)
    if 'projected' in b:
        c=b['projected']['coverage'];ax[1,0].bar(['Normal end','Final-tick stop','Truncated'],[c['complete_arms'],c['terminal_noncompletion_at_horizon'],c['truncated_sample_grid_arms']]);ax[1,0].set_title('Projected: unique declared runs');ax[1,0].tick_params(axis='x',labelsize=8)
    if 'native_components' in b:
        c=b['native_components']['components'];ax[1,1].barh(list(c),[v['unique'] for v in c.values()]);ax[1,1].set_xlabel('Distinct target values (not independent families)');ax[1,1].set_title('Native margin diversity');ax[1,1].tick_params(axis='y',labelsize=8)
    fig.suptitle('Published server receipt statistics (not new raw replay)');fig.savefig(out/'coverage.png',dpi=150);plt.close(fig)

def plot_sample(out,kind,name,selected):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    if not selected or kind not in ('crossing','sumo','projected','raw_motion','dynamic_ray','finite','mechanisms'):return
    # At most six explicitly identified representative rows per file; not population estimates.
    fig,axs=plt.subplots(min(6,len(selected)),1,figsize=(10,3*min(6,len(selected))),squeeze=False,layout='constrained')
    for ax,(key,no,line) in zip(axs[:,0],selected):
        r=json.loads(line);ax.set_title(f'{kind}: row {no}, {key}',fontsize=9)
        if kind=='crossing':
            p=np.asarray(r['resource_polygon_xy']);ax.plot(*np.vstack([p,p[0]]).T,'k--')
            for a,v in r['arms'].items():
                p=np.asarray(v['center_xy_m']);
                for i in range(p.shape[1]):ax.plot(*p[:,i].T,label=f'{a}:{i}')
            ax.axis('equal');ax.legend(ncol=3,fontsize=7)
        elif kind=='sumo':
            for a,v in r['arms'].items():
                p=np.asarray(v['state_center_m_speed_mps']);ax.plot(np.arange(len(p))*r['dt_s'],p[:,:,0]);ax.set_ylabel('Center progress (m)')
        elif kind=='projected':
            for a,v in zip(r['arm_names'],r['arms']):
                valid=[x for x in v if x is not None];ax.plot([float(__import__('fractions').Fraction(x['t'])) for x in valid],[x['state'][0][0] for x in valid],label=a)
            ax.legend();ax.set_ylabel('First actor progress (m)')
        elif kind=='raw_motion':
            t=np.asarray(r['actual_times_s']);t=t-t[0]; actors=r['actors']; a=next((x for x in actors if x['targets']['first_sampled_displacement'] is not None and not x['targets']['first_sampled_displacement']['allowed'][0]),next((x for x in actors if x['targets']['first_sampled_displacement'] is not None),actors[0] if actors else None))
            if a is not None:
                v=np.asarray([x if x is not None else [np.nan]*4 for x in a['state_xy_vxy']]);ax.plot(t,np.linalg.norm(v[:,:2]-v[0,:2],axis=1),label='displacement');ax.axhline(.5,linestyle='--',label='0.5 m threshold');ax.set_title(f'{key} / {r["scenario_id"]} / actor {a["actor_id"]}',fontsize=8);ax.legend();ax.set_ylabel('Displacement (m)')
        elif kind=='dynamic_ray':
            ax.bar(['target returns','raw points'],[r['target_hit_count'],r['raw_point_count']]);ax.set_yscale('symlog');ax.set_ylabel('Counts')
        elif kind=='mechanisms':
            for a in r['arms']:
                p=np.asarray([x['next_progress'] for x in a['steps']]);ax.plot(np.arange(1,len(p)+1)*r['dt_s'],p)
            ax.set_ylabel('Declared progress (m)')
        elif kind=='finite' and name=='cells.jsonl':
            for i,(k,v) in enumerate(r['targets']['common_option_start_intervals_s'].items()):
                if v is not None:
                    lo,hi=map(lambda x:float(__import__('fractions').Fraction(x)),v);ax.plot([lo,hi],[i,i],marker='|',linewidth=4,label=k)
            ax.legend(loc='best') if ax.lines else ax.text(.1,.5,'No common start interval',transform=ax.transAxes);ax.set_xlabel('Exact declared time (s)')
        else:
            # Raw source row schema and all masks are in the companion JSONL.
            ax.axis('off');ax.text(.02,.5,f"Scenario {r.get('scenario_id','')}\nActors: {len(r.get('actors',[]))}\nSee sampled row for actual positions and masks",transform=ax.transAxes)
    fig.savefig(out/(kind+'_'+name.replace('.jsonl','')+'.png'),dpi=120);plt.close(fig)

def plot_capture_subset(out,selected):
    import numpy as np
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,3,figsize=(12,10),layout='constrained')
    by={(x['semantic_teacher_measurement']['arm'],x['semantic_teacher_measurement']['step']):x for x in selected};steps=sorted({k[1] for k in by})
    for i,arm in enumerate(('A','AA','B')):
        for j,step in enumerate(steps[:3]):
            x=by[arm,step];m=x['semantic_teacher_measurement'];raw=x['public_raw_measurement'];p=np.frombuffer((out/raw['file']).read_bytes(),dtype='<f4').reshape(-1,4);sem=np.frombuffer((out/m['file']).read_bytes(),dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('cos','<f4'),('id','<u4'),('tag','<u4')]));a=axs[i,j];a.scatter(p[:,0],p[:,1],s=1,label='ordinary LiDAR');target=sem[sem['id']==x['offline_teacher']['target_id']];a.scatter(target['x'],target['y'],s=12,label='offline semantic returns');a.set_title(f'{arm} step {step}: {len(target)} returns');a.set_aspect('equal');a.set_xlim(-5,30);a.set_ylim(-12,12)
    axs[0,0].legend(fontsize=7);fig.suptitle('Sampled sensor-frame XY; semantic IDs offline only');fig.savefig(out/'raw_points_and_semantic_returns.png',dpi=120);plt.close(fig)

def projected_effect_distribution(path):
    import numpy as np
    groups=collections.defaultdict(lambda:dict(maxima=[],means=[],families=set(),zero=0,valid=0,unknown=0,empty=0))
    for line in Path(path).open():
        r=json.loads(line);key='|'.join((r['split'],r['intervention'],str(len(r['paired_motion_mask']))));g=groups[key];g['families'].add(r['family_id']);g['unknown']+=sum(not x for x in r['paired_motion_mask']);g['valid']+=sum(r['paired_motion_mask']);a=[abs(v) for x,m in zip(r['paired_position_delta_m'],r['paired_motion_mask']) if m for v in x]
        if not a:g['empty']+=1;continue
        g['maxima'].append(max(a));g['means'].append(sum(a)/len(a));g['zero']+=max(a)<=1e-6
    return {k:dict(rows=len(g['maxima'])+g['empty'],independent_families=len(g['families']),valid_comparison_ticks=g['valid'],unknown_comparison_ticks=g['unknown'],zero_effect_rows_at_1um=g['zero'],no_comparable_rows=g['empty'],row_max_abs_m_quantiles={str(q):float(np.quantile(g['maxima'],q)) for q in (0,.25,.5,.75,.95,1)} if g['maxima'] else None,row_mean_abs_m_mean=float(np.mean(g['means'])) if g['means'] else None,scope='DECLARED_PROJECTED_EFFECT_NOT_REAL_COUNTERFACTUAL') for k,g in groups.items()}

def run(root,out,metadata_only=False,n_per=2,seed=7,max_file_mib=4,bound_source_root=None):
    root=Path(root);out=Path(out);require(not out.exists() and 1<=n_per<=8 and 1<=max_file_mib<=16,'new output and bounded samples required');r,c,q,l,conf=metadata(root);out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent)); inventory={};factual_ids=set();missing=[];paths={};partial=bound_source_root is not None
    try:
        for n in (*TOP,'release_receipt.json'):shutil.copy2(root/n,tmp/n)
        from rampd_core.learning.supervision_source_policy import inventory as policy_inventory,receipt
        dump(tmp/'supervision_policy.json',dict(sources=policy_inventory(c),factual_only=receipt(c,['factual']),matched_available=receipt(c,['factual','declared']),note='availability only: actual sampler and baseline use not yet verified'))
        plots(tmp,q)
        if not metadata_only:
            for e in c['sources']:
                kind=e['kind'];d=Path(bound_source_root)/kind if partial else Path(e['path'])
                if partial and not d.is_dir():missing.append(kind);continue
                paths[kind]=d;require(d.is_dir(),'source unavailable: '+str(d));require(file_sha(d/'summary.json')==e['summary_sha256'],'summary bytes: '+kind)
                dd=tmp/'sources'/kind;dd.mkdir(parents=True);shutil.copy2(d/'summary.json',dd/'summary.json');inventory[kind]={}
                for name,h in e['files'].items():
                    require(Path(name).name==name and file_sha(d/name)==h,'registered bytes: '+kind+'/'+name)
                    if not name.endswith('.jsonl'):continue
                    sample,info=sample_file(d/name,kind,n_per,seed,max_file_mib*1024*1024);inventory[kind][name]=info
                    with (dd/(name+'.sample')).open('wb') as f:
                        for _,_,line in sample:f.write(line)
                    dump(dd/(name+'.selection.json'),[{'stratum':k,'source_line':no,'sha256':hashlib.sha256(line).hexdigest()} for k,no,line in sample]);plot_sample(dd,kind,name,sample)
                    if kind=='factual':factual_ids.update(json.loads(line)['scenario_id'] for _,_,line in sample)
                    if kind=='geometry' and not partial:
                        source_info=load(d/'summary.json')['sources'];bound=set()
                        with (dd/'resolved_geometry_samples.jsonl').open('x') as f:
                            for _,no,line in sample:
                                ref=json.loads(line);src=source_info[ref['source']];p=Path(src['path'])
                                if p not in bound:require(file_sha(p)==src['sha256'],'geometry underlying bytes');bound.add(p)
                                with p.open('rb') as inp:inp.seek(ref['offset']);raw=inp.read(ref['length'])
                                require(hashlib.sha256(raw).hexdigest()==ref['sha256'],'geometry sample dereference')
                                f.write(json.dumps(dict(index_line=no,reference=ref,source_row=json.loads(raw)),allow_nan=False)+'\n')
            if factual_ids and 'raw_motion' in paths:
                raw_entry=next(e for e in c['sources'] if e['kind']=='raw_motion');found=set()
                with (tmp/'factual_linked_raw_samples.jsonl').open('wb') as f:
                    for line in (paths['raw_motion']/'rows.jsonl').open('rb'):
                        x=json.loads(line)
                        if x['scenario_id'] in factual_ids:found.add(x['scenario_id']);f.write(line)
                require(found==factual_ids,'missing sampled factual/raw link')
            e=next((e for e in c['sources'] if e['kind']=='projected'),None)
            if 'projected' in paths:dump(tmp/'projected_effect_distribution.json',projected_effect_distribution(paths['projected']/'pairs.jsonl'))
            ledger=root/'projected_source'/'summary.json'
            if r['projected_admission_sha256'] and not partial:
                require(file_sha(ledger)==r['projected_admission_sha256'],'projected admission receipt');s=load(ledger);f=ledger.parent/'admission.jsonl';require(file_sha(f)==s['files']['admission.jsonl'],'projected ledger bytes');reasons=collections.Counter();families={}
                for line in f.open():
                    x=json.loads(line);reason=x['reason'];code=sorted({str(v.get('reason','UNKNOWN')) if isinstance(v,dict) else str(v) for v in reason}) if isinstance(reason,list) else reason;reasons[(x['split'],x['status'],json.dumps(code,sort_keys=True))]+=1;families.setdefault(x['scenario_id'],set()).add(x['status'])
                dump(tmp/'projected_admission_reasons.json',dict(attempts=sum(reasons.values()),family_status_patterns=dict(collections.Counter('|'.join(sorted(v)) for v in families.values())),reasons=[dict(split=k[0],status=k[1],reason=json.loads(k[2]),count=v) for k,v in reasons.items()]))
            # Actual raw sensor evidence, bounded to three steps per arm per configured source.
            for i,p in enumerate([] if partial else conf.get('dynamic_sources',[])):
                d=Path(p);s=load(d/'summary.json');dd=tmp/'dynamic_capture_samples'/str(i);dd.mkdir(parents=True);steps={0,len(s['target_distances_m'])//2,len(s['target_distances_m'])-1};selected=[]
                for x in s['rows']:
                    m=x['semantic_teacher_measurement'];raw=x['public_raw_measurement']
                    if m['step'] not in steps:continue
                    for z in (m,raw):
                        name=z['file'];require(Path(name).name==name,'unsafe sensor filename');require(file_sha(d/name)==z.get('sha256',z.get('measurement_sha256')),'sampled sensor byte mismatch');shutil.copy2(d/name,dd/name)
                    selected.append(x)
                dump(dd/'capture_subset.json',dict(source_summary_sha256=file_sha(d/'summary.json'),source_path=str(d),site=s['site'],capture_contract=s.get('capture_contract'),sample_delta_s=s.get('sample_delta_s'),rows=selected,scope='BOUNDED_RAW_MEASUREMENT_SAMPLE_NOT_COMPLETE_CAPTURE'))
                plot_capture_subset(dd,selected)
        result=dict(scope='METADATA_RECEIPT_ONLY' if metadata_only else 'PARTIAL_HASH_BOUND_BYTE_SCAN' if partial else 'REGISTERED_BYTE_SCAN_AND_BOUNDED_SAMPLES_NOT_NEW_SOURCE_REPLAY',metadata_hashes_verified=True,registered_data_bytes_verified=not metadata_only and not partial,verified_source_kinds=sorted(paths),unavailable_source_kinds=missing if not metadata_only else [e['kind'] for e in c['sources']],source_count=len(c['sources']),samples=inventory,full_joint_training_allowed=False,physical_authorization=False,formal_sc=False)
        dump(tmp/'report_receipt.json',result);tmp.rename(out);return result
    except BaseException:shutil.rmtree(tmp,ignore_errors=True);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--metadata-only',action='store_true');p.add_argument('--per-stratum',type=int,default=2);p.add_argument('--seed',type=int,default=7);p.add_argument('--max-file-mib',type=int,default=4);p.add_argument('--bound-source-root',type=Path);a=p.parse_args();print(run(a.root,a.output,a.metadata_only,a.per_stratum,a.seed,a.max_file_mib,a.bound_source_root))
