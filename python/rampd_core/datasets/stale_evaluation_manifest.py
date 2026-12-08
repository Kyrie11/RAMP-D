"""Exact-identity isolation for offline long-history evaluation.
No change to original training/validation rights. Not log-family isolation.
"""
from pathlib import Path
from .split_manifest import validate_manifest, canonical_digest, replace_validation_manifest


def identity(r):
    return (r['scenario_id'], r['record_sha256'], r['shard'], r['record_index'])


def validation_partition(base, proposed):
    validate_manifest(base); validate_manifest(proposed)
    if Path(base['root']).resolve()!=Path(proposed['root']).resolve():
        raise ValueError('stale and base source root mismatch')
    prior=base['records']+base.get('excluded_validation_records',[])
    idx=[{r['scenario_id']:r for r in prior}, {r['record_sha256']:r for r in prior}, {(r['shard'],r['record_index']):r for r in prior}]
    fresh=[]; overlaps=[]
    for r in proposed['records']:
        if r['split']!='validation':continue
        matches={k: x[key] for k,x,key in zip(('scenario_id','record_sha256','source_location'),idx,(r['scenario_id'],r['record_sha256'],(r['shard'],r['record_index']))) if key in x}
        if matches:overlaps.append({'record':r,'matched_by':matches})
        else:fresh.append(r)
    return fresh,overlaps


def fresh_manifest(base, *, validation_limit, max_shards, exclude_manifests=(), **kwargs):
    """Keep base training roster; union ALL earlier inspected validation records.
    Same location/ID with different bytes is an error, never a new sample.
    """
    validate_manifest(base)
    training=[r for r in base['records'] if r['split']=='training']
    val=[]; indexes=[{}, {}, {}]
    def add(r):
        keys=(r['scenario_id'],r['record_sha256'],(r['shard'],r['record_index']))
        seen=[i[k] for i,k in zip(indexes,keys) if k in i]
        if seen:
            if any(identity(x)!=identity(r) or x['split']!=r['split'] for x in seen):raise ValueError('conflicting historical source identity')
            return
        for i,k in zip(indexes,keys):i[k]=r
        if r['split']=='validation':val.append(r)
    for r in training:add(r)
    for m in (base,*exclude_manifests):
        validate_manifest(m)
        if Path(m['root']).resolve()!=Path(base['root']).resolve():raise ValueError('exclusion source root mismatch')
        for r in m['records']+m.get('excluded_validation_records',[]):
            if r['split']=='validation':add(r)
    # replace_validation_manifest expects a valid manifest with both splits.
    anchor=dict(base,records=training+val,excluded_validation_records=[])
    validate_manifest(anchor)
    out=replace_validation_manifest(anchor,validation_limit=validation_limit,max_shards=max_shards,**kwargs)
    out['stale_evaluation_only']=True
    out['evaluation_only']=True
    out['base_manifest_sha256']=canonical_digest(base)
    out['additional_exclusion_sha256']=[canonical_digest(m) for m in exclude_manifests]
    if validation_partition(base,out)[1]:raise ValueError('fresh roster overlap')
    return out
