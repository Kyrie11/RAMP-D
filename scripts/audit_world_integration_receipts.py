#!/usr/bin/env python3
"""Read-only audit of Phase7C server receipts, no raw cache or simulator access."""
import argparse,json,hashlib,sys,statistics,math
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.a65_carla_conformance import audit_brake_conformance
from rampd_core.a62_carla_readiness import inspect_readiness_log
from rampd_core.datasets.split_manifest import canonical_digest

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]

def audit(root,out):
    training={};reference=None;binding=None;count=0
    for name in ('9_legacy_additive','9_delayed_replacement'):
        s=load(root/name/'summary.json');b=s['base_binding'];binding=b if binding is None else binding
        if b!=binding:raise ValueError('different base binding')
        result={}
        for kind in ('local_history','local_geometry','local_response'):
            rr=[r for r in s['results'] if r['kind']==kind]
            if sorted(x['seed'] for x in rr)!=[7,17,27]:raise ValueError('training roster')
            for r in rr:
                p=root/name/f"{kind}_{r['seed']}.pt"
                if sha(p)!=r['checkpoint_sha256']:raise ValueError('checkpoint hash')
                state=torch.load(p,weights_only=True,map_location='cpu');base={k:v for k,v in state.items() if k.startswith('base.')}
                if not base:raise ValueError('embedded base')
                if reference is None:reference=base
                elif set(base)!=set(reference) or any(not torch.equal(base[k],reference[k]) for k in base):raise ValueError('embedded base differs')
                count+=1
            result[kind]=dict(means={k:statistics.mean(r[k] for r in rr) for k in ('ADE','start_ADE','AP','Brier','NLL','mean_nonzero_time_bins')},zero=[r['hard_response']['zero_allowed_mass'] for r in rr],AP_by_seed=[r['AP'] for r in rr],paired_upper=[r['paired']['time'][-1]['upper'] for r in rr])
        training[name]=dict(baseline=s['baseline'],results=result)
    expansion={}
    for name in ('expansion_existing9','expansion_replacement9'):
        rr=rows(root/name/'rows.jsonl');summary=load(root/name/'summary.json');outrows=[]
        for s in summary['summary']:
            r=[x for x in rr if x['kind']==s['kind'] and x['budget']==s['budget']];m=[x['represented_mass'] for x in r]
            if len(r)!=s['scenes'] or len({x['scene'] for x in r})!=len(r) or not all(0<=x['represented_mass']<=1+1e-8 and math.isclose(x['represented_mass']+x['residual'],1.,abs_tol=1e-8) for x in r):raise ValueError('scene roster or mass')
            for a,k in [('query_covered','post_queries'),('zero_allowed_represented','post_zero')]:
                if sum(x['post'][a] for x in r)!=s[k]:raise ValueError('summary inconsistent')
            if not math.isclose(statistics.mean(m),s['mean_represented_mass'],abs_tol=1e-10):raise ValueError('mass summary inconsistent')
            outrows.append(dict(**s,median_mass=statistics.median(m),min_mass=min(m),under_one_percent=sum(v<.01 for v in m),under_ten_percent=sum(v<.1 for v in m),informative_actor_weighted_residual=sum(x['residual']*x['post']['informative'] for x in r)/sum(x['post']['informative'] for x in r),actor_count_min=min(x['actors'] for x in r),actor_count_median=statistics.median(x['actors'] for x in r),actor_count_max=max(x['actors'] for x in r)))
        expansion[name]=outrows
    sumo=load(root/'sumo_resource/summary.json');p=root/'sumo_resource/rows.jsonl';sr=rows(p)
    if sha(p)!=sumo['rows_sha256'] or len(sr)!=sumo['pairs']:raise ValueError('sumo evidence hash')
    for r in sr:
        d=r.pop('digest')
        if canonical_digest(r)!=d:raise ValueError('sumo row digest')
    ready=load(root/'carla_town06_readiness.json');brake=load(root/'carla_town06_brake_smoke.json');site=load(root/'carla_town06_site.json');conformance=audit_brake_conformance(brake);readiness=inspect_readiness_log(ready)
    outdata=dict(scope='SERVER_RECEIPT_AUDIT_NO_RAW_CACHE_RETRAIN',checkpoint_count=count,embedded_base_tensors=len(reference),base_binding=binding,training=training,expansion=expansion,sumo=sumo,carla=dict(map=brake['map'],site_candidates=site['site']['candidates_checked'],eligible=site['site']['eligible_candidates_checked'],projected_usable=site['site']['projected_start_usable_candidates'],readiness=readiness,brake_conformance=conformance),planner=load(root/'planner_finite/summary.json'),formal_sc=False,training_allowed=False,online_allowed=False)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(outdata,f,indent=2,allow_nan=False)
    print('checkpoint_count',count,'base tensors',len(reference),'CARLA',conformance['reasons']);return outdata
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.source,a.output)
