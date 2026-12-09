#!/usr/bin/env python3
"""Produce declared rule interventions over an explicit split roster.
Default all frozen requested scenes; optional bounded pilot is labelled as such.
Each geometry/route rejection is recorded, not a supervision negative.
"""
import argparse,json,sys,tempfile,shutil
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.split_manifest import stream_records,validate_manifest,canonical_digest
from rampd_core.datasets.incident_response import from_record,paired,audit_pair
from rampd_core.datasets.incident_scenarios import CLOCK_PROFILES,route_integrity,verify_route_source
from rampd_core.datasets.projected_pair_contract import paired_labels
from rampd_core.datasets.factual_dataset import file_sha
# Short late-receipt view creates a true observation-window censor, not a new independent scene.
PROFILE_ROSTER=tuple((p,60) for p in CLOCK_PROFILES)+(('late_receipt',30),)

def run(manifest,out,limit_per_split=None,**stream_kwargs):
    manifest=Path(manifest);m=json.loads(manifest.read_text());validate_manifest(m)
    if m.get('evaluation_only') or (limit_per_split is not None and limit_per_split<1):raise ValueError('projected roster scope/limit')
    selected={r['scenario_id']:r for s in ('training','validation') for r in [x for x in m['records'] if x['split']==s][:limit_per_split]};out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if not selected or out.exists():raise ValueError('empty roster or output exists')
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent));seen=set();counts=Counter();accepted=0
    try:
        with (tmp/'pairs.jsonl').open('x') as f,(tmp/'admission.jsonl').open('x') as a:
            def receipt(r,profile,h,status,reason=None,spec=None):
                nonlocal accepted
                key=(r['scenario_id'],profile,h)
                if key in seen:raise ValueError('duplicate projected admission')
                seen.add(key);counts[r['split']+':'+profile+':'+str(h)+':'+status]+=1;accepted+=status=='ACCEPTED'
                a.write(json.dumps(dict(scenario_id=r['scenario_id'],source_digest=r['record_sha256'],split=r['split'],profile=profile,horizon_ticks=h,status=status,reason=reason,spec_sha256=spec),allow_nan=False)+'\n')
            def reject_geometry(q):
                for profile,h in PROFILE_ROSTER:receipt(q['record'],profile,h,'REJECTED_GEOMETRY',q['issues'])
            for rec in stream_records(m,selected_ids=set(selected),on_geometry_reject=reject_geometry,**stream_kwargs):
                r=selected[rec['scene']['manifest']['scenario_id']]
                for profile,h in PROFILE_ROSTER:
                    try:
                        spec=from_record(rec,extend_route=True,prepend_route=True,clock_profile=profile,recipient_policy='route_approach_equipped',recipient_probability=.5,recipient_seed=7)
                        geom=route_integrity(spec['lane']);source=verify_route_source(rec,spec['lane'])
                        if not geom['ok'] or geom['approximate_joins'] or not source['ok']:raise ValueError('strict route/source geometry')
                        # Longitudinal projection may collapse two distinct vehicles onto
                        # overlapping intervals. Such a subscene is not admissible.
                        from itertools import combinations
                        if any(abs(a['s']-b['s'])<=(a['length']+b['length'])/2 for a,b in combinations(spec['vehicles'],2)):
                            raise ValueError('overlapping initial projected footprints')
                        spec['source_route_audit']=source;spec['observation_model']=dict(physical_on=spec['closure']['effective_on'],physical_off=spec['closure']['effective_off'],range_m=25.);spec['production_horizon_ticks']=h
                    except ValueError as e:receipt(r,profile,h,'REJECTED_PROJECTED_CONTRACT',str(e));continue
                    # Source geometry/projection rejection is an admission outcome; a
                    # broken simulator trace or exact replay is a producer error, not
                    # an extra negative datum to be silently discarded.
                    pair=paired(spec,steps=h)
                    audited=audit_pair(pair)
                    if not audited['ok']:raise ValueError(f'projected trace replay failed: {r["scenario_id"]} {profile} {h}: {audited["errors"]}')
                    from fractions import Fraction as Q
                    runs=pair['runs']
                    if any(min(Q(runs[a]['frames'][-1]['t']),Q(runs[b]['frames'][-1]['t']))<Q('.4') for a,b in (('A','B'),('CAUTIOUS_A','CAUTIOUS_B'))):
                        receipt(r,profile,h,'REJECTED_PROJECTED_CONTRACT','observed pair ends before shared intervention prefix');continue
                    paired_labels(pair) # exact replay and prefix checks; failures abort publication
                    f.write(json.dumps(pair,allow_nan=False)+'\n');receipt(r,profile,h,'ACCEPTED',spec=pair['spec_sha256'])
        if seen!={(i,p,h) for i in selected for p,h in PROFILE_ROSTER}:raise ValueError('incomplete projected admission ledger')
        if accepted==0:raise ValueError('no accepted projected pair')
        z=dict(scope='FULL_DECLARED_PROJECTED_REQUESTED_ROSTER' if limit_per_split is None else 'BOUNDED_DECLARED_PROJECTED_PILOT',manifest_sha256=canonical_digest(m),profiles=[list(x) for x in PROFILE_ROSTER],requested_scenes=len(selected),attempts=len(seen),accepted=accepted,counts=dict(counts),files={n:file_sha(tmp/n) for n in ('pairs.jsonl','admission.jsonl')},training_allowed=False,online_allowed=False,formal_sc=False);(tmp/'summary.json').write_text(json.dumps(z,indent=2));tmp.rename(out);return z
    except BaseException:shutil.rmtree(tmp);raise
def audit_roster(manifest,out,limit_per_split=None):
    m=json.loads(Path(manifest).read_text());validate_manifest(m);out=Path(out);s=json.loads((out/'summary.json').read_text())
    selected={r['scenario_id']:r for split in ('training','validation') for r in [x for x in m['records'] if x['split']==split][:limit_per_split]};want={(i,p,h) for i in selected for p,h in PROFILE_ROSTER}
    if s['scope']!=('FULL_DECLARED_PROJECTED_REQUESTED_ROSTER' if limit_per_split is None else 'BOUNDED_DECLARED_PROJECTED_PILOT') or any(s[k] is not False for k in ('training_allowed','online_allowed','formal_sc')) or s['manifest_sha256']!=canonical_digest(m) or s['profiles']!=[list(x) for x in PROFILE_ROSTER] or set(s['files'])!={'pairs.jsonl','admission.jsonl'} or any(file_sha(out/n)!=s['files'][n] for n in ('pairs.jsonl','admission.jsonl')):raise ValueError('projected roster receipt binding')
    seen=set();accepted={};counts=Counter()
    with (out/'admission.jsonl').open() as f:
        for line in f:
            r=json.loads(line);k=(r['scenario_id'],r['profile'],r['horizon_ticks']);q=selected.get(k[0]);status=r['status']
            if k not in want or k in seen or q is None or (r['split'],r['source_digest'])!=(q['split'],q['record_sha256']) or status not in ('ACCEPTED','REJECTED_GEOMETRY','REJECTED_PROJECTED_CONTRACT'):raise ValueError('projected admission ledger identity')
            seen.add(k);counts[r['split']+':'+r['profile']+':'+str(r['horizon_ticks'])+':'+status]+=1
            if status=='ACCEPTED':
                if r['reason'] is not None or not r['spec_sha256']:raise ValueError('projected accepted receipt')
                accepted[k]=r['spec_sha256']
            elif not r['reason'] or r['spec_sha256'] is not None:raise ValueError('projected rejection receipt')
    found=set()
    with (out/'pairs.jsonl').open() as f:
        for line in f:
            r=json.loads(line);sp=r['spec'];k=(sp['family_id'],sp['clock_profile'],sp['production_horizon_ticks']);q=selected.get(k[0]);
            if k in found or k not in accepted or r['spec_sha256']!=accepted[k] or r['spec_sha256']!=canonical_digest(sp) or any(v['requested_steps']!=k[2] for v in r['runs'].values()) or (sp['split'],sp['source_digest'])!=(q['split'],q['record_sha256']):raise ValueError('projected pair/ledger mismatch')
            found.add(k)
    if seen!=want or found!=set(accepted) or dict(counts)!=s['counts'] or s['attempts']!=len(want) or s['accepted']!=len(accepted) or s['requested_scenes']!=len(selected):raise ValueError('projected ledger coverage mismatch')
    return dict(attempts=len(want),accepted=len(accepted),counts=dict(counts),training_allowed=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit-per-split',type=int);a=p.parse_args();print(run(a.manifest,a.output,a.limit_per_split))
