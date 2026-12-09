#!/usr/bin/env python3
"""Exact existing bound-transfer replay; no new certificate or training grant."""
import argparse, hashlib, json, sys
from collections import Counter, defaultdict
from fractions import Fraction as Q
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from export_native_constraint_sensitivity import PROFILES, transform
from report_model_independent_release import metadata
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest

def check_row(r):
    if r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}) or any(r[k] is not False for k in ('training_allowed','online_allowed','formal_sc')) or r['general_deferral'] is not None:raise ValueError('row contract')

def run(source,release,banks,out,selection=None):
    source,release,banks,out=map(Path,(source,release,banks,out));s=json.loads((source/'summary.json').read_text());_,cat,_,_,conf=metadata(release);entry=next(x for x in cat['sources'] if x['kind']=='native_components')
    p=source/'rows.jsonl';rows=list(map(json.loads,p.open()))
    if s['files']['rows.jsonl']!=file_sha(p) or s['source_summary_sha256']!=entry['summary_sha256'] or s['rows']!=len(rows) or any(s[k] is not False for k in ('training_allowed','online_allowed','formal_sc')):raise ValueError('source binding')
    lines=banks.read_bytes().splitlines(keepends=True)
    if selection:
        sel=json.loads(Path(selection).read_text());actual=Counter(hashlib.sha256(x).hexdigest() for x in lines)
        if actual!=Counter(x['sha256'] for x in sel):raise ValueError('sample selection byte mismatch')
    elif file_sha(banks)!=entry['files']['banks.jsonl']:raise ValueError('full banks binding')
    refs={}
    for line in lines:
        b=json.loads(line)
        if b['digest']!=canonical_digest({k:v for k,v in b.items() if k!='digest'}) or b['certificate_sha256']!=conf['certificate_sha256']:raise ValueError('bank binding')
        for c in b['candidates']:
            if c['viability']==1:refs[(b['digest'],c['binding'])]=c['component_evidence']['continuous_lower_bounds']
    groups=defaultdict(dict);counts=Counter();linked=0;family_split={};component_values=defaultdict(set)
    for r in rows:
        check_row(r);k=(r['source_bank_digest'],r['candidate_binding']);pr=r['profile']
        if r['certificate_sha256']!=conf['certificate_sha256'] or pr not in PROFILES or pr in groups[k] or family_split.setdefault(r['family'],r['split'])!=r['split']:raise ValueError('profile/source/split')
        groups[k][pr]=r
    for k,g in groups.items():
        if set(g)!=set(PROFILES):raise ValueError('incomplete profiles')
        original=g['original'];base={n:dict(value=float(Q(v['lower_exact'])),unit=v['unit']) for n,v in original['transferred_lower_bounds'].items()}
        if any(Q.from_float(v['value'])!=Q(original['transferred_lower_bounds'][n]['lower_exact']) for n,v in base.items()):raise ValueError('non-binary64 original')
        if k in refs:
            if base!={n:{"value":v["value"],"unit":v["unit"]} for n,v in refs[k].items()}:raise ValueError('original bound disagrees with bank')
            linked+=1
        for pr,r in g.items():
            offsets,mu=PROFILES[pr];expected=transform(base,offsets,mu)
            if any(r[n]!=original[n] for n in ('family','split','receipt','deadline')) or r['public_uniform_face_offsets']!=offsets or r['public_friction_coefficient']!=(mu or 'original_binary64_0.4') or r['transferred_lower_bounds']!=expected:raise ValueError('exact transform mismatch')
            ok=all(Q(v['lower_exact'])>=0 for v in expected.values()) and all(Q(expected[n]['lower_exact'])>0 for n in ('collision_axis','terminal_resource_clearance'))
            if r['status']!=('CERTIFIED_BY_BOUND_TRANSFER' if ok else 'UNKNOWN_BOUND_INSUFFICIENT') or r['margin_training_target']!=(expected if ok else None):raise ValueError('status/mask mismatch')
            counts[r['split']+':'+pr+':'+r['status']]+=1
            for n,v in expected.items():component_values[n].add(v['lower_exact'])
    if len(groups)!=s['base_candidates'] or dict(counts)!=s['counts'] or {n:len(v) for n,v in component_values.items()}!=s['distinct_lower_bounds'] or (not selection and linked!=len(groups)):raise ValueError('coverage/receipt disagreement')
    result=dict(scope='EXISTING_BOUND_TRANSFER_REPLAY_NOT_NEW_NATIVE_REPLAY',exact_transfer_rows=len(rows),original_candidates=len(groups),families=len(family_split),linked_original_candidates=linked,bank_scope='PORTABLE_SAMPLE' if selection else 'PUBLISHED_FULL_BYTES',unlinked_original_candidates=len(groups)-linked,counts=dict(counts),distinct_lower_bounds={n:len(v) for n,v in component_values.items()},source_sha256=file_sha(p),banks_sha256=file_sha(banks),native_certificate_replayed_here=False,training_allowed=False,online_allowed=False,formal_sc=False)
    out.mkdir(parents=True,exist_ok=False);(out/'summary.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True,type=Path);p.add_argument('--release',required=True,type=Path);p.add_argument('--banks',required=True,type=Path);p.add_argument('--selection',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();print(json.dumps(run(a.source,a.release,a.banks,a.output,a.selection),indent=2))
