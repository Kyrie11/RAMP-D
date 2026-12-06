#!/usr/bin/env python3
"""Offline finite-table role/branch teacher, never a world-pruning rule."""
import argparse,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.multistage_search_value import minimum_bundle,minimum_prefix_bundle


def action_set(task,worlds,table):
    actions=sorted({p[0] for w,p in table if w in worlds})
    return [a for a in actions if minimum_bundle(task,worlds,{(w,p):0. for (w,p),v in table.items() if w in worlds and v=='PASS' and p[0]==a}) is not None]


def run(source):
    p=source/'families.json';rows=[]
    for f in json.loads(p.read_text()):
        t=f['task'];ws=tuple(t['worlds']);bank=[tuple(tuple(u) for u in p) for p in f['bank']];v={(r['world'],tuple(tuple(u) for u in r['path'])):r['status'] for r in f['reference_records']}
        if set(v)!={(w,p) for w in ws for p in bank} or len(ws)<2:raise ValueError('finite table roster')
        root=action_set(t,ws,v);cost=minimum_prefix_bundle(t,ws,v);roles=[]
        for w in ws:
            reduced=tuple(q for q in ws if q!=w);other={c:z for c,z in v.items() if c[0]!=w};ar=action_set(t,reduced,other);c=minimum_prefix_bundle(t,reduced,other)
            if not set(root)<=set(ar):raise ValueError('omission monotonicity')
            roles.append(dict(world=w,omission_creates_discoverable_policy=not root and bool(ar),extra_root_actions=[a for a in ar if a not in root],full_root_actions=root,reduced_root_actions=ar,full_prefix_cost=cost.get('cost'),reduced_prefix_cost=c.get('cost'),scope='OFFLINE_FINITE_TABLE_OMISSION_NOT_FORMAL_VIABILITY'))
        groups={tuple(w for w in ws if t['worlds'][w]['observations'][:k]==t['worlds'][q]['observations'][:k]) for k in range(1,t['horizon']+1) for q in ws}
        group_roles=[]
        for omitted in sorted(g for g in groups if 1<len(g)<len(ws)):
            reduced=tuple(q for q in ws if q not in omitted);other={c:z for c,z in v.items() if c[0] in reduced};ar=action_set(t,reduced,other)
            if not set(root)<=set(ar):raise ValueError('branch omission monotonicity')
            group_roles.append(dict(omitted_worlds=omitted,omission_creates_discoverable_policy=not root and bool(ar),extra_root_actions=[a for a in ar if a not in root]))
        rows.append(dict(family=f['family'],full_root_actions=root,roles=roles,branch_group_roles=group_roles))
    return dict(scope='FINITE_CERTIFIED_TABLE_PUBLIC_ROOT_ACTION_IMPACT_NOT_PRUNING',families=len(rows),omission_creates_discoverable_policy=sum(z['omission_creates_discoverable_policy'] for r in rows for z in r['roles']),omission_expands_root_actions=sum(bool(z['extra_root_actions']) for r in rows for z in r['roles']),branch_group_omissions=sum(len(r['branch_group_roles']) for r in rows),branch_group_creates_policy=sum(z['omission_creates_discoverable_policy'] for r in rows for z in r['branch_group_roles']),branch_group_expands_root_actions=sum(bool(z['extra_root_actions']) for r in rows for z in r['branch_group_roles']),rows=rows,source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),training_allowed=False,formal_sc=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source);a.output.write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='rows'})
