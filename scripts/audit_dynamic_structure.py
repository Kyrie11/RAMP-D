#!/usr/bin/env python3
"""Offline finite-table structural and work teacher; no new integrations.
Receipt-step stress is a new hypothetical protocol, not an actual deferral bound.
Possible occupancy intervals are conservative ego occupancy, NOT clear windows.
"""
import argparse,json,sys,copy,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import synthesize
from rampd_core.learning.multistage_search_value import minimum_prefix_bundle,discovery_targets
from audit_sc_branch_impact import action_set

def run(source):
    p=source/'families.json';out=[]
    for f in json.loads(p.read_text()):
        t=f['task'];ws=tuple(t['worlds']);b=[tuple(tuple(u) for u in x) for x in f['bank']];rr={(r['world'],tuple(tuple(u) for u in r['path'])):r for r in f['reference_records']};v={k:r['status'] for k,r in rr.items()}
        if set(v)!={(w,p) for w in ws for p in b}:raise ValueError('incomplete finite table')
        def summary(group,task=t):
            vals=[(w,p,r['margin'],sum(u[0]**2+(u[1]/.1)**2 for u in p)) for (w,p),r in rr.items() if w in group and r['status']=='PASS'];s=synthesize(task,group,vals,epsilon=0.) if vals else None
            # independently optimize each physical margin component over same
            # certified finite policies. N/A components require an explicit mask.
            comps={}
            for k in ('road_lower_m','collision_axis_lower_m','friction_slack_lower'):
                r2=[(w,p,r['margin_components'][k],0.) for (w,p),r in rr.items() if w in group and r['status']=='PASS' and r['margin_components'][k] is not None];best=synthesize(task,group,r2,epsilon=0.) if r2 else None;comps[k]=None if best is None else best['best_margin']
            return dict(root_actions=action_set(task,group,v),discoverable=s is not None,best_components=comps,legacy_mixed_margin=None if s is None else s['best_margin'],margin_scope='LEGACY_MIXED_UNIT_HEURISTIC_NOT_METRES')
        root=summary(ws);groups={tuple(w for w in ws if t['worlds'][w]['observations'][:k]==t['worlds'][q]['observations'][:k]) for k in range(1,t['horizon']+1) for q in ws};roles=[]
        for g in sorted(g for g in groups if 0<len(g)<len(ws)):
            other=tuple(w for w in ws if w not in g);z=summary(other);roles.append(dict(omitted=g,remaining=z,component_delta={k:None if root['best_components'][k] is None or x is None else x-root['best_components'][k] for k,x in z['best_components'].items()},extra_root_actions=[a for a in z['root_actions'] if a not in root['root_actions']]))
        receipt=[]
        for delay in range(1,t['horizon']+1):
            tt=copy.deepcopy(t)
            for w,z in tt['worlds'].items():z['observations']=['SILENCE']*(delay-1)+[w]+['SILENCE']*(t['horizon']-delay)
            receipt.append(dict(step=delay,discoverable=bool(action_set(tt,ws,v))))
        # Full-table cost target conditional on previously revealed cells. No
        # FAIL/UNKNOWN is made into a general infeasibility label.
        order=list(v);work=[]
        for n in (0,4,8,12,16):
            observed=set(order[:n]);base,labels=discovery_targets(t,ws,v,observed)
            # Optimistic remaining alternatives include every untested cell.
            # A checked non-PASS removes ONLY that cell from this finite search.
            for c,y in labels.items():
                r=rr[c];work.append(dict(observed_count=n,observed=[dict(world=w,path=p,status=v[w,p]) for w,p in order[:n]],world=c[0],path=c[1],**y,measured_cell_seconds=r['cell_seconds'],new_integrations=r['new_integrations'],cost_scope='OBSERVED_REFERENCE_ORDER_NOT_COUNTERFACTUAL_CACHE_COST'))
        out.append(dict(family=f['family'],root=root,group_roles=roles,receipt_variants=receipt,latest_discoverable_receipt_step=max((r['step'] for r in receipt if r['discoverable']),default=None),resource_interval_rows=sum('possible_resource_intervals' in r for r in rr.values()),work_targets=work))
    return dict(scope='FINITE_TABLE_STRUCTURE_NOT_GENERAL_DEADLINE_OR_OPPORTUNITY_CERTIFICATE',source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),families=len(out),rows=out,training_allowed=False,formal_sc=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print([(x['family'],x['latest_discoverable_receipt_step'],len(x['work_targets'])) for x in r['rows']])
