#!/usr/bin/env python3
"""Produce a new restricted temporal teacher, not a native vehicle proof."""
import argparse,json,sys,tempfile,shutil
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from run_task_policy_pilot import make_game
from rampd_core.preparation_deferral_teacher import solve
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha

def run(out):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent));counts=Counter();diff=[]
    try:
        with (tmp/'rows.jsonl').open('x') as f:
            for idx in range(240):
                seed=34000+idx;g=make_game(seed);sp='training' if idx<180 else 'validation';base=None
                source=dict(task=dict(goal=g.task.goal,deadline=str(g.task.deadline),routes=list(g.task.allowed_routes)),worlds=[dict(id=w.name,receipt=None if w.receipt is None else str(w.receipt),message=w.message,routes=[dict(name=r.name,resource=r.resource,open=str(r.open),close=str(r.close),traversal=str(r.traversal),tail=str(r.tail)) for r in w.routes]) for w in g.worlds]);sd=canonical_digest(source)
                for profile in ('zero','half','route_dependent'):
                    prep={(i,a):(Q(0),Q(0) if profile=='zero' else Q(1,2) if profile=='half' else Q({'A':'1','B':'3/2','COMMON':'2'}[a])) for i in g.root for a in g.task.allowed_routes};z=solve(g,prep)
                    if profile=='zero':
                        base=z
                        if z['viable']!=g.solve()['viable']:raise AssertionError('zero preparation viability mismatch')
                        legacy=max((t for k,t in enumerate(g.grid) if all(g.actions(C,k) for C in g.groups(g.root,t))),default=None)
                        if legacy!=(Q(z['latest_decision_s']) if z['viable'] else None):raise AssertionError('zero preparation deadline mismatch')
                    elif z['viable'] and (not base['viable'] or Q(z['latest_decision_s'])>Q(base['latest_decision_s'])):raise AssertionError('preparation cannot expand this class')
                    counts[sp+':'+profile+':rows']+=1;counts[sp+':'+profile+':viable']+=z['viable'];counts[sp+':'+profile+':became_infeasible']+=base['viable'] and not z['viable'];counts[sp+':'+profile+':common_start_decision_different']+=sum(v['start_interval_s'][1]!=v['latest_decision_s'] for v in z['common_options'].values())
                    if z['viable'] and base['viable']:diff.append(float(Q(base['latest_decision_s'])-Q(z['latest_decision_s'])))
                    row=dict(family=seed,split=sp,profile=profile,source=source,source_digest=sd,preparation_intervals={str(i)+':'+a:[str(v) for v in p] for (i,a),p in prep.items()},targets=z,online_allowed=False,training_allowed=False,formal_sc=False);row['digest']=canonical_digest(row);f.write(json.dumps(row,allow_nan=False)+'\n')
        s=dict(scope='RESTRICTED_CONTINUOUS_TIME_TEMPORAL_DISPATCH_NOT_NATIVE_OR_GENERAL_DEFERRAL',families=240,rows=720,counts=dict(counts),decision_shift_max_s=max(diff),independent_partition_replay=True,zero_prep_original_game_parity=True,files={'rows.jsonl':file_sha(tmp/'rows.jsonl')},general_deferral_labels=0,physical_margin_labels=0,training_allowed=False,online_allowed=False,formal_sc=False);(tmp/'summary.json').write_text(json.dumps(s,indent=2));tmp.rename(out);return s
    except BaseException:shutil.rmtree(tmp);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.output))
