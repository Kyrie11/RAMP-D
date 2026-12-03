#!/usr/bin/env python3
"""Independent exact finite public task planner integration regression.
World proposals here are explicitly mapped declared hypotheses, NOT outputs
of a trained real trajectory model. Test omissions and candidate-dependent
ranking. Optionally replay the previously certified Native curved family.
"""
import argparse,json,sys,statistics
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.finite_world_planner import search_public_game
from run_task_policy_pilot import make_game


def run(a):
    rr=[]
    for seed in range(61000,61000+a.tasks):
        game=make_game(seed);full=game.solve()['viable'];ids=[w.name for w in game.worlds]
        # Deliberately incomplete learned-proposal roster. This is a fault
        # injection, not a calibrated probability estimate or learned model.
        for kind in ('first_only','structure_only','reverse_only','empty','structure_top2'):
            proposals=([ids[0]] if kind=='first_only' else [ids[-1]] if kind=='reverse_only' else [] if kind=='empty' else sorted(ids,key=lambda w:(-sum(game.route(ids.index(w),Q(0),act) is None for act in game.task.allowed_routes),w))[:2 if kind=='structure_top2' else 1]);requests=[]
            def priority(policy,selected):
                if kind not in ('structure_only','structure_top2'):return {}
                out={}
                for i,name in enumerate(ids):
                    node=policy.get(str(game.observation(i,Q(0))))
                    if node is None:out[name]=2.;continue
                    act=node['action'];out[name]=float(game.route(i,Q(0),act) is None) if act!='WAIT' else sum(game.route(i,Q(0),r) is None for r in game.task.allowed_routes)/len(game.task.allowed_routes)
                return out
            r=search_public_game(game,proposals,priority=priority,expand=requests.append,initial_limit=2 if kind=='structure_top2' else 1)
            assert (r['status']=='VERIFIED_FINITE_POLICY')==full and r['status']!='UNKNOWN_BUDGET'
            if full:assert set(r['replay'])==set(ids) and all(x['accepted'] for x in r['replay'].values())
            limited=search_public_game(game,proposals,priority=priority,max_replays=1,initial_limit=2 if kind=='structure_top2' else 1)
            assert limited['status']!='VERIFIED_FINITE_POLICY' or len(limited['replay'])==len(ids)
            rr.append(dict(seed=seed,kind=kind,full_viable=full,proposed=proposals,requests=requests,**r,budget1_status=limited['status']))
    out=dict(scope='FINITE_DECLARED_PUBLIC_PLANNER_NOT_LEARNED_REA_OR_CONTINUOUS_SC',tasks=a.tasks,viable_tasks=sum(x['full_viable'] for x in rr if x['kind']=='empty'),variants={})
    for k in ('first_only','structure_only','reverse_only','empty','structure_top2'):
        r=[x for x in rr if x['kind']==k];out['variants'][k]=dict(agreement=len(r),mean_explicit_replays=statistics.mean(x['explicit_replays'] for x in r),mean_subset_syntheses=statistics.mean(x['subset_syntheses'] for x in r),mean_expansion_requests=statistics.mean(len(x['requests']) for x in r),budget1_unknown=sum(x['budget1_status']=='UNKNOWN_BUDGET' for x in r),incomplete_proposal_acceptances=sum(x['status']=='VERIFIED_FINITE_POLICY' for x in r))
    if a.certificates:
        from rampd_core.planning_coverage import curved_rows,lazy_verified
        from rampd_core.datasets.factual_dataset import file_sha
        certs=json.loads(a.certificates.read_text());native={}
        for receipt in (1,2):
            # Independently validate Native evidence FIRST. This is a restricted
            # fixed-prefix policy table replay, not new online Native optimization.
            table,policies,proof=curved_rows(certs,receipt);ids=list(table)
            def cell(w,p):
                r=table[w]['policies'][p];return dict(verdict=r['verdict'],margins={'minimum':r['margin']},completion=r['completion'])
            runs=[]
            for order in (ids,list(reversed(ids))):
                r=lazy_verified(order,list(policies),cell);runs.append(r)
                assert (r['policy'] is not None)==(receipt==1)
            native[str(receipt)]=dict(native_status=proof['status'],results=runs)
        out['native']=dict(certificates_sha256=file_sha(a.certificates),scope='REPLAY_EXISTING_RESTRICTED_NATIVE_TABLE_NOT_NEW_ONLINE_OPTIMIZATION',receipts=native)
    out.update(formal_sc=False,online_allowed=False,training_allowed=False)
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'rows.jsonl').write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in rr));(a.output/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=2));return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tasks',type=int,default=60);p.add_argument('--certificates',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a)
