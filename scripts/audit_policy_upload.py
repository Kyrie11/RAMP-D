#!/usr/bin/env python3
"""Verify uploaded finite critical weights/rows and map sidecar internal binding.
Does not establish raw WOMD provenance or reconstruct summary-only protocol runs.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from run_task_policy_pilot import make_game,features,CriticalHead
from rampd_core.task_policy_search import root_teacher,verified_policy_search,continuation_signature
from rampd_core.datasets.split_manifest import canonical_digest

def run(src,out):
    torch.set_num_threads(1);games=[make_game(i) for i in range(160)];teachers=[root_teacher(g) for g in games];X=torch.tensor([features(g) for g in games]).float();Y=torch.tensor([v[0] for v in teachers]).float();checks={}
    for seed in (7,17,27):
        d=src/f'task_policy_{seed}';ref=json.loads((d/'summary.json').read_text());rows=[json.loads(l) for l in (d/'rows.jsonl').read_text().splitlines()];m=CriticalHead();m.load_state_dict(torch.load(d/'critical.pt',map_location='cpu',weights_only=True));m.eval()
        with torch.no_grad():p=m(X[120:]).sigmoid();bce=float(torch.nn.functional.binary_cross_entropy(p,Y[120:]))
        matches=0
        for j,g in enumerate(games[120:]):
            row=rows[j];teacher=teachers[120+j][1];cover=tuple(map(int,teacher['minimum_root_constraint_covers'][0]));rank=p[j].max(-1).values.argsort(descending=True).tolist();heuristic=sorted(g.root,key=lambda i:(-sum(g.route(i,g.grid[0],a) is None for a in g.task.allowed_routes),i));rr={}
            for name,order in [('learned',rank),('fixed',list(g.root)),('structural',heuristic)]:
                result=verified_policy_search(g,order);rr[name]=dict(status=result['status'],iterations=len(result['iterations']),selected=len(result['selected']),initial_failed=len(result['iterations'][0]['failed_worlds']) if result['iterations'] else 0)
            reconstructed=dict(family=120+j,full_viable=g.solve()['viable'],root_cover=list(cover),future_cell_mismatch=continuation_signature(g,cover)['mismatch'],**rr);matches+=reconstructed==row
        checks[str(seed)]=dict(bce=bce,bce_abs_error=abs(bce-ref['BCE']),rows_matching=matches,rows_total=len(rows))
    side=[json.loads(l) for l in (src/'map_history/sidecar.jsonl').read_text().splitlines()];actors=[a for r in side for a in r['actors']];c=[q for a in actors for q in a['lane_hypotheses']];assert all(canonical_digest({k:v for k,v in r.items() if k!='digest'})==r['digest'] for r in side);assert all(not r['formal_sc'] and not r['training_allowed'] for r in side);assert all(not q['signal_known'] and q['public_signal'] is None and 0<=q['distance_m']<=4 and .5<=q['heading_alignment']<=1.00000001 and q['arc_m']>=0 and q['remaining_m']>=0 for q in c)
    result=dict(critical=checks,map=dict(scenes=len(side),actors=len(actors),candidates=len(c),truncated=sum(a['truncated'] for a in actors),multiple=sum(len(a['lane_hypotheses'])>1 for a in actors),history_nonempty=sum(q['history_count']>0 for q in c),history_full=sum(q['history_count']==5 for q in c),raw_source_rebound=False),formal_sc=False);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
