#!/usr/bin/env python3
"""Independent replay of saved per-world sampled occupancy and probability rows.
Old rows without stable joint IDs can only be audited marginal-by-resource.
"""
import argparse,json,math,sys,hashlib
from collections import defaultdict,Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.resource_sequence_contract import sequence_receipt

def run(source):
 p=source/'rows.jsonl';rows=[json.loads(s) for s in p.read_text().splitlines()];stats=defaultdict(Counter);groups=defaultdict(list);max_error=0.;joint_stats=defaultdict(Counter)
 for r in rows:
    weights=r['weights'];bits=r['world_occupancy'];truth=r['sampled_contact_truth'];H=len(truth)-1
    if len(weights)!=len(bits) or not weights or any(not math.isfinite(v) or v<0 for v in weights) or abs(math.fsum(weights)-1)>2e-6 or any(len(b)!=H+1 for b in bits):raise ValueError('mass/clock')
    b=[sequence_receipt(z) for z in bits];t=sequence_receipt(truth);mix=lambda vals:math.fsum(w*v for w,v in zip(weights,vals))
    compare={'occupancy_prob':[mix([z[j] for z in bits]) for j in range(H+1)],'enter_cdf':[mix([0<x['first_enter_allowed'][0]<=j for x in b]) for j in range(1,H+1)],'release_cdf':[mix([0<x['first_exit_allowed'][0]<=j for x in b]) for j in range(1,H+1)],'clear_suffix_probability':[mix([x['clear_suffix_lower'][j] for x in b]) for j in range(H+1)]}
    for k,v in compare.items():
        if len(r[k])!=len(v) or any(type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=1+2e-6 for x in r[k]):raise ValueError('shape')
        err=max(abs(x-y) for x,y in zip(r[k],v));max_error=max(max_error,err)
        if err>2e-6:raise ValueError('path replay '+k)
    re=mix([x['reentry_allowed'][0] for x in b]);
    if not math.isfinite(r['reentry_probability']) or abs(re-r['reentry_probability'])>2e-6 or r['clear_suffix_truth']!=t['clear_suffix_lower'] or r['release_truth']!=t['first_exit_allowed'][0] or r['enter_truth']!=t['first_enter_allowed'][0]:raise ValueError('event truth/path replay')
    if r['initial_truth']!=truth[0] or r['occupied_end_truth']!=truth[-1] or any(type(x)!=bool for x in truth) or any(type(x)!=bool for z in bits for x in z):raise ValueError('boolean sampled receipt')
    s=stats[r['model']];s['rows']+=1;s['true_reentry']+=t['reentry_allowed'][0];s['positive_predicted_reentry_mass']+=re>0;s['reentry_probability_at_half']+=re>=.5;s['false_clear_suffix_knots_at_half']+=sum(v>=.5 and not y for v,y in zip(compare['clear_suffix_probability'],t['clear_suffix_lower']));s['missed_clear_suffix_knots_at_half']+=sum(v<.5 and y for v,y in zip(compare['clear_suffix_probability'],t['clear_suffix_lower']))
    groups[(r.get('pair'),r['arm'],r['anchor'],r['model'])].append(r)
 joint=0;unbound=0
 for rs in groups.values():
    if not all('world_ids' in r for r in rs):unbound+=1;continue
    w=rs[0]['weights'];ids=rs[0]['world_ids']
    if len(ids)!=len(w) or len({json.dumps(i,sort_keys=True) for i in ids})!=len(ids) or any(r['weights']!=w or r['world_ids']!=ids for r in rs):raise ValueError('joint identity mismatch')
    if len({r['key'] for r in rs})!=len(rs) or len({len(r['sampled_contact_truth']) for r in rs})!=1:raise ValueError('duplicate key or joint clock')
    # Union across represented actor/resource rows only. No complete roster claim.
    t=[any(r['sampled_contact_truth'][j] for r in rs) for j in range(len(rs[0]['sampled_contact_truth']))]
    b=[[any(r['world_occupancy'][k][j] for r in rs) for j in range(len(t))] for k in range(len(w))]
    real=sequence_receipt(t)['clear_suffix_lower']; pred=[sequence_receipt(z)['clear_suffix_lower'] for z in b]
    pp=[math.fsum(q*z[j] for q,z in zip(w,pred)) for j in range(len(t))]; st=joint_stats[rs[0]['model']];st['queries']+=1;st['knots']+=len(t);st['false_clear']+=sum(p>=.5 and not y for p,y in zip(pp,real));st['missed_clear']+=sum(p<.5 and y for p,y in zip(pp,real));joint+=1
 return dict(scope='FINITE_SAMPLED_WORLD_RECEIPT_NOT_CONTINUOUS_OR_REAL_SUPPORT',rows=len(rows),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),max_replay_error=max_error,models={k:dict(v) for k,v in stats.items()},represented_union_clearance={k:dict(v) for k,v in joint_stats.items()},joint_identity_bound_queries=joint,legacy_unbound_queries=unbound,training_allowed=False,formal_sc=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(run(a.source),indent=2))
