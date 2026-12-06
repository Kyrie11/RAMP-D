#!/usr/bin/env python3
"""Replay full raw-derived sampled episodes and archived 3s world forecasts.
Oracle past is diagnostic only, not a public observation permission claim.
"""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.resource_sequence_contract import sequence_receipt
from rampd_core.learning.resource_episode_memory import ResourceEpisodeMemory,reentry_mass_bounds
from rampd_core.datasets.split_manifest import canonical_digest

def run(sampled,forecast,out):
 def read(p):return [json.loads(x) for x in (p/'rows.jsonl').read_text().splitlines()]
 s=json.loads((sampled/'summary.json').read_text());f=json.loads((forecast/'summary.json').read_text());rows=read(sampled);pred=read(forecast)
 if s['source_sha256']!=f['source_sha256'] or hashlib.sha256((sampled/'rows.jsonl').read_bytes()).hexdigest()!=s['rows_sha256']:raise ValueError('source identity')
 table={}
 for r in rows:
    q=dict(r);digest=q.pop('digest');key=(r['arm'],r['actor'],r['resource']);bits=r['sampled_occupancy']
    if canonical_digest(q)!=digest or key in table or len(bits)!=len(r['clock']):raise ValueError('row identity')
    table[key]=bits
 details=[];stats={}
 for r in pred:
    _,res,i=r['key'].split(':');actor='target' if i=='1' else None
    if actor is None:raise ValueError('unexpected actor mapping')
    key=(actor,res);bits=table[r['arm'],actor,res];k=r['anchor'];truth=r['sampled_contact_truth'];n=len(truth)
    if bits[k:k+n]!=truth:raise ValueError('future/clock mismatch')
    mem=ResourceEpisodeMemory()
    for j,b in enumerate(bits[:k+1]):mem.update(key,j,b)
    y=mem.forecast(key,truth);assert len(y)==1
    lo,hi=reentry_mass_bounds(mem,key,r['world_occupancy'],r['weights']);z=dict(model=r['model'],arm=r['arm'],resource=res,anchor=k,truth_reentry=y[0]>0,within_window_reentry=sequence_receipt(truth)['reentry_allowed']==[True],probability_bounds=[lo,hi]);details.append(z)
    st=stats.setdefault(r['model'],dict(rows=0,positive=0,original_positive=0,missed=0,brier_sum=0.))
    st['rows']+=1;st['positive']+=z['truth_reentry'];st['original_positive']+=z['within_window_reentry'];st['missed']+=z['truth_reentry'] and hi<.5;st['brier_sum']+=(lo-int(z['truth_reentry']))**2
 for st in stats.values():st['brier']=st.pop('brier_sum')/st['rows']
 report=dict(sampled_rows_sha256=s['rows_sha256'],forecast_rows_sha256=hashlib.sha256((forecast/'rows.jsonl').read_bytes()).hexdigest(),scope='ORACLE_PAST_SAMPLED_REENTRY_REPLAY_NOT_CONTINUOUS_PERMISSION',models=stats,rows=details,training_allowed=False,physical_authorization=False);out.write_text(json.dumps(report,indent=2,allow_nan=False));print(stats)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--sampled',type=Path,required=True);p.add_argument('--forecast',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.sampled,a.forecast,a.output)
