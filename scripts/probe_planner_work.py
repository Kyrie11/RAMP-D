#!/usr/bin/env python3
"""Same Native candidate roster and result, with/without dynamics replay cache."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core import rolling_curve_planner as rp
from rampd_core.curved_branch_reference import INITIAL,verify_path
from probe_continuous_resource_bridge import resource_scenarios
from probe_rolling_curve_planner import candidates
class NoCache:
 def __init__(self):self.calls=0;self.hits=0
 def verify(self,initial,certs,*a,**kw):self.calls+=len(certs);return verify_path(initial,certs,*a,**kw)
def run(out):
 rows=[];saved=rp.CandidateReplayCache
 for fam,receipt,W in resource_scenarios():
    bank=candidates(tuple(W));a={}
    for mode,cls in [('fresh',NoCache),('cached',saved)]:
        rp.CandidateReplayCache=cls
        try:
            t=time.perf_counter();r=rp.select_verified(INITIAL,W,tuple(W),0,receipt,bank);elapsed=time.perf_counter()-t
        finally:rp.CandidateReplayCache=saved
        a[mode]=r;rows.append(dict(family=fam,receipt=receipt,mode=mode,status=r['status'],elapsed_s=elapsed,path_checks=r['calls'],integrations=r['integration_calls'],work=r['selection_work'],margin=r.get('margin'),cost=r.get('cost')))
    def payload(r):
        return None if r['policy'] is None else {w:dict(path=v['path'],certificates=[{k:x for k,x in c.items() if k!='stats'} for c in v['certificates']]) for w,v in r['policy'].items()}
    if payload(a['fresh'])!=payload(a['cached']) or any(a['fresh'].get(k)!=a['cached'].get(k) for k in ('status','margin','cost','best_certified_margin','records','replay')):raise AssertionError('cache changes verification')
 report=dict(scope='DYNAMICS_REPLAY_CACHE_CANDIDATE_ONLY_FINAL_REPLAY_FRESH',tasks=8,identical_results=8,rows=rows,totals={m:dict(dynamics_replays=sum(r['work']['candidate_dynamics_replays'] for r in rows if r['mode']==m),cache_hits=sum(r['work']['candidate_dynamics_cache_hits'] for r in rows if r['mode']==m),elapsed_s=sum(r['elapsed_s'] for r in rows if r['mode']==m)) for m in ('fresh','cached')},formal_sc=False,online_allowed=False,training_allowed=False);out.write_text(json.dumps(report,indent=2));print(report['totals'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
