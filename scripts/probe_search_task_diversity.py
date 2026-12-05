#!/usr/bin/env python3
"""New declared geometry/window stress families; no fitted ranker or general SC."""
import argparse,json,sys,random,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.multistage_resource_planner import search
from rampd_core.learning.multistage_search_value import budget_selector,discovery_targets,cache_budget_selector
from rampd_core.curved_branch_reference import INITIAL
from probe_multistage_velocity_planner import task_and_bank
from probe_multistage_search_value import nominal_penalty

def run(out):
 out.mkdir(parents=True,exist_ok=False);families=[];teacher=[]
 for k,(shift,first_open,early_close,late_open,delay) in enumerate([(-.15,'1','6','11/4',False),(.15,'1','6','11/4',False),(-.1,'5/4','11/2','89/32',False),(.1,'1','6','11/4',True),(.25,'1','6','11/4',False),(-.25,'1','6','5/2',False)]):
  t,bank=task_and_bank();worlds=tuple(t['worlds'])
  for w,r in t['worlds'].items():
   for q in r['resource_windows']:q['x']=[round(x+shift,6) for x in q['x']]
   r['resource_windows'][0]['open']=first_open;r['resource_windows'][1]['close']='6' if w in ('0','1') else early_close;r['resource_windows'][1]['open']=late_open if w in ('0','1') else '0'
   if delay:r['observations'][1]='SILENCE'
  full=search(t,INITIAL,worlds,0,bank,first=False);verdict={(r['world'],r['path']):r['status'] for r in full['records']};assert len(verdict)==len(worlds)*len(bank)
  rng=random.Random(9173+k);rng.shuffle(bank);pen={(w,p):nominal_penalty(t,w,p) for w in worlds for p in bank};results=[]
  for mode in ('fixed','cheap','adaptive','cache_aware'):
   start=time.perf_counter();sel=None if mode=='fixed' else (lambda rem,seen:min(rem,key=lambda c:pen[c])) if mode=='cheap' else budget_selector(t,worlds,pen) if mode=='adaptive' else None
   ca=cache_budget_selector(t,worlds,pen) if mode=='cache_aware' else None
   r=search(t,INITIAL,worlds,0,bank,max_checks=12,first=True,selector=sel,cache_aware_selector=ca);results.append(dict(mode=mode,certified=r['completion_certified'],checks=r['checks'],integrations=r['integrations'],seconds=time.perf_counter()-start,records=r['records']))
  order=list(verdict);rng.shuffle(order)
  for n in (0,4,8,12,16):
   observed=set(order[:n]);_,targets=discovery_targets(t,worlds,verdict,observed)
   for (w,p),y in targets.items():teacher.append(dict(family=k,observed=[dict(world=c[0],path=c[1],status=verdict[c]) for c in sorted(observed)],world=w,path=p,target=y,training_allowed=False,formal_sc=False))
  families.append(dict(family=k,task=t,bank=bank,reference_certified=full['completion_certified'],reference_records=full['records'],results=results))
 (out/'families.json').write_text(json.dumps(families,allow_nan=False));(out/'teacher.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in teacher));s=dict(scope='SIX_CONSTRUCTED_GEOMETRY_WINDOW_FAMILIES_SHARED_BANK_NOT_REAL_GENERALIZATION',families=len(families),reference_certified=sum(r['reference_certified'] for r in families),teacher_rows=len(teacher),positive_progress=sum(r['target']['discovery_progress']>0 for r in teacher),methods={mode:dict(certified=sum(x['certified'] for r in families for x in r['results'] if x['mode']==mode),mean_checks=sum(x['checks'] for r in families for x in r['results'] if x['mode']==mode)/len(families),mean_integrations=sum(x['integrations'] for r in families for x in r['results'] if x['mode']==mode)/len(families),mean_seconds=sum(x['seconds'] for r in families for x in r['results'] if x['mode']==mode)/len(families)) for mode in ('fixed','cheap','adaptive','cache_aware')},training_allowed=False,online_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(s,indent=2));print(s)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
