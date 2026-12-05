#!/usr/bin/env python3
"""Re-evaluate sampled partial labels using a common completion per paired metric."""
import argparse,json,hashlib,sys,math
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.resource_partial_labels import transition_support,cdf_brier_bounds,paired_cdf_bounds

def run(source,out):
 s=json.loads((source/'summary.json').read_text());p=source/'partial_actor_rows.jsonl'
 if hashlib.sha256(p.read_bytes()).hexdigest()!=s['partial_actor_rows_sha256']:raise ValueError('source bytes')
 groups=defaultdict(dict)
 for line in p.open():
  r=json.loads(line);key=tuple(r[k] for k in ('scene','source_digest','actor_id','resource_id'));g=groups[key];m=r['model'];bits=r['sampled_contact_truth']
  if m in g or r['known_future']!=sum(x is not None for x in bits[1:]):raise ValueError('duplicate or mask')
  for kind in ('enter','release'):
   a=transition_support(bits,kind);b=cdf_brier_bounds(r[kind+'_cdf'],a)
   if a!=r[kind+'_allowed'] or any(abs(x-y)>1e-10 for x,y in zip(b,r[kind+'_cdf_brier_bounds'])):raise ValueError('label replay')
  g[m]=r
 if len(groups)*3!=s['partial_rows'] or len(groups)!=s['counts']['query_actors']:raise ValueError('roster')
 outrows=[];counts=Counter()
 for key,g in groups.items():
  if set(g)!=set(('base','sample_pre','sample_post')):raise ValueError('paired model roster')
  a,b=g['sample_pre'],g['sample_post'];bits=a['sampled_contact_truth'];H=len(bits)-1
  if any(r['sampled_contact_truth']!=bits for r in g.values()):raise ValueError('paired truth')
  partial=any(x is None for x in bits);counts['partial' if partial else 'complete']+=1
  z=dict(scene=key[0],actor_id=key[2],resource_id=key[3],partial=partial,known=a['known_future'])
  for kind in ('enter','release'):
   allowed=a[kind+'_allowed'];counts[f'{kind}_singleton_partial']+=int(partial and len(allowed)==1);counts[f'{kind}_informative_partial']+=int(partial and len(allowed)<H+1);counts[f'{kind}_certain_event_partial']+=int(partial and 0 not in allowed);counts[f'{kind}_all_unknown_partial']+=int(partial and len(allowed)==H+1)
   z[kind]=paired_cdf_bounds(a[kind+'_cdf'],b[kind+'_cdf'],allowed)
  z['known_occupancy_delta']=sum((q-y)**2-(p-y)**2 for y,p,q in zip(bits[1:],a['occupancy_prob'][1:],b['occupancy_prob'][1:]) if y is not None);outrows.append(z)
 report=dict(scope='SAME_TRUTH_COMPLETION_PAIRED_SAMPLED_RESOURCE_REVIEW',source_sha256=s['partial_actor_rows_sha256'],counts=dict(counts),subsets={})
 for label,rr in [('all',outrows),('partial',[z for z in outrows if z['partial']]),('complete',[z for z in outrows if not z['partial']])]:
  report['subsets'][label]=dict(windows=len(rr),known_knots=sum(z['known'] for z in rr),known_occupancy_delta=sum(z['known_occupancy_delta'] for z in rr)/max(1,sum(z['known'] for z in rr)),**{k:dict(delta_bounds=[sum(z[k][i] for z in rr)/len(rr) for i in (0,1)],changed=sum(z[k]!=[0.,0.] for z in rr),changed_scenes=len({z['scene'] for z in rr if z[k]!=[0.,0.]})) for k in ('enter','release')})
 out.write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.output))
