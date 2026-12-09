#!/usr/bin/env python3
"""Independent certificate-derived component labels, no learned checkpoint.
Positive fixed candidate only. Scope is the existing curved two-tail policy bank;
not a general continuous deferral or complete unrestricted viability solver.
"""
import argparse,json,sys,tempfile,shutil,math
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter,defaultdict
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.curved_task_teacher import generate
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha

def bank_value(rows):
    y=[r['viability'] for r in rows]
    if not y or any(v not in (-1,0,1) for v in y):raise ValueError('finite candidate targets')
    return 1 if 1 in y else 0 if all(v==0 for v in y) else -1

def components(certs,worlds,choices,pre,checks,deadline):
    from rampd_core.curved_branch_reference import PREFIX,TAILS,RESOURCE,GOAL,GEOM
    from rampd_core.curved_tail_reference import box,gap
    from rampd_core.interval import Interval
    from rampd_core.footprint import SweptFootprint
    def diff(a,b):return (Interval.point(a)-Interval.point(b)).lo
    def contain(inner,outer):return min(diff(inner[0],outer[0]),diff(outer[1],inner[1]))
    vals=defaultdict(list);units={};times=[]
    def add(name,v,unit):
        if not math.isfinite(v) or v<0:raise ValueError('invalid positive-certificate lower margin: '+name)
        vals[name].append(v);units[name]=unit
    for w,o,ch in zip(worlds,choices,checks):
        if not pre[w]['ok'] or not ch['ok']:raise ValueError('component requires verified candidate')
        for x in pre[w]['rows']+ch['rows']:
            add('road',x['road_lower'],'m');add('collision_axis',x['collision_lower'],'m');add('friction_slack',diff(1.,x['friction_upper']),'dimensionless')
        chain=certs['prefix']+certs[o];controls=[PREFIX]+TAILS[o]
        for k,(z,u) in enumerate(zip(chain,controls)):
            for seg in z['segments']:
                a,b=(Q(k)+Q(*map(int,seg[n])) for n in ('start_time_exact','end_time_exact'));s=box(seg['tube']);f=SweptFootprint(s,GEOM,a,b).aabb;xy=((f.x.lo,f.x.hi),(f.y.lo,f.y.hi))
                for name,v,bound,unit in [('speed',(s.v.lo,s.v.hi),(0.,4.),'m/s'),('acceleration',(s.a.lo,s.a.hi),(-2.,2.),'m/s^2'),('steering',(s.delta.lo,s.delta.hi),(-.2,.2),'rad')]:add(name,contain(v,bound),unit)
                add('jerk',contain((u[0],u[0]),(-1.,1.)),'m/s^3');add('steering_rate',contain((u[1],u[1]),(-.1,.1)),'rad/s')
                if max(gap(x,r) for x,r in zip(xy,RESOURCE))<=0:times.append(a-Q(worlds[w]['opens']))
        end=box(chain[-1]['endpoint']);f=SweptFootprint(end,GEOM,Q(4),Q(4)).aabb
        add('terminal_resource_clearance',diff(f.x.lo,RESOURCE[0][1]),'m')
        for name,interval,goal,unit in zip(('px','py','psi','v','a','delta'),end.as_tuple(),GOAL,('m','m','rad','m/s','m/s^2','rad')):add('terminal_'+name,contain((interval.lo,interval.hi),goal),unit)
    if times and min(times)<0:raise ValueError('resource opening witness mismatch')
    # exact rational time bounds; no mixing of units or learned predictions.
    return dict(continuous_lower_bounds={k:dict(value=min(v),unit=units[k],witness_scope='ALL_VERIFIED_WORLDS_AND_RELEVANT_SLABS') for k,v in vals.items()},resource_opening_slack_lower_s=str(min(times)) if times else None,completion_deadline_slack_s=str(Q(deadline)-4),fixed_start_s='1',general_deferral=None)

def run(cert,out,expected_sha=None):
    cert=Path(cert);h=file_sha(cert)
    if expected_sha is not None and expected_sha!=h:raise ValueError('native certificate identity mismatch')
    data=json.loads(cert.read_text());rr=generate(data,component_builder=components);groups=defaultdict(list);counts=Counter();out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    for r in rr:groups[r['family'],r['receipt'],r['deadline']].append(r)
    if len(rr)!=162 or len(groups)!=54:raise ValueError('incomplete fixed candidate roster')
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent))
    try:
        with (tmp/'banks.jsonl').open('x') as f:
            for (family,receipt,deadline),g in groups.items():
                y=bank_value(g);split=g[0]['split'];counts[split+':banks']+=1;counts[split+':bank_'+str(y)]+=1
                for r in g:
                    counts[split+':candidate_'+str(r['viability'])]+=1
                    if r['component_evidence'] is not None:
                        for k in r['component_evidence']['continuous_lower_bounds']:counts[split+':margin:'+k]+=1
                row=dict(schema='rampd.native_fixed_candidate_components.v1',family=family,split=split,receipt=receipt,deadline=deadline,candidates=g,bank_viability=y,certificate_sha256=h,observation_separation_s=str(receipt),general_deferral=None,scope='CERTIFIED_FIXED_CURVED_CANDIDATE_BANK_ONLY',training_allowed=False,online_allowed=False,formal_sc=False);row['digest']=canonical_digest(row);f.write(json.dumps(row,allow_nan=False)+'\n')
        if file_sha(cert)!=h:raise ValueError('certificate changed during export')
        z=dict(scope='NATIVE_REPLAYED_FIXED_CANDIDATE_COMPONENTS_NOT_GENERAL_SC',certificate_sha256=h,counts=dict(counts),banks=len(groups),candidates=len(rr),general_deferral_labels=0,files={'banks.jsonl':file_sha(tmp/'banks.jsonl')},training_allowed=False,online_allowed=False,formal_sc=False);(tmp/'summary.json').write_text(json.dumps(z,indent=2));tmp.rename(out);return z
    except BaseException:shutil.rmtree(tmp);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--certificates',type=Path,required=True);p.add_argument('--expected-sha256');p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.certificates,a.output,a.expected_sha256))
