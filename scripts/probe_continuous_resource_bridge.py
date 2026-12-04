#!/usr/bin/env python3
"""Declared two-strip continuous numerical rolling experiment, not general SC."""
import argparse,copy,hashlib,json,math,sys,time
from fractions import Fraction as Q
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,WORLDS,ROAD,GEOM,digest,verify_path
from rampd_core.continuous_resource_contract import resource_specs
from rampd_core.rolling_curve_planner import RollingCurve,select_verified
from rampd_core.learning.public_cell_order import compatible_cell_order
from probe_rolling_curve_planner import candidates
from replay_curved_execution import plant


def resource_scenarios(n=8):
    if n!=8:raise ValueError('fixed eight task smoke roster')
    for f in range(4):
        for receipt in (1,2):
            worlds=copy.deepcopy(WORLDS)
            for w,z in worlds.items():
                if f<3:z['obstacle']=[[12.,13.],[-2.5,-1.13] if w=='upper' else [1.13,2.5]]
                end='4' if f in (0,3) else '105/32' if f==1 else ('3' if w=='lower' else '4')
                z['resource_windows']=[dict(id='r1',x=[3.6,3.8],open='0',close='4'),dict(id='r2',x=[5.,5.5],open='0',close=end)]
            yield f'resource_curve_{f}',receipt,worlds


def nominal_samples(point,path,t):
    """Midpoint nominal states for ranking only, not verification."""
    x,y,h,v,a,d=map(float,point);out=[];dt=1/64
    def emit(t):
        cx=x+GEOM.center_offset_x_m*math.cos(h)-GEOM.center_offset_y_m*math.sin(h)
        cy=y+GEOM.center_offset_x_m*math.sin(h)+GEOM.center_offset_y_m*math.cos(h)
        ex=abs(math.cos(h))*GEOM.length_m/2+abs(math.sin(h))*GEOM.width_m/2
        ey=abs(math.sin(h))*GEOM.length_m/2+abs(math.cos(h))*GEOM.width_m/2
        out.append((t,((cx-ex,cx+ex),(cy-ey,cy+ey))))
    emit(float(t))
    for j,(jerk,sr) in enumerate(path):
        for k in range(64):
            vm=v+a*dt/2+jerk*dt*dt/8;dm=d+sr*dt/2;dh=vm/2.8*math.tan(dm)*dt
            x+=vm*math.cos(h+dh/2)*dt;y+=vm*math.sin(h+dh/2)*dt;h+=dh;v+=a*dt+jerk*dt*dt/2;a+=jerk*dt;d+=sr*dt
            emit(t+j+(k+1)*dt)
    return out


def schedule_scores(cells,worlds,point,t,*,use_windows=True):
    paths=tuple(dict.fromkeys(p for w,p in cells));cache={p:nominal_samples(point,p,t) for p in paths};scores={}
    def gap(x,r):return max(x[0]-r[1],r[0]-x[1])
    for w,p in cells:
        specs=resource_specs(worlds[w],ROAD);obs=worlds[w]['obstacle'];violation=0.;clear=100.
        for ti,xy in cache[p]:
            clear=min(clear,max(gap(x,r) for x,r in zip(xy,obs)))
            if use_windows:
                for _,r,a,b in specs:
                    if max(gap(x,y) for x,y in zip(xy,r))<=0:violation=max(violation,float(a)-ti,ti-float(b))
        scores[w,p]=clear-10*max(0.,violation)
    return scores


def ranker(point,t,receipt,mode):
    def rank(cells,worlds):
        score=schedule_scores(cells,worlds,point,t,use_windows=mode!='geometry')
        if mode=='compatible':return compatible_cell_order(tuple(dict.fromkeys(w for w,p in cells)),tuple(dict.fromkeys(p for w,p in cells)),score,max(0,receipt-t))
        return sorted(cells,key=lambda c:-score[c])
    return rank


def run(out):
    out.mkdir(parents=True,exist_ok=False);roots=[];episodes=[];evidence=[];budget_rows=[];point=[0.,0.,0.,2.,0.,0.];t0=time.perf_counter();overlap=0;certified_paths=0
    for fam,receipt,worlds in resource_scenarios():
        bank=candidates(tuple(worlds));root=select_verified(INITIAL,worlds,tuple(worlds),0,receipt,bank)
        roots.append(dict(family=fam,receipt=receipt,status=root['status'],margin=root.get('margin'),cost=root.get('cost'),calls=root['calls'],candidate_count=len(bank)))
        for r in root['records']:evidence.append(dict(family=fam,receipt=receipt,**r))
        for mode in ('fixed','geometry','schedule','compatible'):
            kw={} if mode=='fixed' else dict(cell_ranker=ranker(point,0,receipt,mode))
            ref=select_verified(INITIAL,worlds,tuple(worlds),0,receipt,bank,**kw)
            assert ref['status']==root['status'] and ref.get('margin')==root.get('margin') and ref.get('cost')==root.get('cost')
            for b in (6,10):
                st=time.perf_counter();limited=select_verified(INITIAL,worlds,tuple(worlds),0,receipt,bank,max_checks=b,**kw)
                if limited['policy'] is not None:assert root['policy'] is not None
                budget_rows.append(dict(family=fam,receipt=receipt,mode=mode,budget=b,status=limited['status'],calls=limited['calls'],integration_calls=limited['integration_calls'],elapsed_s=time.perf_counter()-st))
        if root['policy'] is None:continue
        for true in worlds:
            engine=RollingCurve(worlds,receipt,point);x=point.copy();trace=[]
            while engine.time<4:
                k=engine.time;allowed=engine.support;paths=[p[k:] for p in candidates(allowed)]
                r=engine.plan(paths,cell_ranker=ranker(x,k,receipt,'compatible'),max_checks=0 if k==2 else None)
                if r['policy'] is None:raise AssertionError('valid inherited suffix lost')
                x,_=plant(x,r['control'],(0.,0.),r['certificate']);obs='SILENCE' if k+1<receipt else true
                post=engine.observe(k+1,x,obs);trace.append(dict(time=k,authorization=r['status'],support=allowed,control=r['control'],certified_margin=r['margin'],candidate_cost=r['cost'],native_path_checks=r['calls'],context=r['context'],certificate=r['certificate'],policy=r['policy'],policy_digest=digest(r['policy']),integration_calls=r.get('integration_calls',0),replay=r['replay'],observation=obs,post=post,endpoint=x))
            episodes.append(dict(family=fam,receipt=receipt,world=true,trace=trace,accepted=True))
            p=trace[0]['policy'][true];z=verify_path(INITIAL,p['certificates'],p['path'],true,terminal=True,world_override=worlds[true]);assert z['ok'];certified_paths+=1
            spans=z['possible_resource_intervals'];overlap+=int(any(max(Q(a),Q(c))<min(Q(b),Q(d)) for a,b in spans['r1'] for c,d in spans['r2']))
    for name,data in [('roots',roots),('episodes',episodes),('path_evidence',evidence),('budget',budget_rows)]:
        (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in data))
    budget_stats={}
    for mode in ('fixed','geometry','schedule','compatible'):
        budget_stats[mode]={}
        for b in (6,10):
            rr=[r for r in budget_rows if r['mode']==mode and r['budget']==b];budget_stats[mode][str(b)]=dict(certified=sum(r['status'].startswith('CERTIFIED') for r in rr),mean_checks=sum(r['calls'] for r in rr)/len(rr),mean_integrations=sum(r['integration_calls'] for r in rr)/len(rr),mean_elapsed_s=sum(r['elapsed_s'] for r in rr)/len(rr))
    summary=dict(scope='DECLARED_MULTI_RESOURCE_CONTINUOUS_ROLLING_NOT_GENERAL_SC',execution_schema='rampd.rolling_execution.v2',tasks=len(roots),verified=sum(r['status'].startswith('CERTIFIED') for r in roots),unknown=sum(r['status']=='UNKNOWN' for r in roots),episodes=len(episodes),cycles=sum(len(e['trace']) for e in episodes),inherited_cycles=sum(t['authorization']=='INHERITED_RESTRICTED_SUFFIX' for e in episodes for t in e['trace']),path_evidence=len(evidence),verdict_counts={v:sum(c['verdict']==v for c in evidence) for v in ('PASS','FAIL','UNKNOWN')},possible_overlap_paths=overlap,certified_root_paths=certified_paths,budget_stats=budget_stats,elapsed_s=time.perf_counter()-t0,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.jsonl')},formal_sc=False,online_allowed=False,training_allowed=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
