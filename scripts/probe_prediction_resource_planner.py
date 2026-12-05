#!/usr/bin/env python3
"""Connect actual checkpoint inference to the declared continuous planner.
Hypothesis inputs are constructed from the full PUBLIC declared support, not
from the realized world. Not real sensor observations or real-world SC.
"""
import argparse,copy,hashlib,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.persistent_actor_modes import PersistentActorModes
from rampd_core.learning.joint_response_rollout import JointResponseRollout
from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
from rampd_core.learning.public_cell_order import compatible_cell_order
from rampd_core.rolling_curve_planner import RollingCurve,select_verified
from rampd_core.curved_branch_reference import INITIAL,ROAD,GEOM,digest
from rampd_core.continuous_resource_contract import resource_specs
from probe_continuous_resource_bridge import resource_scenarios,schedule_scores
from probe_rolling_curve_planner import candidates
from replay_curved_execution import plant


def load_models(p,f,run=None,neighbors=16):
    def receipt(root,kind):
        r=json.loads((root/'summary.json').read_text());e=next(z for z in r['results'] if z['kind']==kind and z['seed']==7);ck=root/(kind+'_7.pt');h=hashlib.sha256(ck.read_bytes()).hexdigest()
        if h!=e['checkpoint_sha256']:raise ValueError('checkpoint hash')
        return r,e,torch.load(ck,map_location='cpu',weights_only=True),h
    pr,pe,ps,ph=receipt(p,'local_response');fr,fe,fs,fh=receipt(f,'geometry_joint_response')
    if pr['base_binding']!=fr['base_binding'] or pr['cache_summary_sha256']!=fr['cache_summary_sha256']:raise ValueError('checkpoint lineage')
    # Local archived weights lack the original cache/run. Bind every embedded
    # base tensor; original report settings may be supplied on server.
    settings=dict(d=64,modes=3,neighbors=neighbors,motion_context=True,local_history=True)
    bs={k[5:]:v for k,v in ps.items() if k.startswith('base.')}
    if run is not None:
        report=json.loads((run/'training_report.json').read_text());ck=run/'weights.pt';raw=hashlib.sha256(ck.read_bytes()).hexdigest()
        if raw!=report['weights_sha256'] or raw!=pr['base_binding']:raise ValueError('original base binding')
        s=report['settings'];settings={k:s[k] for k in ('d','modes','neighbors')};settings.update({k:s.get(k,False) for k in ('motion_context','local_history','soft_gate','query_modes','anchor_cv','trajectory_modes')});q=torch.load(ck,map_location='cpu',weights_only=True)
        if set(q)!=set(bs) or any(not torch.equal(q[k],bs[k]) for k in q):raise ValueError('base checkpoint tensor identity')
    base=FactualJointModel(**settings);base.load_state_dict(bs);pm=PersistentActorModes(copy.deepcopy(base),local_modes=pr['local_modes'],motion_basis=pr.get('motion_basis','legacy_additive'));pm.load_state_dict(ps);fm=JointResponseRollout(copy.deepcopy(base));fm.load_state_dict(fs)
    return base,pm,fm,dict(base_binding=pr['base_binding'],persistent=ph,feedback=fh,settings=settings,original_file_verified=run is not None,base_tensors=len(bs)),pe['groups']


def nominal_centers(point,path,H):
    # Midpoint integration of piecewise constant controls, ranking only.
    x,y,h,v,a,d=map(float,point);out=[];dt=.01
    for j in range(H*10):
        u=path[j//100];jerk,sr=u;vm=v+a*dt/2+jerk*dt*dt/8;dm=d+sr*dt/2;dh=vm/2.8*math.tan(dm)*dt
        x+=vm*math.cos(h+dh/2)*dt;y+=vm*math.sin(h+dh/2)*dt;h+=dh;v+=a*dt+jerk*dt*dt/2;a+=jerk*dt;d+=sr*dt
        if (j+1)%10==0:out.append((x+GEOM.center_offset_x_m*math.cos(h),y+GEOM.center_offset_x_m*math.sin(h),(j+1)*dt))
    return out


def hypothesis_inputs(world,point,t,public_history,H):
    if world.get('obstacle_velocity') is not None:raise ValueError('static hypothesis only')
    # Explicit rear-axle -> bounding-box-center -> ego-local frame transform.
    x,y,h,v,a,d=point;cx=x+GEOM.center_offset_x_m*math.cos(h);cy=y+GEOM.center_offset_x_m*math.sin(h);c,s=math.cos(h),math.sin(h)
    def local(px,py):return [c*(px-cx)+s*(py-cy),-s*(px-cx)+c*(py-cy)]
    def hist(state,dt):
        x,y,a,v,_,_=state;return local(x+GEOM.center_offset_x_m*math.cos(a),y+GEOM.center_offset_x_m*math.sin(a))+[math.sin(a-h),math.cos(a-h),v*math.cos(a-h),v*math.sin(a-h),GEOM.length_m,GEOM.width_m,dt,1.]
    ego=[];other=[];r=world['obstacle'];ox,oy=(sum(z)/2 for z in r);L,W=(z[1]-z[0] for z in r)
    for k in range(-10,1):
        tm=t+k/10;state=public_history.get(round(tm,6))
        ego.append(hist(state,k/10) if state is not None else [0.]*10);other.append(local(ox,oy)+[-s,c,0.,0.,L,W,k/10,1.])
    # Other actor is a declared hypothetical rectangle, not a detection.
    if ego[-1][-1]!=1:raise ValueError('current public state')
    maps=[];polys={}
    def seg(a,b,kind):
        a,b=local(*a),local(*b);z=[0.]*8;z[kind]=1.;maps.append(a+b+[(a[0]+b[0])/2,(a[1]+b[1])/2,0.,0.]+z)
    for yy in ROAD[1]:seg((ROAD[0][0],yy),(ROAD[0][1],yy),2)
    seg((ROAD[0][0],0),(ROAD[0][1],0),0)
    for rid,(xx,yy),_,_ in resource_specs(world,ROAD):
        p=[(xx[0],yy[0]),(xx[1],yy[0]),(xx[1],yy[1]),(xx[0],yy[1])];polys[rid]=[local(*z) for z in p]
        for a,b in zip(p,p[1:]+p[:1]):seg(a,b,4)
    X=dict(history=torch.tensor([[ego,other]]),category=torch.tensor([[[1.,0,0,0,0]]*2]),map=torch.tensor([maps]),actor_mask=torch.ones(1,2,dtype=torch.bool),map_mask=torch.ones(1,len(maps),dtype=torch.bool),dt=torch.arange(1,H+1,dtype=torch.float32)[None]/10)
    return X,polys,local


def ranker(cycle,point,t,receipt,public_history,mode,stats,max_paths=None):
    def rank(cells,worlds):
        allpaths=tuple(dict.fromkeys(p for w,p in cells));support=tuple(dict.fromkeys(w for w,p in cells));H=min(30,(4-t)*10);fallback=list(cells);paths=allpaths
        if max_paths is not None and len(allpaths)>max_paths:
            cheap=schedule_scores(cells,worlds,point,t);fallback=compatible_cell_order(support,allpaths,cheap,max(0,receipt-t));paths=tuple(dict.fromkeys(p for w,p in fallback))[:max_paths]
        nom={p:nominal_centers(point,p,H) for p in paths};scores={} 
        for w in support:
            X,polys,local=hypothesis_inputs(worlds[w],point,t,public_history,H);cs={p:torch.tensor([[local(x,y)+[tt] for x,y,tt in nom[p]]],dtype=torch.float32) for p in paths};r,work=cycle.score(X,cs,polys,improved=mode in ('B','D'));stats.append(work)
            for p in paths:scores[w,p]=r[p]['score']
        if mode in ('C','D'):ordered=compatible_cell_order(support,paths,scores,max(0,receipt-t))
        else:ordered=sorted(((w,p) for p in paths for w in support),key=lambda z:-sum(scores[w,z[1]] for w in support)/len(support))
        # Non-task baseline uses the mean score over public hypotheses; it
        # never uses the hidden realized world or removes a verifier world.
        seen=set(ordered);return ordered+[c for c in fallback if c not in seen]
    return rank


def run(a):
    if a.max_scored_paths is not None and a.max_scored_paths<1:raise ValueError('positive scored-path budget')
    torch.set_num_threads(1);b,p,f,identity,groups=load_models(a.persistent_run,a.feedback_run,a.factual_run,a.neighbors);cycle=ResourcePredictionCycle(b,p,f,draws=a.draws,groups=groups);a.output.mkdir(parents=True,exist_ok=False);rows=[];episodes=[];pt=[0.,0.,0.,2.,0.,0.];prior={round(i/10,6):[i/5,0.,0.,2.,0.,0.] for i in range(-10,1)}
    for fam,receipt,worlds in resource_scenarios():
        bank=candidates(tuple(worlds));ref=select_verified(INITIAL,worlds,tuple(worlds),0,receipt,bank)
        for mode in ('fixed','A','B','C','D'):
            work=[];kw={} if mode=='fixed' else dict(cell_ranker=ranker(cycle,pt,0,receipt,prior,mode,work,a.max_scored_paths));st=time.perf_counter();r=select_verified(INITIAL,worlds,tuple(worlds),0,receipt,bank,max_checks=a.budget,**kw);assert r['policy'] is None or ref['policy'] is not None
            rows.append(dict(family=fam,receipt=receipt,mode=mode,status=r['status'],reference=ref['status'],margin=r.get('margin'),checks=r['calls'],integrations=r['integration_calls'],elapsed_s=time.perf_counter()-st,score_s=sum(z['elapsed_s'] for z in work),encoder_calls=sum(z['encoder_calls'] for z in work),proposal_worlds=sum(z['unique_worlds'] for z in work),selection_work=r.get('selection_work'),policy=r['policy'],replay=r.get('replay',[]),reference_best_margin=ref.get('best_certified_margin'),context=None if r['policy'] is None else digest(r['policy'])))
        # One nontrivial family for actual rolling inference under all variants.
        if a.root_only or fam!='resource_curve_1' or receipt!=1 or ref['policy'] is None:continue
        for mode in ('A','B','C','D'):
            for true in worlds:
                engine=RollingCurve(worlds,receipt,pt);x=pt.copy();history=copy.deepcopy(prior);trace=[]
                while engine.time<4:
                    k=engine.time;work=[];paths=[p[k:] for p in bank];rr=engine.plan(paths,cell_ranker=ranker(cycle,x,k,receipt,history,mode,work,a.max_scored_paths),max_checks=0 if k==2 else None)
                    if rr['policy'] is None:break
                    x,_=plant(x,rr['control'],(0.,0.),rr['certificate']);obs='SILENCE' if k+1<receipt else true;post=engine.observe(k+1,x,obs);history[float(k+1)]=x
                    trace.append(dict(time=k,authorization=rr['status'],support=list(rr['policy']),control=rr['control'],policy_digest=digest(rr['policy']),post=post,endpoint=x,certificate=rr['certificate'],policy=rr['policy'],context=rr['context'],observation=obs,replay=rr['replay'],integration_calls=rr['integration_calls'],native_path_checks=rr['calls'],encoder_calls=sum(z['encoder_calls'] for z in work),score_s=sum(z['elapsed_s'] for z in work)))
                episodes.append(dict(family=fam,receipt=receipt,mode=mode,world=true,trace=trace,accepted=engine.time==4))
    for name,r in [('roots',rows),('episodes',episodes)]: (a.output/(name+'.jsonl')).write_text(''.join(json.dumps(z,allow_nan=False)+'\n' for z in r))
    summary=dict(scope='REAL_CHECKPOINT_DECLARED_HYPOTHESIS_NUMERIC_PLANNER_NOT_REAL_SENSOR_OR_SC',weights=identity,budget=a.budget,draws=a.draws,max_scored_paths=a.max_scored_paths,root_only=a.root_only,roots=len(rows),episodes=len(episodes),accepted=sum(z['accepted'] for z in episodes),cycles=sum(len(z['trace']) for z in episodes),root_metrics={m:dict(certified=sum(z['status'].startswith('CERTIFIED') for z in rows if z['mode']==m),mean_elapsed_s=sum(z['elapsed_s'] for z in rows if z['mode']==m)/8,mean_score_s=sum(z['score_s'] for z in rows if z['mode']==m)/8,mean_integrations=sum(z['integrations'] for z in rows if z['mode']==m)/8,encoder_calls=sum(z['encoder_calls'] for z in rows if z['mode']==m),proposal_worlds=sum(z['proposal_worlds'] for z in rows if z['mode']==m)) for m in ('fixed','A','B','C','D')},hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.glob('*.jsonl')},formal_sc=False,training_allowed=False,online_allowed=False);(a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--persistent-run',type=Path,required=True);p.add_argument('--feedback-run',type=Path,required=True);p.add_argument('--factual-run',type=Path);p.add_argument('--neighbors',type=int,default=16);p.add_argument('--draws',type=int,default=8);p.add_argument('--budget',type=int,default=6);p.add_argument('--max-scored-paths',type=int);p.add_argument('--root-only',action='store_true');p.add_argument('--output',type=Path,required=True);run(p.parse_args())
