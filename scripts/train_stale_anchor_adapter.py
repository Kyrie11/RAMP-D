#!/usr/bin/env python3
"""Scoped frozen-base adapter smoke. CARLA arms or existing WOMD factual cache.
WOMD cache has only observed history; ages exceeding history are not fabricated.
Logged ego future is the explicit offline query; no counterfactual claim.
"""
import argparse,hashlib,json,math,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.learning.stale_anchor_adapter import StaleAnchorAdapter,mask_cached_history
from rampd_core.learning.public_track_inputs import build_track_inputs,build_estimated_anchor_inputs,local_candidate
from rampd_core.learning.persistent_public_tracks import PublicTrackRegistry
from rampd_core.learning.masked_losses import joint_nll
from rampd_core.datasets.factual_dataset import iter_cache_rows,file_sha
from rampd_core.datasets.collate import collate
from probe_prediction_resource_planner import load_models

def carla_rows(source):
    p=source/'state_logs.json';d=json.loads(p.read_text());s=json.loads((source/'summary.json').read_text());assert file_sha(p)==s['sha256'] and not d['cleanup_errors'] and d['scope']=='CARLA_PHYSICS_ORACLE_STATE_NOT_PUBLIC_PERCEPTION'
    # Predeclare held-out entire control profiles; exclude repeated pulse_AA.
    val={'ack_brake','reverse_reentry','turn'};sets={'training':[],'validation':[]}
    for ep in d['episodes']:
        arm=ep['arm'];fs=ep['frames']
        if arm=='pulse_AA':continue
        for k in (30,50,90,130,170):
            if k+30>=len(fs):continue
            t=fs[k]['time_s'];full=fs[k-10:k+1];x,m=build_track_inputs(full,'ego',d['map_segments'],mode='ORACLE_STATE_BASELINE',cutoff_time_s=t);ex,ey=m['origin'];h=m['yaw'];c,si=math.cos(h),math.sin(h);C=local_candidate([(ex,ey,(j+1)/10) for j in range(30)],m,x['dt']);Y=torch.zeros(1,2,30,2);valid=torch.zeros(1,2,30,dtype=torch.bool);i=m['actor_ids'].index('target')
            for j,f in enumerate(fs[k+1:k+31]):
                q=next(a['state'] for a in f['actors'] if a['id']=='target');dx,dy=q[0]-ex,q[1]-ey;Y[0,i,j]=torch.tensor([c*dx+si*dy,-si*dx+c*dy]);valid[0,i,j]=True
            for age in (2,15):
                reg=PublicTrackRegistry();pack=[];pub=[]
                for j,f in enumerate(fs[:k+1]):
                    actors=[]
                    for a in f['actors']:
                        if a['id']=='target' and j>k-age:continue
                        actors.append(a);pack.append(dict(actor=a,source_time_s=f['time_s'],received_time_s=f['time_s'],channel='EGO_LOCALIZATION' if a['id']=='ego' else 'DECLARED_VISIBILITY'))
                    if j>=k-10:pub.append(dict(time_s=f['time_s'],actors=actors))
                reg.update(pack,t);xx,mm=build_estimated_anchor_inputs(pub,'ego',d['map_segments'],reg.snapshot(),cutoff_time_s=t,mode='TRACKED_PUBLIC');assert m['actor_ids']==mm['actor_ids'];sets['validation' if arm in val else 'training'].append((xx,C,Y,valid,x['history'][:,:,-1],x,arm,age))
    return sets,dict(scope='CARLA_ONE_SITE_HELD_OUT_CONTROL_PROFILES_REVIEW_ONLY',source_sha256=s['sha256'])

def cache_rows(source,limit):
    sets={'training':[],'validation':[]};counts={k:0 for k in sets}
    # Exhaust the authenticated iterator even when keeping only bounded rows.
    for split,r in iter_cache_rows(source):
        if counts[split]>=limit:continue
        b=collate([r]);x=b['inputs'];counts[split]+=1
        for age in (2,5,8):
            if age>=x['history'].shape[2]:continue
            xx=mask_cached_history(x,age);m=xx['anchor_is_estimate'];valid=b['valid']&m[...,None]
            if valid.any():sets[split].append((xx,b['candidate'],b['target'],valid,x['history'][:,:,-1],x,r['scenario_id'],age))
    return sets,dict(scope='WOMD_CACHE_CONTROLLED_MISSINGNESS_FIXED_COHORT_NOT_REAL_OCCLUSION',cache_summary_sha256=file_sha(source/'summary.json'),scene_counts=counts)

@torch.no_grad()
def eval_rows(base,adapter,rows):
    res={};exact=0
    for x,C,Y,v,cur,normal,group,age in rows:
        key=str(age/10);a=res.setdefault(key,dict(n=0,anchor_cv=0.,anchor_adapter=0.,ade_cv=0.,ade_base=0.,ade_adapter=0.,nll_base=0.,nll_adapter=0.,knots=0,actors=0));m=x['anchor_is_estimate'];z=adapter(x);p=base(x,C);q=base(z,C);n=int(v.sum());na=int(m.sum());cv=x['anchor_state'][...,:2,None].transpose(-1,-2)+x['anchor_state'][:,:,None,4:6]*x['dt'][:,None,:,None]
        def err(o):return float((((o['xy']-Y[:,None]).norm(dim=-1)*v[:,None]).sum((2,3))*o['logits'].softmax(-1)).sum())
        a['n']+=1;a['knots']+=n;a['actors']+=na;a['anchor_cv']+=float((x['anchor_state'][...,:2]-cur[...,:2]).norm(dim=-1)[m].sum());a['anchor_adapter']+=float((z['anchor_state'][...,:2]-cur[...,:2]).norm(dim=-1)[m].sum());a['ade_cv']+=float(((cv-Y).norm(dim=-1)*v).sum());a['ade_base']+=err(p);a['ade_adapter']+=err(q);a['nll_base']+=float(joint_nll(p,Y,v,family='radial_laplace'))*n;a['nll_adapter']+=float(joint_nll(q,Y,v,family='radial_laplace'))*n
        b=base(normal,C);bb=base(adapter(normal),C);exact+=torch.equal(b['xy'],bb['xy']) and torch.equal(b['logits'],bb['logits'])
    for a in res.values():
        for k in ('anchor_cv','anchor_adapter'):a[k]/=a['actors']
        for k in ('ade_cv','ade_base','ade_adapter','nll_base','nll_adapter'):a[k]/=a['knots']
    return dict(ages=res,normal_exact=exact,queries=len(rows))

def run(a):
    torch.set_num_threads(1);base,_,_,receipt,_=load_models(a.persistent_run,a.feedback_run,a.factual_run);base.eval();base.requires_grad_(False);sets,scope=cache_rows(a.cache,a.limit) if a.cache else carla_rows(a.carla)
    if not all(sets.values()) or {r[6] for r in sets['training']}&{r[6] for r in sets['validation']}:raise ValueError('group split')
    a.output.mkdir(parents=True,exist_ok=False);runs=[]
    for seed in (7,17,27):
        torch.manual_seed(seed);net=StaleAnchorAdapter();opt=torch.optim.AdamW(net.parameters(),lr=.002);before=eval_rows(base,net,sets['validation']);rng=random.Random(seed);maxgrad=0.;updates=0
        for epoch in range(a.epochs):
            order=list(range(len(sets['training'])));rng.shuffle(order)
            for j in order:
                x,C,Y,v,cur,_,_,_=sets['training'][j];m=x['anchor_is_estimate'];z=net(x);p=base(z,C);loss=torch.nn.functional.smooth_l1_loss(z['anchor_state'][...,:2][m],cur[...,:2][m])+ .1*torch.nn.functional.smooth_l1_loss(z['anchor_state'][...,4:6][m],cur[...,4:6][m])+.2*joint_nll(p,Y,v,family='radial_laplace');opt.zero_grad();loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True));maxgrad=max(maxgrad,gn);opt.step();updates+=1
        after=eval_rows(base,net,sets['validation']);ck=a.output/f'adapter_{seed}.pt';torch.save(net.state_dict(),ck);runs.append(dict(seed=seed,before=before,after=after,updates=updates,max_grad=maxgrad,checkpoint_sha256=file_sha(ck)))
    report=dict(**scope,weights=receipt,runs=runs,training_queries=len(sets['training']),validation_queries=len(sets['validation']),training_allowed=False,promotion_allowed=False);(a.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));print([(r['seed'],r['after']) for r in runs])
if __name__=='__main__':
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--cache',type=Path);g.add_argument('--carla',type=Path);p.add_argument('--persistent-run',type=Path,required=True);p.add_argument('--feedback-run',type=Path,required=True);p.add_argument('--factual-run',type=Path);p.add_argument('--epochs',type=int,default=5);p.add_argument('--limit',type=int,default=50);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
