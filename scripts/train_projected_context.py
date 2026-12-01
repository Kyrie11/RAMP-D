#!/usr/bin/env python3
"""Real-history / declared projected response pilot. Never real CF authority.
Held-out parent families are drawn from the supplied official training split;
not a new independent WOMD test. Model-generated Ego paths are explicit queries.
"""
import argparse,hashlib,json,math,sys,copy,random
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import load_cache,file_sha
from rampd_core.datasets.collate import collate
from rampd_core.datasets.incident_response import audit_pair,paired,project
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.rea_encoder import motion_state_features
from rampd_core.learning.start_residual import StartTimeResidualAdapter,ResourceConditionedStartAdapter
from rampd_core.learning.world_context import context_only_training
from rampd_core.learning.causal_world_bridge import CausalWorldBridge
from rampd_core.learning.projected_world_context import ProjectedWorldContext
from rampd_core.learning.masked_losses import joint_nll

def load_model(run,adapter,x):
    r=json.loads((run/'training_report.json').read_text());cfg=r['settings'];w=run/'weights.pt'
    if file_sha(w)!=r['weights_sha256']:raise ValueError('checkpoint hash')
    model=FactualJointModel(cfg['d'],cfg['modes'],cfg['neighbors'],**{k:cfg.get(k,False) for k in ('motion_context','soft_gate','query_modes','local_history','anchor_cv','trajectory_modes')});model.load_state_dict(torch.load(w,weights_only=True,map_location='cpu'));model.eval().requires_grad_(False)
    raw_dim=motion_state_features(x).shape[-1];old=StartTimeResidualAdapter(cfg['d'],raw_dim,interval_average=True);old.load_state_dict(torch.load(adapter,weights_only=True,map_location='cpu'));new=ResourceConditionedStartAdapter(cfg['d'],raw_dim);nd=new.state_dict()
    for k,v in old.state_dict().items():
        if k=='step.0.weight':nd[k].zero_();nd[k][:,:v.shape[1]]=v
        else:nd[k]=v
    new.load_state_dict(nd);return model,context_only_training(new)

def make_example(row,pair,name,H=30):
    sp=pair['spec'];r=pair['runs'][name];f=r['frames'];ids=list(map(str,row['actor_ids']));cur=collate([row])['inputs'];hist=cur['history'][0,:,-1];line=np.array(sp['lane']['centerline']);arc=np.r_[0,np.linalg.norm(np.diff(line,axis=0),axis=1).cumsum()];origin=np.array(row['frame']['origin']);yaw=row['frame']['yaw'];rot=np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]]);local=(line-origin)@rot.T
    if row['source_digest']!=sp['source_digest'] or row['split']!=sp['split'] or row['ego_id']!=sp['ego_id'] or abs(float(Q(sp['cutoff']))-row['context']['decision_time_s'])>1e-7:raise ValueError('source binding')
    if not set(f[0]['state'])<=set(ids):return None
    if len(f)<H+1:return None
    if not torch.allclose(cur['dt'][0],torch.arange(1,H+1)*.1,atol=1e-6,rtol=0):raise ValueError('grid')
    length=torch.zeros(len(ids));modeled=torch.zeros(len(ids),dtype=torch.bool);offset=torch.zeros(len(ids),2);target=torch.zeros(1,len(ids),H,2);progress=torch.zeros(len(ids),H+1);speed=torch.zeros(len(ids),H+1)
    def pos(s):return np.stack([np.interp(s,arc,local[:,j]) for j in range(2)],-1)
    for v in sp['vehicles']:
        i=ids.index(v['id']);raw=hist[i,:2].numpy()@rot+origin;heading=yaw+math.atan2(float(hist[i,2]),float(hist[i,3]));ss,dist,align,u=project(line,raw,heading);vv=float(u@(hist[i,4:6].numpy()@rot))
        if abs(ss-v['s'])>2e-3 or abs(max(0,vv)-v['v'])>2e-3 or abs(float(hist[i,6])-v['length'])>2e-3:raise ValueError('projected initial state mismatch')
        ps=[ff['state'][v['id']][0] for ff in f[:H+1]];vs=[ff['state'][v['id']][1] for ff in f[:H+1]]
        if any(s<0 or s>arc[-1] for s in ps):return None
        modeled[i]=True;length[i]=v['length'];offset[i]=hist[i,:2]-torch.tensor(pos(ps[0]),dtype=torch.float32);target[0,i]=torch.tensor(pos(ps[1:]),dtype=torch.float32)+offset[i];progress[i]=torch.tensor(ps);speed[i]=torch.tensor(vs)
    cand=torch.cat((target[:,0],cur['dt'][...,None]),-1);valid=modeled[None,:,None].expand(1,-1,H).clone();valid[:,0]=False;low=(hist[:,4:6].norm(dim=-1)<1)&modeled;low[0]=False
    return dict(row=row,sp=sp,run=r,name=name,x=cur,cand=cand,target=target,valid=valid,low=low,line=torch.tensor(local,dtype=torch.float32),offset=offset,length=length,modeled=modeled,progress=progress,speed=speed,arc=arc,local=local)

def predict(bridge,e,enabled):
    ids=tuple(map(str,e['row']['actor_ids']));ws=tuple(f'm{i}' for i in range(bridge.factual.modes));ct=ProjectedWorldContext(scene_id=e['row']['scenario_id'],actor_ids=ids,world_ids=ws,cutoff=e['row']['context']['decision_time_s'],line=e['line'],offsets=e['offset'],lengths=e['length'],modeled=e['modeled'],spec=e['sp'],event=e['run']['event'],enabled=enabled)
    return bridge(e['x'],e['cand'],scene_id=e['row']['scenario_id'],actor_ids=ids,world_ids=ws,context_step=ct,cutoff=e['row']['context']['decision_time_s'],source_digest=e['row']['source_digest']),ct

def physical(e):
    from rampd_core.datasets.projected_mechanism import propagate
    ps=propagate(e['sp'],list(map(str,e['row']['actor_ids'])),e['modeled'].numpy(),e['length'].numpy(),e['progress'][:,0].numpy(),e['speed'][:,0].numpy(),e['progress'][0].numpy(),event=e['run']['event'])
    xy=np.stack([np.interp(ps,e['arc'],e['local'][:,i]) for i in range(2)],-1)+e['offset'].numpy()[:,None]
    return dict(xy=torch.tensor(xy,dtype=torch.float32)[None,None],logits=torch.zeros(1,1))

def eval_rows(bridge,examples,method):
    sums=Counter();rows=[]
    with torch.no_grad():
        for e in examples:
            if method=='physical':p=physical(e);ct=None
            else:p,ct=predict(bridge,e,method=='learned')
            m=e['valid'];tar=e['target'];n=int(m.sum());top=p['xy'][0,int(p['logits'][0].argmax())];err=(top-tar[0]).norm(dim=-1);low=m[0]&e['low'][:,None];sums['knots']+=n;sums['ade_sum']+=float(err[m[0]].sum());sums['nll_sum']+=float(joint_nll(p,tar,m,family='radial_laplace'))*n;sums['root_nll_sum']+=float(joint_nll(dict(xy=p['xy'][...,:1,:],logits=p['logits']),tar[...,:1,:],m[...,:1],family='radial_laplace'))*int(m[...,0].sum());sums['root_n']+=int(m[...,0].sum());sums['low_n']+=int(low.sum());sums['low_ade']+=float(err[low].sum())
            # Sampled 0.5m crossing; non-crossing encoded as H+1 for restricted-window error only.
            cur=e['x']['history'][0,:,-1,:2];h=top.shape[1];ix=lambda z:next((k+1 for k,v in enumerate(z) if v),h+1)
            for i in torch.where(e['low'])[0].tolist():
                a=ix((top[i]-cur[i]).norm(dim=-1)>=.5);b=ix((tar[0,i]-cur[i]).norm(dim=-1)>=.5);sums['start_n']+=1;sums['start_bin_error']+=abs(a-b);sums['start_vote_correct']+=(a<=h)==(b<=h);sums['start_positive']+=b<=h
            # Sampled occupancy on the declared projected roster, not continuous clearance.
            from rampd_core.learning.projected_world_context import ProjectedWorldContext
            ct=ct or ProjectedWorldContext(scene_id=e['row']['scenario_id'],actor_ids=tuple(map(str,e['row']['actor_ids'])),world_ids=('physical',),cutoff=e['row']['context']['decision_time_s'],line=e['line'],offsets=e['offset'],lengths=e['length'],modeled=e['modeled'],spec=e['sp'],event=e['run']['event'])
            c=e['sp']['closure'];length=e['length'];pp=[]
            for k in range(h):pp.append(ct.project(top[None,None,:,k,:])[0][0,0])
            s=torch.stack(pp,1);truth=e['progress'][:,1:];occ=lambda z:(z+length[:,None]/2>=c['start'])&(z-length[:,None]/2<=c['end']);a,b=occ(s),occ(truth);mask=e['modeled'][:,None].expand_as(a);sums['occ_n']+=int(mask.sum());sums['occ_err']+=int(((a!=b)&mask).sum());initial=occ(e['progress'][:,:1]);aa=torch.cat((initial,a),1);bb=torch.cat((initial,b),1);trans=lambda x:x[:,1:].to(torch.int8)-x[:,:-1].to(torch.int8);sums['transition_n']+=int(mask.sum());sums['transition_err']+=int(((trans(aa)!=trans(bb))&mask).sum());
            for i in torch.where(e['modeled'])[0].tolist():
                exit_ix=lambda x:ix(x[i,:-1]&~x[i,1:]);ta,tb=exit_ix(aa),exit_ix(bb)
                if tb<=h:sums['exit_n']+=1;sums['exit_bin_error']+=abs(ta-tb);sums['exit_missed']+=ta>h
            rows.append(dict(scene=e['row']['scenario_id'],variant=e['sp'].get('clock_profile','unknown'),run=e['name'],ade=float(err[m[0]].mean()),low_actors=int(e['low'].sum())))
    return dict(knots=sums['knots'],ADE=sums['ade_sum']/sums['knots'],joint_NLL=sums['nll_sum']/sums['knots'],root_first_knot_NLL=sums['root_nll_sum']/sums['root_n'],low_ADE=sums['low_ade']/sums['low_n'] if sums['low_n'] else None,low_knots=sums['low_n'],start_n=sums['start_n'],start_positive=sums['start_positive'],start_restricted_bin_MAE_s=.1*sums['start_bin_error']/sums['start_n'] if sums['start_n'] else None,start_vote_accuracy=sums['start_vote_correct']/sums['start_n'] if sums['start_n'] else None,sampled_occupancy_error=sums['occ_err']/sums['occ_n'],sampled_transition_error=sums['transition_err']/sums['transition_n'],observed_exit_n=sums['exit_n'],observed_exit_restricted_MAE_s=.1*sums['exit_bin_error']/sums['exit_n'] if sums['exit_n'] else None,missed_exits=sums['exit_missed'],rows=rows)

def main(a):
    torch.set_num_threads(1);torch.manual_seed(a.seed);random.seed(a.seed);sets,_=load_cache(a.cache);rows={r['scenario_id']:r for r in sets['training']};pairs=[];counts=Counter();seen=set();exogenous=Counter()
    for path in a.pairs:
        for line in path.open():
            p=json.loads(line);sp=p['spec'];sid=sp['family_id'];key=p['spec_sha256']
            if key in seen:continue
            seen.add(key)
            if sid not in rows:continue
            if not audit_pair(p)['ok']:raise ValueError('trace audit failed')
            # Same source model re-execution, not independent physical truth.
            fresh=paired(sp,steps=p['runs']['A']['requested_steps'])
            if fresh['runs']!=p['runs']:raise ValueError('source replay differs')
            counts['source_pairs']+=1
            for x,y in zip(p['runs']['A']['frames'],p['runs']['B']['frames']):
                if x['rule_active']!=y['rule_active'] or any(x['public'][i]['received']!=y['public'][i]['received'] for i in x['public']):raise ValueError('exogenous mismatch')
                exogenous['common_frame_checks']+=1;exogenous['local_view_differences']+=sum(x['public'][i].get('local_blocked')!=y['public'][i].get('local_blocked') for i in x['public'])
            for n in ('A','B','NO_EVENT'):
                e=make_example(rows[sid],p,n)
                if e is not None:pairs.append(e)
                else:counts['truncated_or_unbound_examples']+=1
    fam=sorted({e['row']['scenario_id'] for e in pairs},key=lambda s:hashlib.sha256(('context_holdout:'+s).encode()).hexdigest());held=set(fam[:max(1,len(fam)//4)]);tr=[e for e in pairs if e['row']['scenario_id'] not in held];va=[e for e in pairs if e['row']['scenario_id'] in held]
    if not tr or not va:raise ValueError('no disjoint families')
    model,adapter=load_model(a.run,a.adapter,tr[0]['x']);bridge=CausalWorldBridge(model,adapter);old={k:v.detach().clone() for k,v in bridge.named_parameters() if not v.requires_grad};opt=torch.optim.AdamW([v for v in adapter.parameters() if v.requires_grad],lr=.003,weight_decay=.01)
    zero=eval_rows(bridge,va,'zero');direct=eval_rows(bridge,va,'physical');initial=eval_rows(bridge,va,'learned');assert abs(initial['ADE']-zero['ADE'])<1e-6
    logs=[]
    if a.checkpoint:
        adapter.load_state_dict(torch.load(a.checkpoint,weights_only=True,map_location='cpu'))
    for ep in range(a.epochs):
        random.shuffle(tr);losses=[]
        for e in tr:
            m=e['valid']&e['low'][None,:,None]
            if not m.any():continue
            opt.zero_grad();p,_=predict(bridge,e,True);loss=joint_nll(p,e['target'],m,family='radial_laplace');loss.backward();torch.nn.utils.clip_grad_norm_([v for v in adapter.parameters() if v.requires_grad],1.);opt.step();losses.append(float(loss.detach()))
        logs.append(dict(epoch=ep+1,train_low_NLL=float(np.mean(losses)),updates=len(losses)));print(logs[-1],flush=True)
    assert all(torch.equal(v,dict(bridge.named_parameters())[k]) for k,v in old.items());learned=eval_rows(bridge,va,'learned');a.output.mkdir(parents=True,exist_ok=False);torch.save(adapter.state_dict(),a.output/'context_adapter.pt');report=dict(scope='REAL_HISTORY_CACHE_BOUND_DECLARED_PROJECTED_SUBSCENE_DIAGNOSTIC_NOT_REAL_CF',seed=a.seed,epochs=a.epochs,counts=dict(counts),exogenous=dict(exogenous),families=len(fam),heldout_families=sorted(held),train_examples=len(tr),heldout_examples=len(va),train_low_examples=sum(bool(e['low'].any()) for e in tr),results=dict(zero=zero,physical=direct,learned=learned),logs=logs,old_parameters_unchanged=True,weights_sha256=file_sha(a.output/'context_adapter.pt'),raw_map_replay_not_available=True,diagnostic_adapter_fit_only=True,input_pair_sha256={str(p.resolve()):file_sha(p) for p in a.pairs},factual_weights_sha256=file_sha(a.run/'weights.pt'),initial_adapter_sha256=file_sha(a.adapter),resumed_checkpoint_sha256=file_sha(a.checkpoint) if a.checkpoint else None,root_nll_is_first_knot_not_teacher_forced_all_steps=True,real_world_training_allowed=False,formal_sc=False,full_joint_training_allowed=False)
    (a.output/'summary.json').write_text(json.dumps(report,indent=2));print({k:{m:v for m,v in x.items() if m!='rows'} for k,x in report['results'].items()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True);p.add_argument('--pairs',type=Path,nargs='+',required=True);p.add_argument('--checkpoint',type=Path);p.add_argument('--seed',type=int,default=7);p.add_argument('--epochs',type=int,default=3);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
