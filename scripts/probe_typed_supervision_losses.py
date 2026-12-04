#!/usr/bin/env python3
"""Actual scoped loss/gradient smoke. No shared production encoder or promotion.
Finite, protocol and simulator labels train separate small diagnostic modules.
"""
import argparse,json,hashlib,sys
from pathlib import Path
from collections import Counter
from fractions import Fraction
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.supervision_objectives import (joint_term,occupancy_term,causal_response_term,marked_term,viability_term,margin_bound_term,deadline_term)

def load(root):
    s=json.loads((root/'summary.json').read_text());p=root/'typed.jsonl'
    if s['scope']!='TYPED_REVIEW_ONLY_NOT_PRODUCTION_TRAINING' or hashlib.sha256(p.read_bytes()).hexdigest()!=s['sha256'] or s['production_training_allowed'] is not False:raise ValueError('typed receipt')
    rows=[];fam={};keys=set()
    for r in map(json.loads,p.read_text().splitlines()):
        if r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}) or r['schema']!='rampd.typed_review.v1' or any(r[k] is not False for k in ('production_training_allowed','online_allowed','formal_sc')):raise ValueError('typed row')
        if fam.setdefault(r['family'],r['split'])!=r['split'] or r['digest'] in keys:raise ValueError('split or duplicate')
        keys.add(r['digest']);rows.append(r)
    if len(rows)!=s['rows'] or dict(Counter(r['route'] for r in rows))!=s['routes']:raise ValueError('count mismatch')
    return rows

def tensor(x,dtype=torch.float32):return torch.tensor(x,dtype=dtype)
def model(x,n):return nn.Sequential(nn.Linear(x.shape[-1],32),nn.SiLU(),nn.Linear(32,n))
def metrics(terms):return {k:dict(loss=None if v.value is None else float(v.value.detach()),denominator=v.denominator,semantic=v.semantic) for k,v in terms.items()}
def train(net,fn,steps,*,routing='sum',motion=False):
    from rampd_core.learning.gradient_contract import audited_step
    before=metrics(fn());opt=torch.optim.AdamW(net.parameters(),lr=.003);logs=[]
    for _ in range(steps):
        terms=fn();logs.append(audited_step(net,opt,terms,shared=list(net.parameters()) if motion else list(net[0].parameters()),routing=routing,clip=5.))
    gn=[r['pre_clip_norm'] for r in logs];pairs={}
    for r in logs:
        for k,v in r['cosines'].items():
            if v is not None:pairs.setdefault(k,[]).append(v)
    return dict(before=before,after=metrics(fn()),updates=steps,gradient_norm_first=gn[0],gradient_norm_last=gn[-1],gradient_norm_max=max(gn),clipped_updates=sum(r['clipped'] for r in logs),nonzero_gradient_updates=sum(g>0 for g in gn),shared_gradient_pairs={k:dict(samples=len(v),negative=sum(x<0 for x in v),mean=sum(v)/len(v)) for k,v in pairs.items()},routing=routing,gradient_trace=logs)

def run(a):
    torch.set_num_threads(1);torch.manual_seed(a.seed);rows=load(a.source);res={}
    def sel(route,split):return [r for r in rows if r['route']==route and r['split']==split]
    def feat(i,cmd):return [v/10 for knot in i['history'][::5] for actor in knot for v in actor]+list(cmd)+[i['dt']]
    def motion(split):
        rr=sel('joint_occupancy',split);cc=sel('causal_pair',split);X=tensor([feat(r['inputs'],r['inputs']['candidate_command']) for r in rr]);Y=tensor([r['targets']['xy'] for r in rr]);known=tensor([r['targets']['xy_known'] for r in rr],torch.bool);occ=tensor([r['targets']['sampled_occupancy'] for r in rr],torch.bool);om=tensor([r['targets']['occupancy_known'] for r in rr],torch.bool);lo=tensor([r['inputs']['relative_resource'][0]-r['inputs']['vehicle_length_m']/2 for r in rr])[:,None,None];hi=tensor([r['inputs']['relative_resource'][1]+r['inputs']['vehicle_length_m']/2 for r in rr])[:,None,None]
        lookup={r['source']:j for j,r in enumerate(rr)};ia=[lookup[r['source']+':A'] for r in cc];ib=[lookup[r['source']+':B'] for r in cc];cm=tensor([r['targets']['known'] for r in cc],torch.bool)
        if not torch.allclose(Y[ib,1:]-Y[ia,1:],tensor([r['targets']['delta'] for r in cc]),atol=1e-5,rtol=0):raise ValueError('pair target mismatch')
        return X,Y,known,occ,om,lo,hi,ia,ib,cm
    tr=motion('training');va=motion('validation');H=tr[1].shape[2];net=model(tr[0],3*H)
    def motion_terms(d):
        X,Y,m,occ,om,lo,hi,ia,ib,cm=d;px=net(X).reshape(-1,3,H)*10;xy=torch.stack([px,torch.zeros_like(px)],-1);pred={'xy':xy[:,None],'logits':px.new_zeros((len(X),1))};logit=torch.minimum(px-lo,hi-px)
        return dict(joint=joint_term(pred,Y,m,m,sigma=1.),occupancy=occupancy_term(logit,occ,om,om),causal=causal_response_term(xy[ia,1:],xy[ib,1:],Y[ia,1:],Y[ib,1:],cm,cm))
    @torch.no_grad()
    def resource_metrics(d,split):
        X,Y,m,occ,om,lo,hi,ia,ib,cm=d
        px=net(X).reshape(-1,3,H)*10;xy=torch.stack([px,torch.zeros_like(px)],-1);hard=(px>=lo)&(px<=hi)
        anchors=tensor([r['targets']['anchor_occupied'] for r in sel('joint_occupancy',split)],torch.bool)
        rr={};dt=sel('joint_occupancy',split)[0]['inputs']['dt']
        # Only use complete sampled contact traces for event-time evaluation.
        complete=om.all(-1);g=torch.cat([anchors[...,None],occ],-1);p=torch.cat([anchors[...,None],hard],-1)
        for name,truth,pred in [('enter',~g[...,:-1]&g[...,1:],~p[...,:-1]&p[...,1:]),('exit',g[...,:-1]&~g[...,1:],p[...,:-1]&~p[...,1:])]:
            a=truth.any(-1)&complete;b=pred.any(-1)&complete;both=a&b
            indices=torch.arange(1,H+1);ti=torch.where(truth,indices,H+1).amin(-1);pi=torch.where(pred,indices,H+1).amin(-1)
            rr[name]=dict(known_complete=int(complete.sum()),true_events=int(a.sum()),pred_events=int(b.sum()),TP=int(both.sum()),FP=int((b&~a).sum()),FN=int((a&~b).sum()),matched_time_MAE_s=float((pi[both]-ti[both]).float().abs().mean()*dt) if both.any() else None)
        return dict(ADE_m=float((xy-Y).norm(dim=-1)[m].mean()),sampled_contact_errors=int(((hard!=occ)&om).sum()),sampled_contact_known=int(om.sum()),events=rr)
    resource_before=resource_metrics(va,'validation')
    res['simulator_shared_motion']=train(net,lambda:motion_terms(tr),a.steps,routing=a.routing,motion=True);res['simulator_shared_motion']['heldout']=metrics(motion_terms(va));res['simulator_shared_motion']['resource_before']=resource_before;res['simulator_shared_motion']['resource_after']=resource_metrics(va,'validation');res['simulator_shared_motion']['families']={'train':2,'validation':1};res['simulator_shared_motion']['note']='one-mode diagnostic only, not FactualJointModel or real drivers' 
    # Deterministic protocol fixture: each feature is conditional world evidence
    # at or before the step, not realized next command/message. No independent split.
    rr=sel('event_observation','plumbing_only');ids=('ego','A','B','C');directions={'RED':1,'A':2,'B':3}
    def onehot(mark):return [float(k==mark) for k in range(4)]
    def mark(msg):return 0 if msg is None else directions[msg['direction']]
    def pf(r):
        i=r['inputs'];p=i['prior_controller'];x=[i['step']/30,p['command']['version']/10,p['empty_ticks']/3,p['green_age']/6,float(p['confirmed']),float(p['target']=='A'),float(i['prior_sweep'] is True),float(i['prior_sweep'] is not None)]+onehot(mark(p['command']))+[float(i['current_occupancy'][k]) for k in ids]
        for k in ids:x+=onehot(mark(i['prior_messages'][k]))+[i['delivery_delay'][k]/2]
        return x
    X=tensor([pf(r) for r in rr]);E=tensor([r['targets']['event_mark'] for r in rr],torch.long);O=tensor([[r['targets']['declared_message_delivery'][k] for k in ids] for r in rr],torch.long);net=model(X,20)
    def protocol_terms():
        l=net(X);ev=l[:,:4].log_softmax(-1);ob=l[:,4:].reshape(-1,4,4).log_softmax(-1);em=torch.ones_like(E,dtype=torch.bool);om=torch.ones_like(O,dtype=torch.bool)
        return dict(event=marked_term(ev,nn.functional.one_hot(E,4).bool(),em,em,head='event'),observation=marked_term(ob,nn.functional.one_hot(O,4).bool(),om,om,head='observation'))
    res['declared_protocol']=train(net,protocol_terms,a.steps,routing=a.routing);res['declared_protocol']['event_marks']=dict(Counter(E.tolist()));res['declared_protocol']['message_marks']=dict(Counter(O.flatten().tolist()));res['declared_protocol']['note']='same deterministic fixture; no calibration or sensor detection'
    # Finite task-level targets: independent of candidate path classifications.
    def finite(split):
        r=sel('finite_task',split);v=tensor([x['targets']['viability'] for x in r],torch.long);d=tensor([x['targets']['wait_remaining'] if x['targets']['wait_remaining'] is not None else 0. for x in r]);m=tensor([x['targets']['wait_remaining'] is not None for x in r],torch.bool);return tensor([x['inputs']['features'] for x in r]),v,d,m
    tr=finite('training');va=finite('validation');net=model(tr[0],2)
    def finite_terms(d):
        x,v,t,m=d;z=net(x);p=nn.functional.softplus(z[:,1]);return dict(viability=viability_term(z[:,0],v,torch.ones_like(v,dtype=torch.bool)),deadline_restricted_wait=deadline_term(p,t,t,m,m,torch.ones_like(m)))
    res['finite_task']=train(net,lambda:finite_terms(tr),a.steps,routing=a.routing);res['finite_task']['heldout']=metrics(finite_terms(va))
    def native_feat(i):
        w=i['hypothesis'];return [z/12 for ab in w['obstacle'] for z in ab]+[z for ab in w.get('obstacle_velocity',[[0.,0.],[0.,0.]]) for z in ab]+[float(Fraction(w['opens']))]+[u[1]*10 for u in i['candidate']]
    def native(split):
        rr=sel('native_candidate',split);X=tensor([native_feat(r['inputs']) for r in rr]);v=tensor([-1 if r['targets']['candidate_viability'] is None else r['targets']['candidate_viability'] for r in rr],torch.long);y=tensor([[r['targets']['component_lower'][k] if r['targets']['component_lower'] is not None else 0. for k in ('road','collision','friction')] for r in rr]);m=(v==1)[:,None].expand_as(y);return X,v,y,m
    tr=native('training');va=native('validation');net=model(tr[0],4)
    def native_terms(d):
        X,v,y,m=d;z=net(X);return dict(candidate_viability=viability_term(z[:,0],v,torch.ones_like(v,dtype=torch.bool)),margin=margin_bound_term(z[:,1:],y,m,torch.ones_like(m)))
    res['native_candidate']=train(net,lambda:native_terms(tr),a.steps,routing=a.routing);res['native_candidate']['heldout']=metrics(native_terms(va));res['native_candidate']['note']='component lower-bound regression only; not task viability or optimal continuation margin'
    # Explicit prefix-grid interval route, separate from wait/defer quantities.
    rr=sel('native_prefix_grid','training');vv=sel('native_prefix_grid','validation')
    def pref(r):
        i=r['inputs'];return [float(i['receipt'])/4]+[v/12 for w in i['worlds'].values() for ab in w['obstacle'] for v in ab]
    def prefdata(r):
        x=tensor([pref(z) for z in r]);m=tensor([z['targets']['lower'] is not None for z in r],torch.bool);l=tensor([z['targets']['lower'] or 0 for z in r]);u=tensor([z['targets']['upper'] or 0 for z in r]);return x,m,l,u
    tr=prefdata(rr);va=prefdata(vv);net=model(tr[0],1)
    def pterms(d):
        X,m,l,u=d;z=net(X).flatten().sigmoid()*4;return dict(deadline_prefix_grid=deadline_term(z,l,u,m,m,torch.ones_like(m)))
    res['native_prefix_grid']=train(net,lambda:pterms(tr),a.steps,routing=a.routing);res['native_prefix_grid']['heldout']=metrics(pterms(va))
    s=dict(scope='ALL_EIGHT_SCOPED_LOSS_PLUMBING_NOT_PRODUCTION_REA',source_sha256=hashlib.sha256((a.source/'typed.jsonl').read_bytes()).hexdigest(),results=res,real_detection_loss_masked=True,general_deferral_loss_masked=True,production_training_allowed=False,formal_sc=False,online_allowed=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(s,indent=2,allow_nan=False));print({k:v['after'] for k,v in res.items()})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=25);p.add_argument('--seed',type=int,default=7);p.add_argument('--routing',choices=['sum','protect_primary'],default='sum');run(p.parse_args())
