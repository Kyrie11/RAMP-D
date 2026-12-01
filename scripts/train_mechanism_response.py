#!/usr/bin/env python3
"""Replay-bound declared free-rollout fit. Family split; no actual future
other-actor states at inference; supplied Ego progress is a fixed query."""
import argparse,json,sys,hashlib,random
from pathlib import Path
from fractions import Fraction as Q
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.incident_response import audit_pair,paired
from rampd_core.learning.mechanism_response import MechanismResidual
from rampd_core.datasets.factual_dataset import file_sha

def load(paths,H):
    rows=[];seen=set();rejected=0
    for path in paths:
        for line in path.open():
            p=json.loads(line);sp=p['spec'];key=p['spec_sha256']
            if key in seen:continue
            seen.add(key)
            if not audit_pair(p)['ok'] or paired(sp,steps=p['runs']['A']['requested_steps'])['runs']!=p['runs']:raise ValueError('source replay mismatch')
            ids=[sp['ego_id']]+sorted(i['id'] for i in sp['vehicles'] if i['id']!=sp['ego_id']);c=sp['closure'];o=sp.get('observation_model');lag=float(Q(sp.get('reaction_delay_s','0')))
            for name in ('A','B','NO_EVENT','CAUTIOUS_A','CAUTIOUS_B'):
                r=p['runs'][name];f=r['frames']
                if len(f)<H+1:rejected+=1;continue
                x=torch.tensor([[f[h]['state'][i] for h in range(H+1)] for i in ids],dtype=torch.float32)
                if Q(r['decision_dt'])!=Q(1,10):raise ValueError('unexpected source grid')
                times=[Q(h,10) for h in range(H)];lag_q=Q(sp.get('reaction_delay_s','0'))
                received=torch.tensor([[r['event'] and sp['receipts'][i] is not None and Q(sp['receipts'][i])+lag_q<=t<Q(c['planned_off']) for t in times] for i in ids],dtype=torch.bool)
                physical=torch.tensor([bool(r['event'] and o and Q(o['physical_on'])<=t<Q(o['physical_off'])) for t in times]);mature=torch.tensor([max((j for j,x in enumerate(times[:h+1]) if x<=t-lag_q),default=-1) for h,t in enumerate(times)])
                rows.append(dict(family=sp['family_id'],key=key,run=name,s=x[:,0,0],v=x[:,0,1],length=x[:,0,2],ego=x[0,:,0],target=x[:,1:,0],target_v=x[:,1:,1],clock=torch.tensor([c['start'],c['end'],float(Q(c['planned_off']))]),event=torch.tensor(r['event']),receipt=torch.tensor([float(Q(sp['receipts'][i])) if sp['receipts'][i] is not None else 1e6 for i in ids]),lag=torch.tensor(lag),obs=torch.tensor([1,float(Q(o['physical_on'])),float(Q(o['physical_off'])),o['range_m']]) if o else torch.zeros(4),profile=torch.tensor(float(r['response']=='cautious')),received_at=received,physical_at=physical,mature_index=mature,route_length=float(sp['lane']['centerline_length_m'])))
    return rows,rejected,len(seen)
def batch(rows):
    A=max(len(r['s']) for r in rows);b={}
    for k in ('s','v','length','receipt','target','target_v','received_at'):b[k]=torch.stack([torch.cat((r[k],torch.zeros((A-len(r['s']),*r[k].shape[1:]),dtype=r[k].dtype))) for r in rows])
    for k in ('ego','clock','event','lag','obs','profile','physical_at','mature_index'):b[k]=torch.stack([r[k] for r in rows])
    b['roster']=torch.stack([torch.arange(A)<len(r['s']) for r in rows]);return b

def evaluate(model,rows):
    with torch.no_grad():
        b=batch(rows);p,v,_=model(b);mask=b['roster'].clone();mask[:,0]=False;low=mask&(b['v']<.3);err=(p-b['target']).abs();H=p.shape[-1]
        occ=lambda x:(x+b['length'][:,:,None]/2>=b['clock'][:,0,None,None])&(x-b['length'][:,:,None]/2<=b['clock'][:,1,None,None]);a=occ(torch.cat((b['s'][:,:,None],p),-1));t=occ(torch.cat((b['s'][:,:,None],b['target']),-1));trans=lambda x:x[:,:,1:].int()-x[:,:,:-1].int();ix=lambda x:torch.where(x,torch.arange(1,H+1),H+1).min(-1).values;start=lambda x:ix((x-b['s'][:,:,None]).abs()>=.5);st,sp=start(b['target']),start(p);et=ix(t[:,:,:-1]&~t[:,:,1:]);ep=ix(a[:,:,:-1]&~a[:,:,1:]);m=mask[:,:,None].expand_as(p);exitmask=mask&(et<=H);positive=low&(st<=H);negative=low&(st>H)
        delta=p[:,:,None,:]-p[:,None,:,:];pair=b['roster'][:,:,None]&b['roster'][:,None,:]&torch.triu(torch.ones(mask.shape[-1],mask.shape[-1],dtype=torch.bool),1);contact=(delta.abs()<=(b['length'][:,:,None,None]+b['length'][:,None,:,None])/2)&pair[:,:,:,None];route=(p+b['length'][:,:,None]/2>torch.tensor([r['route_length'] for r in rows])[:,None,None])&m
        # Marginalize two *scene-wide* response hypotheses, using the same Ego
        # query. Uniform prior is a diagnostic, not a learned real response prior.
        n=m.sum((1,2));ls=[];preds=[]
        for profile in (0.,1.):
            alt=dict(b,profile=torch.full_like(b['profile'],profile));q,_,_=model(alt);preds.append(q);ls.append(-(((q-b['target']).abs()+torch.log(torch.tensor(2.)))*m).sum((1,2)))
        nll=-torch.logsumexp(torch.stack(ls,1)-torch.log(torch.tensor(2.)),1).sum()/n.sum()
        prob_occ=torch.stack([occ(q).float() for q in preds]).mean(0);prob_start=torch.stack([(start(q)<=H).float() for q in preds]).mean(0);map_err=(preds[0]-b['target']).abs()
        return dict(marginal_occupancy_brier=float((prob_occ-t[:,:,1:].float()).square()[m].mean()),marginal_start_brier=float((prob_start-(st<=H).float()).square()[low].mean()) if low.any() else None,nominal_profile_MAP_ADE=float(map_err[m].mean()),joint_progress_laplace_NLL=float(nll),examples=len(rows),families=len({r['family'] for r in rows}),knots=int(m.sum()),ADE=float(err[m].mean()),low_ADE=float(err[low].mean()) if low.any() else None,start_positive=int(positive.sum()),start_negative=int(negative.sum()),start_TP=int((positive&(sp<=H)).sum()),start_TN=int((negative&(sp>H)).sum()),start_bin_MAE_s=float((sp[low]-st[low]).abs().float().mean()*.1) if low.any() else None,sampled_occupancy_error=float((a[:,:,1:]!=t[:,:,1:])[m].float().mean()),sampled_transition_error=float((trans(a)!=trans(t))[m].float().mean()),exit_n=int(exitmask.sum()),missed_exit=int((exitmask&(ep>H)).sum()),exit_bin_MAE_s=float((ep[exitmask]-et[exitmask]).abs().float().mean()*.1) if exitmask.any() else None,sampled_pair_contacts=int(contact.sum()),route_end_knots=int(route.sum()))
def main(a):
    torch.set_num_threads(1);torch.manual_seed(a.seed);random.seed(a.seed);rows,excluded,pairs=load(a.pairs,a.horizon);fam=sorted({r['family'] for r in rows},key=lambda x:hashlib.sha256(('mechanism_holdout:'+x).encode()).hexdigest());held=set(fam[:max(1,len(fam)//4)]);tr=[r for r in rows if r['family'] not in held];va=[r for r in rows if r['family'] in held];assert tr and va
    a.output.mkdir(parents=True,exist_ok=False);results={};logs={}
    for kind in ('baseline','profiled','idm','calibrated','residual'):
        model=MechanismResidual(kind);opt=torch.optim.Adam(model.parameters(),lr=.003);logs[kind]=[]
        if kind in ('calibrated','residual'):
            for ep in range(a.epochs):
                random.shuffle(tr);ls=[]
                for j in range(0,len(tr),32):
                    b=batch(tr[j:j+32]);p,v,_=model(b);m=b['roster'].clone();m[:,0]=False;loss=(p-b['target']).abs()[m].mean()+.1*(v-b['target_v']).abs()[m].mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();ls.append(float(loss.detach()))
                logs[kind].append(sum(ls)/len(ls))
        results[kind]=evaluate(model,va);torch.save(model.state_dict(),a.output/f'{kind}.pt');print(kind,results[kind],flush=True)
    r=dict(scope='REPLAY_VERIFIED_DECLARED_PROJECTED_FREE_ROLLOUT_CONDITIONAL_ON_EGO_QUERY_AND_RESPONSE_HYPOTHESIS',pairs=pairs,excluded_short_runs=excluded,train_examples=len(tr),heldout_families=sorted(held),results=results,logs=logs,seed=a.seed,source_sha256={str(p):file_sha(p) for p in a.pairs},weight_sha256={k:file_sha(a.output/f'{k}.pt') for k in results},formal_sc=False,real_world_training_allowed=False,full_joint_training_allowed=False);(a.output/'summary.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pairs',nargs='+',type=Path,required=True);p.add_argument('--horizon',type=int,default=30);p.add_argument('--epochs',type=int,default=5);p.add_argument('--seed',type=int,default=7);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
