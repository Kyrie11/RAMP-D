#!/usr/bin/env python3
"""Scoped continuation schedule comparison; not a full REA training release."""
import argparse,json,math,sys
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch
from torch import nn
from train_scoped_eight import objective,marked_model
from train_scoped_world import World,load
from train_curve_task_heads import TaskHeads,generate,pack
from audit_joint_transition_labels import audit
from rampd_core.datasets.factual_dataset import file_sha
WORLD=('joint','occupancy','causal'); TASK=('viability','margin','deadline'); TERMS=WORLD+('event','observation')+TASK

def groups(mode):
    if mode=='simultaneous':return [(TERMS,'all')]
    if mode=='branch':return [(WORLD,'world'),(('event',),'event'),(('observation',),'observation'),(TASK,'task')]
    if mode=='staged':return [(('joint',),'world'),(('occupancy','causal'),'world'),(('viability',),'task'),(('margin','deadline'),'task')]
    raise ValueError('schedule')

def routes(mod,terms,branch,mode):
    names=[]
    for n,p in mod.named_parameters():
        b=n.split('.')[0]
        if n.startswith(('world.event.','world.observation.')):continue
        if branch!='all' and b!=branch:continue
        if b=='task' and n.split('.')[1] not in (*terms,'encoder'):continue
        if b=='task' and mode=='staged' and n.startswith('task.encoder.'):continue
        if b=='world' and mode=='staged' and 'joint' not in terms and n.startswith('world.enc.'):continue
        names.append(n)
    return names

def subset(b,pairs,idx):
    lookup=torch.full((len(b[0]),),-1,dtype=torch.long);lookup[idx]=torch.arange(len(idx));p=lookup[pairs];good=(p>=0).all(-1)
    if ((p>=0).any(-1)&~good).any():raise ValueError('split pair')
    return tuple(t[idx] for t in b),p[good]

def run(source,marked,world,task_dir,certificates,out,updates=8):
    if updates<1:raise ValueError('updates')
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);audit(source,out/'audit');gate=json.loads((out/'audit/summary.json').read_text());wr=json.loads((world/'summary.json').read_text());mr=json.loads((marked/'summary.json').read_text());cr=json.loads((task_dir/'summary.json').read_text())
    if wr['source_hashes']!=gate['files'] or mr['audit_sha256']!=file_sha(out/'audit/summary.json') or cr['certificate_sha256']!=file_sha(certificates) or cr['label_sha256']!=file_sha(task_dir/'labels.jsonl'):raise ValueError('source identity')
    certs=json.loads(certificates.read_text());rows=list(map(json.loads,(task_dir/'labels.jsonl').open()));replayed=generate(certs)
    if json.dumps(rows,sort_keys=True,allow_nan=False)!=json.dumps(replayed,sort_keys=True,allow_nan=False):raise ValueError('task evidence mismatch')
    if any(r['formal_sc'] or r['general_deferral'] is not None for r in rows):raise ValueError('scope')
    runs={r['digest']:r for r in map(json.loads,(source/'source_runs.jsonl').open())};tr,pt,H=load(source,'training',runs);va,pv,h=load(source,'validation',runs)
    if H!=h:raise ValueError('horizon')
    del runs
    fam=torch.tensor([json.loads(line)['family'] for line in (source/'training.jsonl').open()]);train,ptrain=subset(tr,pt,(fam!=5).nonzero().flatten());cal,pcal=subset(tr,pt,(fam==5).nonzero().flatten())
    tt=pack([r for r in rows if r['split']=='training' and r['family'] not in (6,7)]);tc=pack([r for r in rows if r['split']=='training' and r['family'] in (6,7)]);tv=pack([r for r in rows if r['split']=='validation'])
    paths={'world':world/'weights.pt','event':marked/'event_direct.pt','observation':marked/'observation_direct.pt','task':task_dir/'weights.pt'}
    def create():
        m=nn.ModuleDict(dict(world=World(tr[0].shape[1],H),event=marked_model(tr[0].shape[1],H),observation=marked_model(tr[0].shape[1],H),task=TaskHeads()))
        for n,f in paths.items():m[n].load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
        return m
    def evaluate(m,b,p,t):
        with torch.no_grad():return {n:float(v) if v is not None else None for n,(v,d) in objective(m,b,p,t).items()}
    base=create();initial=evaluate(base,va,pv,tv);initial_cal=evaluate(base,cal,pcal,tc);res=[]
    # Gradient interaction on the actual shared parameter groups, before
    # continuation. Distinct heads have no shared gradient coordinates.
    bb,pp=subset(train,ptrain,torch.arange(len(train[0])))
    ids=torch.cat((torch.arange(512),pp[:16].flatten()));lp=torch.arange(512,len(ids)).reshape(-1,2)
    ts=objective(base,tuple(t[ids] for t in bb),lp,tt);cosines={}
    for branch,keys in [('world',WORLD),('task',TASK)]:
        params=tuple(base[branch].enc.parameters() if branch=='world' else base[branch].encoder.parameters());grads={}
        for n in keys:
            g=torch.autograd.grad(ts[n][0],params,retain_graph=True,allow_unused=True);grads[n]=torch.cat([q.flatten() if q is not None else torch.zeros_like(p).flatten() for p,q in zip(params,g)])
        cosines[branch]={a+'/'+b:float(torch.nn.functional.cosine_similarity(grads[a],grads[b],dim=0)) for a in keys for b in keys if a<b}
    del ts,grads
    for seed in (7,17,27):
        g=torch.Generator().manual_seed(seed);batches=[]
        for _ in range(updates):
            ix=torch.randperm(len(train[0]),generator=g)[:512];p=ptrain[torch.randperm(len(ptrain),generator=g)[:16]];ids=torch.cat((ix,p.flatten()));batches.append((tuple(t[ids] for t in train),torch.arange(len(ix),len(ids)).reshape(-1,2)))
        for mode in ('simultaneous','branch','staged'):
            m=create();counts=Counter();grad_audit={};param_audit=[]
            for terms,branch in groups(mode):
                names=routes(m,terms,branch,mode);named=dict(m.named_parameters());before={n:p.detach().clone() for n,p in named.items()};params=[named[n] for n in names];opt=torch.optim.AdamW(params,lr=.0001);clipped=0
                for k,(b,pairs) in enumerate(batches):
                    for n,p in named.items():p.requires_grad_(n in names);p.grad=None
                    ts=objective(m,b,pairs,tt);vs=[]
                    for n in terms:
                        v,d=ts[n]
                        if v is None or d<=0 or not torch.isfinite(v):raise ValueError('missing evidence '+n)
                        vs.append(v);counts[n]+=1
                        if k==0:
                            grad=torch.autograd.grad(v,params,retain_graph=True,allow_unused=True);norm=float(sum(q.square().sum() for q in grad if q is not None).sqrt());grad_audit[n]={'denominator':d,'norm':norm,'parameters_with_gradient':[k for k,q in zip(names,grad) if q is not None]}
                            if not math.isfinite(norm) or norm==0:raise ValueError('invalid gradient '+n)
                    opt.zero_grad(set_to_none=True);sum(vs).backward();gn=torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True);clipped+=int(gn>5);opt.step()
                changed=[n for n,p in named.items() if not torch.equal(before[n],p.detach())]
                if not set(changed)<=set(names):raise AssertionError('unauthorized update')
                param_audit.append(dict(terms=list(terms),branch=branch,allowed=names,changed=changed,clipped_steps=clipped))
            final=evaluate(m,va,pv,tv);cc=evaluate(m,cal,pcal,tc);guarded=create();decisions={}
            for branch,keys in [('world',WORLD),('event',('event',)),('observation',('observation',)),('task',TASK)]:
                known=[n for n in keys if cc[n] is not None and initial_cal[n] is not None]
                keep=len(known)==len(keys) and all(cc[n]<=initial_cal[n]+.005*max(abs(initial_cal[n]),1e-6) for n in known) and any(cc[n]<initial_cal[n] for n in known)
                decisions[branch]=keep
                if keep:guarded[branch].load_state_dict(m[branch].state_dict())
            row=dict(seed=seed,schedule=mode,updates_per_term=dict(counts),calibration=cc,validation=final,guarded_calibration=evaluate(guarded,cal,pcal,tc),guarded_validation=evaluate(guarded,va,pv,tv),accepted_branches=decisions,gradient_audit=grad_audit,parameter_audit=param_audit);res.append(row);torch.save(m.state_dict(),out/f'{mode}_{seed}.pt');torch.save(guarded.state_dict(),out/f'{mode}_{seed}_guarded.pt');print(seed,mode,final,decisions,flush=True)
    result=dict(scope='SCOPED_CONTINUATION_SCHEDULE_PROBE_NOT_FULL_REA',initial=initial,initial_calibration=initial_cal,training_rows=len(train[0]),calibration_rows=len(cal[0]),validation_rows=len(va[0]),task_training_rows=len(tt[0]),task_calibration_rows=len(tc[0]),task_validation_rows=len(tv[0]),calibration_seen_by_initial_checkpoints=True,guard_relative=.005,learning_rate=.0001,initial_shared_gradient_cosines=cosines,results=res,source_hashes=gate['files'],input_checkpoint_hashes={n:file_sha(p) for n,p in paths.items()},formal_sc=False,full_joint_training_allowed=False,release_default_weights_changed=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('source','marked','world','task-dir','certificates','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--updates',type=int,default=8);a=p.parse_args();run(a.source,a.marked,a.world,a.task_dir,a.certificates,a.output,a.updates)
