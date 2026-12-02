#!/usr/bin/env python3
"""Scoped eight-term smoke + repeated gradient audit. Uses hash-bound prior
labels/checkpoint; optional Native task replay. Not a fresh model-selection set.
"""
import argparse,copy,json,sys,math
from pathlib import Path
from collections import defaultdict,Counter
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch
from torch import nn
from train_scoped_eight import objective,marked_model
from train_scoped_world import World,load
from train_curve_task_heads import TaskHeads,pack,generate
from rampd_core.datasets.factual_dataset import file_sha
from audit_response_evidence import ap
from audit_joint_transition_labels import audit

WORLD=('joint','occupancy','causal');TASK=('viability','margin','deadline');TERMS=WORLD+('event','observation')+TASK
class SplitTasks(nn.Module):
    def __init__(self,m):
        super().__init__();self.encoders=nn.ModuleDict({n:copy.deepcopy(m.encoder) for n in TASK});self.heads=nn.ModuleDict({n:copy.deepcopy(getattr(m,n)) for n in TASK})
    def forward(self,x):return (self.heads['viability'](self.encoders['viability'](x)).squeeze(-1),self.heads['margin'](self.encoders['margin'](x)),self.heads['deadline'](self.encoders['deadline'](x)))

def vector(loss,params):
    gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True);return torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten() for p,g in zip(params,gs)])

def summarize_cosines(v):
    return {k:dict(n=len(x),mean=sum(x)/len(x) if x else None,negative=sum(t<0 for t in x),negative_fraction=sum(t<0 for t in x)/len(x) if x else None,min=min(x) if x else None,max=max(x) if x else None) for k,x in v.items()}

def run(source,prior,task,certs,out,updates=16,audit_batches=32,replay_task=False):
    if min(updates,audit_batches)<1:raise ValueError('positive counts')
    torch.set_num_threads(2);out.mkdir(parents=True,exist_ok=False);pr=json.loads((prior/'summary.json').read_text());ta=json.loads((task/'summary.json').read_text());files={n:file_sha(source/n) for n in ('source_runs.jsonl','training.jsonl','validation.jsonl')}
    if files!=pr['source_hashes'] or file_sha(task/'labels.jsonl')!=ta['label_sha256'] or file_sha(certs)!=ta['certificate_sha256'] or file_sha(certs)!=pr['certificate_sha256']:raise ValueError('source binding')
    # Exact independent declared replay, not just digests.
    audit(source,out/'audit');rows=list(map(json.loads,(task/'labels.jsonl').open()));
    if replay_task and json.dumps(rows,sort_keys=True,allow_nan=False)!=json.dumps(generate(json.loads(certs.read_text())),sort_keys=True,allow_nan=False):raise ValueError('Native teacher replay mismatch')
    if any(r['formal_sc'] or r['general_deferral'] is not None for r in rows):raise ValueError('task scope')
    trr=[r for r in rows if r['split']=='training'];var=[r for r in rows if r['split']=='validation'];fam={r['family'] for r in trr};assert not fam&{r['family'] for r in var}
    tt,tv=pack(trr),pack(var);runs={r['digest']:r for r in map(json.loads,(source/'source_runs.jsonl').open())};tr,pt,H=load(source,'training',runs);va,pv,h=load(source,'validation',runs);del runs;assert H==h
    def create():
        m=nn.ModuleDict(dict(world=World(tr[0].shape[1],H),event=marked_model(tr[0].shape[1],H),observation=marked_model(tr[0].shape[1],H),task=TaskHeads()));m.load_state_dict(torch.load(prior/'diagnostic_weights.pt',map_location='cpu',weights_only=True));return m
    base=create()
    def evaluate(m):
        with torch.no_grad():
            z={n:float(v) if v is not None else None for n,(v,d) in objective(m,va,pv,tv).items()};p,mp,dp=m['task'](tv[0]);y=tv[1];mask=y>=0;me=mp-tv[2];known=torch.isfinite(me);z['task_metrics']=dict(AP=ap(y[mask].numpy(),p[mask].sigmoid().numpy()),margin_MAE=[float(me[:,i][known[:,i]].abs().mean()) for i in range(2)],margin_overestimate=[int((me[:,i][known[:,i]]>0).sum()) for i in range(2)],margin_max_overestimate=[float(me[:,i][known[:,i]].clamp_min(0).max()) for i in range(2)]);return z
    initial=evaluate(base);cos=defaultdict(list);skipped=Counter();g=torch.Generator().manual_seed(217)
    def batch(g):
        ix=torch.randperm(len(tr[0]),generator=g)[:512];p=pt[torch.randperm(len(pt),generator=g)[:16]];ids=torch.cat((ix,p.flatten()));return tuple(t[ids] for t in tr),torch.arange(len(ix),len(ids)).reshape(-1,2)
    for j in range(audit_batches):
        b,p=batch(g);chosen=torch.randperm(len(fam),generator=g)[:3];fs=sorted(fam);taskb=pack([r for r in trr if r['family'] in {fs[i] for i in chosen.tolist()}]);ts=objective(base,b,p,taskb)
        for branch,terms,params in [('world',WORLD,tuple(base['world'].enc.parameters())),('task',TASK,tuple(base['task'].encoder.parameters()))]:
            gs={n:vector(ts[n][0],params) for n in terms if ts[n][0] is not None}
            for i,a in enumerate(terms):
                for c in terms[i+1:]:
                    key=a+'/'+c
                    if a not in gs or c not in gs or gs[a].norm()<=1e-12 or gs[c].norm()<=1e-12:skipped[key]+=1;continue
                    cos[key].append(float(nn.functional.cosine_similarity(gs[a],gs[c],dim=0)))
    results=[]
    for seed in (7,17,27):
        g=torch.Generator().manual_seed(seed);batches=[batch(g) for _ in range(updates)]
        for mode in ('simultaneous','staged','protected_split'):
            m=create()
            if mode=='protected_split':m['task']=SplitTasks(m['task'])
            if mode=='simultaneous':stages=[(TERMS,'all')]
            elif mode=='staged':stages=[(('joint',),'world'),(('event',),'event'),(('observation',),'observation'),(('occupancy','causal'),'world_head'),(('viability',),'task_v'),(('margin',),'task_m'),(('deadline',),'task_d')]
            else:stages=[(('joint',),'world'),(('occupancy','causal'),'world_head'),(('margin',),'split_margin')]
            named=dict(m.named_parameters());before={n:p.detach().clone() for n,p in named.items()};counts=Counter();steps=0
            for terms,branch in stages:
                def allow(n):
                    if n.startswith(('world.event.','world.observation.')):return False
                    if branch=='all':return True
                    if branch=='world':return n.startswith('world.')
                    if branch=='world_head':return n.startswith('world.') and not n.startswith('world.enc.')
                    if branch.startswith('task_'):return n.startswith('task.'+{'task_v':'viability','task_m':'margin','task_d':'deadline'}[branch]+'.')
                    if branch=='split_margin':return n.startswith(('task.encoders.margin.','task.heads.margin.'))
                    return n.startswith(branch+'.')
                params=[p for n,p in named.items() if allow(n)];opt=torch.optim.AdamW(params,lr=.0001)
                for n,p in named.items():p.requires_grad_(allow(n));p.grad=None
                for b,p in batches:
                    ts=objective(m,b,p,tt);vs=[]
                    for n in terms:
                        v,d=ts[n]
                        if v is None or d<=0 or not torch.isfinite(v):raise ValueError('inactive scoped term '+n)
                        if mode=='protected_split' and n=='margin':
                            e=m['task'](tt[0])[1]-tt[2];e=e[torch.isfinite(e)];v=(e.square()*torch.where(e>0,4.,1.)).mean()
                        vs.append(v);counts[n]+=1
                    opt.zero_grad(set_to_none=True);sum(vs).backward();torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True);opt.step();steps+=1
            changed=[n for n,p in named.items() if not torch.equal(p.detach(),before[n])]
            if mode=='protected_split' and any(n.startswith(('event.','observation.','task.encoders.viability.','task.heads.viability.','task.encoders.deadline.','task.heads.deadline.')) for n in changed):raise AssertionError('protected weights changed')
            row=dict(seed=seed,mode=mode,updates_per_term=dict(counts),optimizer_steps=steps,validation=evaluate(m),changed=changed);results.append(row);print(seed,mode,row['validation'],flush=True)
    report=dict(scope='DECLARED_SCOPE_EIGHT_TERM_SCHEDULE_SMOKE_NOT_FULL_REA',initial=initial,gradient_cosines=summarize_cosines(cos),gradient_skipped=dict(skipped),gradient_batches=audit_batches,results=results,source_hashes=files,checkpoint_sha256=file_sha(prior/'diagnostic_weights.pt'),task_label_sha256=file_sha(task/'labels.jsonl'),certificate_sha256=file_sha(certs),task_native_replayed=replay_task,validation_previously_inspected=True,full_joint_training_allowed=False,release_default_weights_changed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('source','prior','task','certificates','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--updates',type=int,default=16);p.add_argument('--audit-batches',type=int,default=32);p.add_argument('--replay-task',action='store_true');a=p.parse_args();run(a.source,a.prior,a.task,a.certificates,a.output,a.updates,a.audit_batches,a.replay_task)
