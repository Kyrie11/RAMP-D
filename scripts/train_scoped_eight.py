#!/usr/bin/env python3
"""One optimizer, eight scoped terms, separately typed branches and sources.
Integration diagnostic, NOT full paper joint model nor a training authorization.
"""
import argparse,json,sys,math,shutil
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch
from torch import nn
from train_scoped_world import World,load,terms as world_terms,paired
from train_curve_task_heads import TaskHeads,generate,pack,terms as task_terms
from audit_joint_transition_labels import audit
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.learning.supervision_objectives import marked_term,occupancy_term


def marked_model(D,H):return nn.Sequential(nn.Linear(D,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1+3*H))

def objective(mod,b,pairs,task):
    # Scope-separated, no forced alignment of unrelated factual/curve scenes.
    w=mod['world'];wt,aux=world_terms(w,b);out={'joint':(wt['joint_progress'],len(b[0])*3*w.H),'causal':(paired(w,b,pairs),len(pairs)*3*w.H)}
    for j,n in enumerate(('event','observation')):
        lp=mod[n](b[0]).log_softmax(-1);allowed=nn.functional.one_hot(b[3][:,j],lp.shape[-1]).bool();known=torch.ones(len(lp),dtype=torch.bool,device=lp.device);t=marked_term(lp,allowed,known,known,head=n);out[n]=(t.value,t.denominator)
    p=aux['soft'];known=torch.ones_like(b[4]);t=occupancy_term(torch.logit(p.clamp(1e-6,1-1e-6)),b[4],known,known);out['occupancy']=(t.value,t.denominator)
    for n,t in task_terms(mod['task'],task).items():out[n]=(t.value,t.denominator)
    return out

def run(source,marked,world,task_dir,certificates,out,updates=8, audit_receipt=None):
    if updates<1:raise ValueError('updates')
    torch.set_num_threads(2);torch.manual_seed(7);out.mkdir(parents=True,exist_ok=False)
    if audit_receipt is None:
        audit(source,out/'audit')
    else:
        # Reuse the explicitly supplied local full-replay receipt, never an
        # unbound summary. This is provenance checking, not a signature.
        gate=json.loads(audit_receipt.read_text())
        if gate.get('status')!='DECLARED_LABEL_REPLAY_PASS' or gate.get('domain')!='DECLARED_EXACT_OBSERVATION_COMPLIANT_RESPONSE' or gate.get('formal_sc') is not False or gate.get('real_world_training_allowed') is not False or gate.get('files')!={n:file_sha(source/n) for n in ('source_runs.jsonl','training.jsonl','validation.jsonl')}:raise ValueError('protocol audit receipt mismatch')
        (out/'audit').mkdir();shutil.copyfile(audit_receipt,out/'audit/summary.json')
    gate=json.loads((out/'audit/summary.json').read_text());wr=json.loads((world/'summary.json').read_text());mr=json.loads((marked/'summary.json').read_text());cr=json.loads((task_dir/'summary.json').read_text())
    if wr['source_hashes']!=gate['files'] or mr['audit_sha256']!=file_sha(out/'audit/summary.json') or cr['certificate_sha256']!=file_sha(certificates) or cr['label_sha256']!=file_sha(task_dir/'labels.jsonl'):raise ValueError('source identity')
    certs=json.loads(certificates.read_text());rows=list(map(json.loads,(task_dir/'labels.jsonl').open()));replayed=generate(certs)
    if json.dumps(rows,sort_keys=True,allow_nan=False)!=json.dumps(replayed,sort_keys=True,allow_nan=False):raise ValueError('task evidence replay mismatch')
    if any(r['formal_sc'] or r['general_deferral'] is not None for r in rows):raise ValueError('scope')
    tasks={s:pack([r for r in rows if r['split']==s]) for s in ('training','validation')};runs={r['digest']:r for r in map(json.loads,(source/'source_runs.jsonl').open())};tr,pt,H=load(source,'training',runs);va,pv,h=load(source,'validation',runs);assert H==h
    mod=nn.ModuleDict(dict(world=World(tr[0].shape[1],H),event=marked_model(tr[0].shape[1],H),observation=marked_model(tr[0].shape[1],H),task=TaskHeads()))
    paths={'world':world/'weights.pt','event':marked/'event_direct.pt','observation':marked/'observation_direct.pt','task':task_dir/'weights.pt'}
    for n,f in paths.items():mod[n].load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
    # The obsolete shared marked readouts are not part of this optimizer.
    for module in (mod['world'].event,mod['world'].observation):
        for p in module.parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW([p for p in mod.parameters() if p.requires_grad],lr=.0001);grads={};counts={}
    def eval_all():
        with torch.no_grad():return {n:dict(value=float(v) if v is not None else None,denominator=d) for n,(v,d) in objective(mod,va,pv,tasks['validation']).items()}
    before=eval_all()
    # Include matched initial pairs explicitly in every update. Pair indexing is
    # local to the batch, so no unrelated scene is used as a counterfactual.
    for k in range(updates):
        ix=torch.randperm(len(tr[0]))[:512];p=pt[torch.randperm(len(pt))[:16]];ids=torch.cat((ix,p.flatten()));pair_local=torch.arange(len(ix),len(ids)).reshape(-1,2);b=tuple(t[ids] for t in tr);ts=objective(mod,b,pair_local,tasks['training']);
        if k==0:
            for n,(v,d) in ts.items():
                if v is None or d<1:raise ValueError('missing scoped loss '+n)
                g=torch.autograd.grad(v,tuple(p for p in mod.parameters() if p.requires_grad),retain_graph=True,allow_unused=True);grads[n]=float(sum(q.square().sum() for q in g if q is not None).sqrt());counts[n]=d
                if not math.isfinite(grads[n]):raise ValueError('nonfinite gradient')
        total=sum(v for v,d in ts.values() if v is not None);opt.zero_grad();total.backward();torch.nn.utils.clip_grad_norm_(mod.parameters(),5,error_if_nonfinite=True);opt.step()
    after=eval_all();torch.save(mod.state_dict(),out/'diagnostic_weights.pt');r=dict(scope='EIGHT_SCOPE_ROUTED_OPTIMIZER_DIAGNOSTIC_SEPARATE_DECLARED_MOTION_MARKED_AND_CURVE_TASK_BRANCHES',updates=updates,initial=before,final=after,gradient_norms=grads,first_batch_denominators=counts,source_hashes=gate['files'],input_checkpoint_hashes={n:file_sha(p) for n,p in paths.items()},certificate_sha256=file_sha(certificates),formal_sc=False,full_joint_training_allowed=False,release_default_weights_changed=False,real_world_training_allowed=False);(out/'summary.json').write_text(json.dumps(r,indent=2));print(r);return r
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('source','marked','world','task-dir','certificates','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--updates',type=int,default=8);p.add_argument('--audit-receipt',type=Path);a=p.parse_args();run(a.source,a.marked,a.world,a.task_dir,a.certificates,a.output,a.updates,a.audit_receipt)
