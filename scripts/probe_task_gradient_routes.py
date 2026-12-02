#!/usr/bin/env python3
"""Equal-step task-branch smoke using archived independent task baseline.
Only scoped task teacher labels, NOT full eight-task training or promotion.
"""
import argparse,copy,json,sys
from pathlib import Path
import torch
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
from train_curve_task_heads import TaskHeads,pack,terms
from probe_final_schedule import SplitTasks
from rampd_core.datasets.factual_dataset import file_sha
from audit_response_evidence import ap

NAMES=('viability','margin','deadline')

def pcgrad(gs,orders):
    """Project only shared gradients. Orders are independently supplied per task.
    Heads retain ordinary per-task gradients. No guarantee of Pareto improvement."""
    out=[]
    for i,g in enumerate(gs):
        z=g.clone()
        for j in orders[i]:
            if j==i:continue
            q=gs[j];den=q.dot(q);dot=z.dot(q)
            if den>0 and dot<0:z=z-dot/den*q
        out.append(z)
    return torch.stack(out).sum(0)


def run(task,certs,out,updates=8):
    if updates<1:raise ValueError('updates')
    torch.set_num_threads(2);s=json.loads((task/'summary.json').read_text());labels=task/'labels.jsonl'
    if s['label_sha256']!=file_sha(labels) or s['certificate_sha256']!=file_sha(certs):raise ValueError('teacher identity')
    rows=list(map(json.loads,labels.open()));trr=[r for r in rows if r['split']=='training'];var=[r for r in rows if r['split']=='validation']
    if {r['family'] for r in trr}&{r['family'] for r in var} or any(r['formal_sc'] or r['general_deferral'] is not None for r in rows):raise ValueError('scope')
    tr,va=pack(trr),pack(var);m=TaskHeads();m.load_state_dict(torch.load(task/'weights.pt',map_location='cpu',weights_only=True));out.mkdir(parents=True,exist_ok=False)
    def evaluate(model):
        with torch.no_grad():
            losses=terms(model,va);v,mp,dp=model(va[0]);y=va[1];k=y>=0;e=mp-va[2];d=dp-va[3]
            return dict(loss={n:float(t.value) for n,t in losses.items()},AP=ap(y[k].numpy(),v[k].sigmoid().numpy()),margin_MAE=[float(e[:,i][torch.isfinite(e[:,i])].abs().mean()) for i in range(2)],margin_max_overestimate=[float(e[:,i][torch.isfinite(e[:,i])].clamp_min(0).max()) for i in range(2)],deadline_MAE=[float(d[:,i][torch.isfinite(d[:,i])].abs().mean()) for i in range(2)])
    init=evaluate(m);results=[];fams=sorted({r['family'] for r in trr})
    for seed in (7,17,27):
        g=torch.Generator().manual_seed(seed);batches=[];orders=[]
        for _ in range(updates):
            f={fams[i] for i in torch.randperm(len(fams),generator=g)[:3].tolist()};b=pack([r for r in trr if r['family'] in f]);
            # ensure all losses active (fixed declared teacher includes positive rows per family)
            if any(x.value is None for x in terms(m,b).values()):b=tr
            batches.append(b);orders.append([torch.randperm(3,generator=g).tolist() for _ in NAMES])
        for kind in ('shared','pcgrad_shared','independent'):
            net=SplitTasks(m) if kind=='independent' else copy.deepcopy(m);opt=torch.optim.AdamW(net.parameters(),lr=.0001);conflicts=0
            for b,order in zip(batches,orders):
                ts=terms(net,b);ls=[ts[n].value for n in NAMES];opt.zero_grad(set_to_none=True)
                if any(l is None for l in ls):raise ValueError('inactive task')
                if kind=='pcgrad_shared':
                    shared=list(net.encoder.parameters());gs=[torch.cat([v.flatten() for v in torch.autograd.grad(l,shared,retain_graph=True)]) for l in ls];conflicts+=sum(gs[i].dot(gs[j])<0 for i in range(3) for j in range(i+1,3));z=pcgrad(gs,order);sum(ls).backward();offset=0
                    for p in shared:p.grad=z[offset:offset+p.numel()].view_as(p).clone();offset+=p.numel()
                else:sum(ls).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True);opt.step()
            results.append(dict(seed=seed,kind=kind,updates_per_task=updates,parameter_count=sum(p.numel() for p in net.parameters()),conflicting_pairs=int(conflicts) if kind=='pcgrad_shared' else None,validation=evaluate(net)))
    result=dict(scope='SCOPED_TASK_ROUTE_EQUAL_UPDATES_NOT_FRESH_DEVELOPMENT',source_hashes=dict(labels=file_sha(labels),certificates=file_sha(certs),weights=file_sha(task/'weights.pt')),initial=init,results=results,train_rows=len(trr),validation_rows=len(var),formal_sc=False,default_weights_changed=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task-dir',type=Path,required=True);p.add_argument('--certificates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--updates',type=int,default=8);a=p.parse_args();run(a.task_dir,a.certificates,a.output,a.updates)
