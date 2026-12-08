#!/usr/bin/env python3
"""Optional mechanism isolation: freeze encoder/decoder/paths, fit only existing
public mode scorer on training scenes. No auxiliary labels or new online model.
"""
import argparse,copy,json,math,sys
from pathlib import Path
import torch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import iter_cache_rows,cache_metadata,file_sha
from rampd_core.datasets.collate import collate
from rampd_core.learning.factual_checkpoint import load_factual_only

@torch.no_grad()
def collect(cache,model):
    model.require_prefix_consistent_mode_prior();store={s:[] for s in ('training','validation')}
    for split,r in iter_cache_rows(cache):
        b=collate([r]);i=b['inputs'];v=b['valid'];n=int(v.sum());
        if not n:continue
        e=model.encode_scene(i);mask=i['actor_mask'];pool=(e*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1);p=model.decode_candidate(i,e,b['candidate']);
        if not torch.equal(model.logits(pool),p['logits']):raise ValueError('nonpublic mode scoring')
        y=torch.where(v[...,None],b['target'],0.);xy=torch.where(v[:,None,:,:,None],p['xy'],0.);energy=(xy-y[:,None]).norm(dim=-1).sum((2,3))[0];store[split].append((pool[0],energy,n))
    return {s:(torch.stack([a for a,_,_ in z]),torch.stack([b for _,b,_ in z]),torch.tensor([n for _,_,n in z],dtype=torch.float32)) for s,z in store.items()}


def scores(head,data):
    x,e,n=data;l=head(x);d=e/n[:,None];j=l.argmax(-1);a=e[torch.arange(len(j)),j].sum()/n.sum();o=e.min(-1).values.sum()/n.sum();return dict(ADE=float(a),oracle_ADE=float(o),mode_gap=float(a-o),radial_NLL=float((-torch.logsumexp(l.log_softmax(-1)-e,-1).sum()/n.sum())+math.log(2*math.pi)),scenes=len(x))


def fit_heads(model,store,epochs=5,seed=17):
    if epochs<1:raise ValueError('positive epochs')
    heads={'frozen':copy.deepcopy(model.logits)};tr=store['training'];x,e,n=tr
    for name,weight in [('likelihood_only',0.),('likelihood_plus_mode_quality',.1)]:
        head=copy.deepcopy(model.logits);opt=torch.optim.AdamW(head.parameters(),lr=.001);rng=torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            for ix in torch.randperm(len(x),generator=rng).split(32):
                l=head(x[ix]);d=e[ix]/n[ix,None];loss=-torch.logsumexp(l.log_softmax(-1)-e[ix],-1).sum()/n[ix].sum();active=(d.max(-1).values-d.min(-1).values)>.01
                if weight and active.any():loss=loss-weight*((-d[active]/.2).softmax(-1)*l[active].log_softmax(-1)).sum(-1).mean()
                opt.zero_grad();loss.backward();opt.step()
        heads[name]=head
    with torch.no_grad():return {k:{s:scores(h,z) for s,z in store.items()} for k,h in heads.items()}


def run(cache,fit,out,epochs=5):
    _,meta,_=cache_metadata(cache);model,b=load_factual_only(fit);rep=json.loads((fit/'training_report.json').read_text())
    if b['cache_manifest_sha256']!=meta['manifest_sha256'] or rep['cache_summary_sha256']!=file_sha(cache/'summary.json') or rep['training_objective']!='radial_laplace':raise ValueError('cache/objective binding')
    store=collect(cache,model);r=fit_heads(model,store,epochs);result=dict(scope='FROZEN_PATH_LOGIT_ONLY_TRAIN_SPLIT_DIAGNOSTIC_NOT_NEW_DEFAULT',binding=b,epochs=epochs,results=r,train_only=True,trajectory_paths_unchanged=True,online_allowed=False,formal_sc=False);out.mkdir(parents=True,exist_ok=False);(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=5);a=p.parse_args();torch.set_num_threads(1);print(run(a.cache,a.fit,a.output,a.epochs))
