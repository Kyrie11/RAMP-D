#!/usr/bin/env python3
"""Scoped paired first-mark likelihood: P(E,O|public prefix), not hard support.
Reuse two direct heads, freeze them, learn conditional observation correction.
At inference ALL E marks are marginalized; realized future E never an input.
"""
import argparse,json,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch
from train_public_marked_grid import data
from train_scoped_eight import marked_model
from rampd_core.datasets.factual_dataset import file_sha

from rampd_core.learning.marked_coupling import MarkCoupling

def run(source,receipt,marked,out,epochs=6):
    if epochs<1:raise ValueError('epochs')
    torch.set_num_threads(1);torch.manual_seed(7)
    g=json.loads(receipt.read_text());r=json.loads((marked/'summary.json').read_text())
    if g.get('status')!='DECLARED_LABEL_REPLAY_PASS' or g.get('formal_sc') is not False or g.get('real_world_training_allowed') is not False or g.get('files')!={n:file_sha(source/n) for n in ('source_runs.jsonl','training.jsonl','validation.jsonl')} or r['audit_sha256']!=file_sha(receipt):raise ValueError('source binding')
    tr,y,_,_,H=data(source,'training');va,t,_,_,h=data(source,'validation');assert H==h;m=1+3*H
    heads=[];hashes={}
    for name in ('event','observation'):
        p=marked/(name+'_direct.pt');head=marked_model(tr.shape[1],H);head.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));head.eval();heads.append(head);hashes[name]=file_sha(p)
    with torch.no_grad():
        el,ol=[a(tr).log_softmax(-1) for a in heads];ev,ov=[a(va).log_softmax(-1) for a in heads]
    def evaluate(model):
        sums=torch.zeros(5,dtype=torch.float64);n=0
        with torch.no_grad():
            for ix in torch.arange(len(va)).split(512):
                a,b=t[ix].T;j=model(va[ix],ev[ix],ov[ix]) if model is not None else ev[ix,:,None]+ov[ix,None,:];p=j.exp();o=j.logsumexp(1);i=torch.arange(len(ix));sums+=torch.tensor([float(-j[i,a,b].sum()),float(-j.logsumexp(2)[i,a].sum()),float(-o[i,b].sum()),float(((1-p[:,0,:].sum(1))-(a>0).float()).square().sum()),float(((1-p[:,:,0].sum(1))-(b>0).float()).square().sum())],dtype=torch.float64);n+=len(ix)
                if not torch.allclose(p.sum((1,2)),torch.ones(len(ix)),atol=1e-5):raise ValueError('joint normalization')
        return dict(zip(('paired_NLL','event_NLL','observation_NLL','event_change_Brier','observation_change_Brier'),(sums/n).tolist()))
    baseline=evaluate(None)
    for k,name in enumerate(('event','observation')):
        if abs(baseline[name+'_NLL']-r['results'][name]['direct']['joint_NLL'])>1e-5:raise ValueError('source head metric replay')
    model=MarkCoupling(tr.shape[1],m);opt=torch.optim.AdamW(model.parameters(),lr=.003);initial=evaluate(model)
    for ep in range(epochs):
        for ix in torch.randperm(len(tr)).split(512):
            a,b=y[ix].T;j=model(tr[ix],el[ix],ol[ix]);i=torch.arange(len(ix));loss=-j[i,a,b].mean()-.25*j.logsumexp(1)[i,b].mean();opt.zero_grad();loss.backward();opt.step()
    final=evaluate(model);out.mkdir(parents=True,exist_ok=False);torch.save(model.state_dict(),out/'coupling.pt');result=dict(scope='DECLARED_PAIRED_FIRST_MARKS_NOT_EVENT_ID_ALIGNMENT_OR_PROTOCOL_SUPPORT',train_rows=len(tr),validation_rows=len(va),epochs=epochs,source_hashes=g['files'],input_checkpoint_hashes=hashes,weights_sha256=file_sha(out/'coupling.pt'),baseline=baseline,initial=initial,final=final,formal_sc=False,physical_authorization=False,online_allowed=False);(out/'summary.json').write_text(json.dumps(result,indent=2));print(result);return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--audit-receipt',type=Path,required=True);p.add_argument('--marked',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=6);a=p.parse_args();run(a.source,a.audit_receipt,a.marked,a.output,a.epochs)
