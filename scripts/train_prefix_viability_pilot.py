#!/usr/bin/env python3
"""Reuse fixed finite candidate teacher; train a prefix existence ranking pilot.
UNKNOWN excluded; finite-class negatives are not general continuous negatives.
No online authorization or unrestricted viability claim.
"""
import argparse,json,sys,math
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch
from audit_first_training_quality import prefix_rows
from rampd_core.datasets.factual_dataset import file_sha

def metrics(p,y):
    p=p.detach().double();y=y.bool();n=int(y.sum());o=p.argsort(descending=True);q=p[o];a=y[o].double();ends=torch.cat((q[:-1]!=q[1:],torch.ones(1,dtype=torch.bool))).nonzero().flatten();c=a.cumsum(0)[ends];inc=torch.diff(torch.cat((torch.zeros(1,dtype=c.dtype),c)));return dict(AP=float((c/(ends+1)*inc).sum()/n) if n else None,Brier=float((p-y.double()).square().mean()),positive=n,negative=len(y)-n,TP=int(((p>=.5)&y).sum()),TN=int(((p<.5)&~y).sum()),NLL=float(torch.nn.functional.binary_cross_entropy(p.clamp(1e-8,1-1e-8),y.double())))

def run(source,out,epochs=200):
    torch.set_num_threads(1);torch.manual_seed(7);report=json.loads((source/'summary.json').read_text());f=source/'labels.jsonl'
    if report.get('formal_sc') is not False or report['label_sha256']!=file_sha(f) or report['scope']!='SCOPED_CURVED_FIXED_CANDIDATE_TASK_SCORES_NOT_GENERAL_SC':raise ValueError('source scope/identity')
    rows=prefix_rows(list(map(json.loads,f.open())))
    tr=[r for r in rows if r['split']=='training' and r['viability']>=0];va=[r for r in rows if r['split']=='validation' and r['viability']>=0];x=torch.tensor([r['inputs'] for r in tr]);v=torch.tensor([r['inputs'] for r in va]);y=torch.tensor([r['viability'] for r in tr],dtype=torch.float32);t=torch.tensor([r['viability'] for r in va],dtype=torch.float32)
    if not (0<y.sum()<len(y) and 0<t.sum()<len(t)) or epochs<1:raise ValueError('both finite classes required')
    mean=x.mean(0);std=x.std(0,unbiased=False).clamp_min(.01);x=(x-mean)/std;v=(v-mean)/std
    out.mkdir(parents=True,exist_ok=False);results={'constant':metrics(torch.full_like(t,float(y.mean())),t)};weights={}
    for name,weight in [('unweighted',1.),('positive_weighted',float((1-y).sum()/y.sum()))]:
        torch.manual_seed(7);m=torch.nn.Linear(x.shape[1],1);opt=torch.optim.AdamW(m.parameters(),lr=.015)
        for _ in range(epochs):
            logits=m(x).squeeze(-1);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y,pos_weight=torch.tensor(weight));opt.zero_grad();loss.backward();opt.step()
        # Correct weighted log odds for class-weighting before probability metrics;
        # ranking itself is unchanged by this monotonic correction.
        with torch.no_grad():p=(m(v).squeeze(-1)-math.log(weight)).sigmoid();results[name]=metrics(p,t);results[name]['uncorrected_threshold_metrics']=metrics(m(v).squeeze(-1).sigmoid(),t)
        path=out/(name+'.pt');torch.save(dict(model=m.state_dict(),mean=mean,std=std,positive_weight=weight),path);weights[name]=file_sha(path)
    r=dict(scope='FIXED_TWO_TAIL_PREFIX_EXISTENCE_DIAGNOSTIC_NOT_GENERAL_VIABILITY_OR_PUBLIC_ONLINE_INPUT',rows=len(rows),training_known=len(tr),validation_known=len(va),training_unknown=sum(z['split']=='training' and z['viability']<0 for z in rows),validation_unknown=sum(z['split']=='validation' and z['viability']<0 for z in rows),results=results,source_sha256=file_sha(f),weights=weights,epochs=epochs,formal_sc=False,online_allowed=False)
    (out/'summary.json').write_text(json.dumps(r,indent=2));print(r);return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=200);a=p.parse_args();run(a.source,a.output,a.epochs)
