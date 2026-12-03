#!/usr/bin/env python3
"""Review-only finite target training. Not production eight-head training."""
import argparse,json,sys,statistics,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from torch import nn
from sklearn.metrics import average_precision_score
from rampd_core.learning.scoped_training import load_finite_smoke,finite_batch

def run(a):
    torch.set_num_threads(1);rows,counts=load_finite_smoke(a.source);tr=finite_batch(rows,'training');va=finite_batch(rows,'validation');assert not set(tr['families'])&set(va['families']);results=[]
    a.output.mkdir(parents=True,exist_ok=False)
    for seed in (7,17,27):
        for shared in (True,False):
            torch.manual_seed(seed);D=tr['x'].shape[1]
            class Model(nn.Module):
                def __init__(self):
                    super().__init__();self.v=nn.Sequential(nn.Linear(D,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU());self.d=self.v if shared else nn.Sequential(nn.Linear(D,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU());self.vout=nn.Linear(16,1);self.dout=nn.Linear(16,1)
                def forward(self,x):return self.vout(self.v(x)).flatten(),nn.functional.softplus(self.dout(self.d(x)).flatten())
            m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.003)
            for _ in range(a.epochs):
                for ix in torch.randperm(len(tr['v'])).split(32):
                    v,d=m(tr['x'][ix]);mask=tr['wait_mask'][ix];loss=nn.functional.binary_cross_entropy_with_logits(v,tr['v'][ix]);
                    if mask.any():loss=loss+nn.functional.smooth_l1_loss(d[mask]/12,tr['wait'][ix][mask]/12)
                    opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():
                v,d=m(va['x']);p=v.sigmoid();mask=va['wait_mask'];err=d[mask]-va['wait'][mask];results.append(dict(seed=seed,shared=shared,AP=float(average_precision_score(va['v'],p)),Brier=float((p-va['v']).square().mean()),wait_MAE=float(err.abs().mean()),wait_over=int((err>0).sum()),wait_count=int(mask.sum())))
    s=dict(scope='DIAGNOSTIC_DECLARED_FINITE_TARGETS_ONLY',counts=counts,training_rows=len(tr['v']),validation_rows=len(va['v']),training_families=len(set(tr['families'])),validation_families=len(set(va['families'])),training_wait=int(tr['wait_mask'].sum()),validation_wait=int(va['wait_mask'].sum()),results=results,production_training_allowed=False,formal_sc=False)
    (a.output/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False));print(s)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=25);run(p.parse_args())
