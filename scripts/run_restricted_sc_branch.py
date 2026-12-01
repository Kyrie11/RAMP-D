#!/usr/bin/env python3
"""Generate a second, truly branching restricted vehicle task and Native replay."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.continuous_corridor_reference import CorridorWorld,solve
from rampd_core.restricted_sc_chain import run_chain
from replay_continuous_corridor_native import run as native
from fractions import Fraction as Q
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 cfg=dict(worlds=[dict(name='early',opens='5/2',receipt='5/2',actor_delay='0'),dict(name='late',opens='15/2',receipt='8',actor_delay='3')],deadline='16',tick='1/2');worlds=tuple(CorridorWorld(**w) for w in cfg['worlds']);(a.output/'scenario.json').write_text(json.dumps(cfg,indent=2));r=solve(worlds,Q(cfg['deadline']));s=a.output/'continuous.json';s.write_text(json.dumps(dict(full_support=r),indent=2));assert native(s,a.output/'native');q=run_chain(s,a.output/'native',worlds,Q(cfg['deadline']),Q(cfg['tick']));assert len({v['go'] for v in q['worlds'].values()})==2;(a.output/'summary.json').write_text(json.dumps(q,indent=2));print(q['status'],q['root_rank'],[(k,v['go'],v['arrival']) for k,v in q['worlds'].items()]);
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(8,4));ax.axhspan(6,10,color='#c9a36b',alpha=.22,label='Declared shared region')
 for name,v in r['replay'].items():
  t=[float(Q(x[0])) for x in v['knots']];x=[float(Q(x[1])) for x in v['knots']];ax.plot([0,t[0],*t],[0,0,*x],label=name+' rear axle');ax.plot(t,[z+3 for z in x],ls='--',alpha=.6,label=name+' front')
 ax.set(xlabel='Time (s)',ylabel='Longitudinal position (m)',title='Verified restricted conditional policy');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(a.output/'trajectory.png',dpi=150);plt.close(fig)
