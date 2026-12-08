#!/usr/bin/env python3
"""Server-side raw-cache factual visual audit. No training or oracle inference."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import numpy as np
from rampd_core.datasets.factual_dataset import iter_cache_rows,file_sha
from rampd_core.datasets.collate import collate
from rampd_core.learning.masked_losses import weak_motion_targets


def run(cache,out,limit=6):
    if limit<1:raise ValueError('positive plot limit')
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=False);counts=Counter();picked={};seen=[];examples=[]
    for split,r in iter_cache_rows(cache):
        b=collate([r]);y,m=weak_motion_targets(b['inputs'],b['target'],b['valid'])
        for j,key in enumerate(('start','deceleration')):
            counts[split+':'+key+':known']+=int(m[...,j].sum());counts[split+':'+key+':positive']+=int((m[...,j]&y[...,j]).sum())
        counts[split+':scenes']+=1;counts[split+':valid_knots']+=int(b['valid'].sum());seen.append(r['scenario_id'])
        # First eligible examples per split/label class, not a representative random sample.
        for j,key in enumerate(('start','deceleration')):
            for positive in (False,True):
                name=f'{split}:{key}:{positive}';ids=(m[0,:,j]&(y[0,:,j]==positive)).nonzero().flatten().tolist()
                if not ids or picked.get(name,0)>=limit:continue
                i=ids[0];picked[name]=picked.get(name,0)+1;fig,(ax,ts)=plt.subplots(1,2,figsize=(12,6),layout='constrained')
                for a in r['inputs']['map']:ax.plot([a[0],a[2]],[a[1],a[3]],color='.7',lw=.7)
                h=np.asarray(r['inputs']['history']);tar=np.asarray(r['targets']['xy']);v=np.asarray(r['targets']['valid'],bool)
                for z in range(len(h)):
                    hx=h[z,:,:2].copy();hx[h[z,:,9]<=0]=np.nan;ax.plot(*hx.T,color='tab:blue' if z==i else '.5',alpha=1 if z==i else .25,lw=2.5 if z==i else .6,zorder=4 if z==i else 1)
                    # Separate segments across invalid knots, never bridge missing observations.
                    xy=tar[z].copy();xy[~v[z]]=np.nan;ax.plot(*xy.T,color='tab:orange' if z==i else '.5',alpha=1 if z==i else .22,linestyle='--',lw=2.5 if z==i else .6,zorder=5 if z==i else 1)
                ax.scatter(*h[i,-1,:2],marker='x',label='target actor at cutoff');ax.scatter(0,0,marker='s',label='ego at cutoff');ax.set(aspect='equal',xlabel='ego-local x (m)',ylabel='ego-local y (m)',title=f'{r["scenario_id"]}: {key}={positive}\nlogged future dashed; sampled weak proxy only');ax.legend();
                # Exact numerical ingredients of weak_motion_targets, not an intent label.
                time=b['inputs']['dt'][0].numpy();cur=h[i,-1,:2];speed=float(np.linalg.norm(h[i,-1,4:6]));disp=np.linalg.norm(tar[i]-cur,axis=-1);end=float(np.linalg.norm(tar[i,-1]-tar[i,-6])/(time[-1]-time[-6]));
                ts.plot(time,disp,marker='.',label='displacement from cutoff (m)');ts.axhline(.5,color='tab:orange',ls=':',label='0.5 m start threshold');ts.set(xlabel='Future time (s)',ylabel='Displacement (m)',title=f'initial speed={speed:.3f} m/s\nlast-window chord speed={end:.3f} m/s');ts.legend(fontsize=8);
                pts=np.concatenate((h[i,h[i,:,9]>0,:2],tar[i,v[i]]));lo=pts.min(0)-8;hi=pts.max(0)+8;ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);
                examples.append(dict(file=f'{name.replace(":","_")}_{picked[name]}.png',scenario_id=r['scenario_id'],actor_index=i,split=split,proxy=key,target=positive,initial_speed_mps=speed,max_displacement_m=float(disp.max()),end_chord_speed_mps=end,valid_future_knots=int(v[i].sum()),scope='MOTION_PROXY_NOT_INTENT'));
                fig.savefig(out/f'{name.replace(":","_")}_{picked[name]}.png',dpi=130);plt.close(fig)
    result=dict(scope='SOURCE_BOUND_CACHE_VISUAL_REVIEW_NOT_CAUSAL_OR_RAW_SENSOR_TRUTH',cache_summary_sha256=file_sha(cache/'summary.json'),counts=dict(counts),selected=dict(picked),examples=examples,selection='FIRST_ELIGIBLE_DIAGNOSTIC_NOT_RANDOM',training_allowed=False,formal_sc=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--plots-per-class',type=int,default=6);a=p.parse_args();run(a.cache,a.output,a.plots_per_class)
