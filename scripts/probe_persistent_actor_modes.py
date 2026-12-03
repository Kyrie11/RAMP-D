#!/usr/bin/env python3
"""Bounded persistent local-mode and grouped-feature diagnostic. Real cache must
pass original checkpoint binding. Fixture results are not driver evidence."""
import argparse,copy,json,sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from rampd_core.datasets.factual_dataset import load_cache,file_sha,cache_metadata
from rampd_core.datasets.split_manifest import validate_external_evaluation
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.masked_losses import joint_nll
from rampd_core.learning.joint_response_rollout import response_allowed,auxiliary_nll
from rampd_core.learning.persistent_actor_modes import PersistentActorModes,factored_nll,atom_mass,soft_mass,representative_top
from rampd_core.learning.trajectory_density_response import density_first_hit
from rampd_core.learning.response_distribution_review import distribution_review,paired_brier_delta_bounds
from probe_joint_response_rollout import fixtures,batches,evaluate

GROUPS=('speed','gap','queue','conflict')

def setup(a):
    if a.fixture:
        sets=fixtures();torch.manual_seed(1);base=FactualJointModel(16,3,4);opt=torch.optim.Adam(base.parameters(),lr=.004)
        for _ in range(3):
            for b in batches(sets['training']):
                l=joint_nll(base(b['inputs'],b['candidate']),b['target'],b['valid']);opt.zero_grad();l.backward();opt.step()
        return sets,base,'gaussian','DECLARED_FIXTURE',None,None
    if not all((a.cache,a.original_cache,a.run)):raise ValueError('need cache, original-cache, run')
    sets,summary=load_cache(a.cache);r=json.loads((a.run/'training_report.json').read_text());old=json.loads((a.original_cache/'summary.json').read_text());w=a.run/'weights.pt';s=r['settings']
    if file_sha(w)!=r['weights_sha256'] or file_sha(a.original_cache/'summary.json')!=r['cache_summary_sha256'] or old['manifest_sha256']!=r['cache_manifest_sha256'] or old['settings']!=summary['settings']:raise ValueError('checkpoint/cache binding')
    om,_,_=cache_metadata(a.original_cache);nm,_,_=cache_metadata(a.cache);gate=validate_external_evaluation(om,nm)
    base=FactualJointModel(s['d'],s['modes'],s['neighbors'],**{k:s.get(k,False) for k in ('motion_context','soft_gate','query_modes','local_history','anchor_cv','trajectory_modes')});base.load_state_dict(torch.load(w,map_location='cpu',weights_only=True));base.require_prefix_consistent_mode_prior()
    return {k:sorted(v,key=lambda x:x['scenario_id'])[:a.limit] for k,v in sets.items()},base,s.get('objective','gaussian'),file_sha(w),file_sha(a.cache/'summary.json'),gate

@torch.no_grad()
def eval_local(m,rows,groups,family):
    m.eval();P=[];A=[];err=nll=n=se=sn=0.;div=[]
    for b in batches(rows):
        p=m(b['inputs'],b['candidate'],feature_groups=groups);a,sel=response_allowed(b['inputs'],b['target'],b['valid']);anchor=b['inputs']['history'][:,:,-1,:2];mass=atom_mass(p,anchor);P.extend(mass[sel].tolist());A.extend(a[sel].tolist())
        div.extend((mass[sel]>0).sum(-1).tolist());v=b['valid'];y=torch.where(v[...,None],b['target'],0.);xy=torch.where(v[...,None],representative_top(p),0.);e=(xy-y).norm(dim=-1);err+=float(e.sum());nk=int(v.sum());n+=nk;nll+=float(factored_nll(p,b['target'],v,family=family))*nk;ms=(sel&~a[...,0])[...,None]&v;se+=float(e[ms].sum());sn+=int(ms.sum())
    p=np.array(P);a=np.array(A,dtype=bool);r=distribution_review(p,a);known=a[:,0]!=a[:,1:].any(1);y=~a[:,0];prob=1-p[:,0]
    return dict(ADE=err/n,NLL=nll/n,start_ADE=se/sn if sn else None,AP=float(average_precision_score(y[known],prob[known])) if y[known].any() else None,Brier=float(np.mean((prob[known]-y[known])**2)) if known.any() else None,mean_nonzero_time_bins=float(np.mean(div)),hard_response=r),p,a

@torch.no_grad()
def eval_density(m,rows,family):
    P=[];A=[];m.eval()
    for b in batches(rows):
        a,sel=response_allowed(b['inputs'],b['target'],b['valid']);p=m(b['inputs'],b['candidate']);
        # Only evaluate the eligible cohort, avoiding padded/non-target work.
        for j in range(len(sel)):
            if not sel[j].any():continue
            d=density_first_hit(dict(xy=p['xy'][j:j+1,:,sel[j]],logits=p['logits'][j:j+1]),b['inputs']['history'][j:j+1,sel[j],-1,:2],family=family);P.extend(d['mass'][0].tolist());A.extend(a[j,sel[j]].tolist())
    p=np.array(P);a=np.array(A,dtype=bool);return distribution_review(p,a)

def main(a):
    if min(a.epochs,a.limit)<1 or not 0<=a.aux<=1 or a.temperature<=0 or not 0<=a.epsilon<1:raise ValueError('pilot settings')
    torch.set_num_threads(1);a.output.mkdir(parents=True,exist_ok=False);sets,base,family,binding,cache_sha,gate=setup(a);base.eval();ref,p0,a0=evaluate(base,sets['validation'],'base',family);density=eval_density(base,sets['validation'],family) if a.density else None
    # Match training and evaluation cohorts across group ablations. This tests
    # cutoff geometry for latent proposal weights, not true dynamics/causality.
    specs=[('local_history',(),0.),('local_geometry',GROUPS,0.),('local_response',GROUPS,a.aux)]
    if a.ablate:specs += [('without_'+g,tuple(x for x in GROUPS if x!=g),a.aux) for g in GROUPS]
    results=[]
    for seed in a.seeds:
        for name,groups,auxw in specs:
            torch.manual_seed(seed);m=PersistentActorModes(copy.deepcopy(base),local_modes=a.local_modes,motion_basis=a.motion_basis);init,_,_=eval_local(m,sets['validation'],groups,family);m.train();opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.002);rng=random.Random(seed);updates=0
            for _ in range(a.epochs):
                ix=list(range(len(sets['training'])));rng.shuffle(ix)
                for b in batches(sets['training'],ix):
                    p=m(b['inputs'],b['candidate'],feature_groups=groups);loss=factored_nll(p,b['target'],b['valid'],family=family);allowed,sel=response_allowed(b['inputs'],b['target'],b['valid']);aux=auxiliary_nll(soft_mass(p,b['inputs']['history'][:,:,-1,:2],temperature=a.temperature,epsilon=a.epsilon),allowed,sel)
                    if auxw and aux is not None:loss=loss+auxw*aux
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_((x for x in m.parameters() if x.requires_grad),5,error_if_nonfinite=True);opt.step();updates+=1
            r,p,y=eval_local(m,sets['validation'],groups,family);assert np.array_equal(a0,y);ck=a.output/f'{name}_{seed}.pt';torch.save(m.state_dict(),ck);r.update(kind=name,seed=seed,groups=groups,aux=auxw,updates=updates,initial_AP=init['AP'],initial_Brier=init['Brier'],initial_zero=init['hard_response']['zero_allowed_mass'],paired=paired_brier_delta_bounds(p,p0,y),checkpoint_sha256=file_sha(ck));results.append(r);print(name,seed,r['ADE'],r['AP'],r['Brier'],r['hard_response']['zero_allowed_mass'],flush=True)
    out=dict(scope='FIXTURE_ONLY' if a.fixture else 'FACTUAL_LOGGED_EGO_REUSED_DEV_FACTORED_PROPOSAL',base_binding=binding,cache_summary_sha256=cache_sha,split_gate=gate,counts={k:len(v) for k,v in sets.items()},density_family=family,baseline=ref,independent_knot_density_review=density,temperature=a.temperature,epsilon=a.epsilon,local_modes=a.local_modes,motion_basis=a.motion_basis,results=results,training_allowed=False,online_allowed=False,formal_sc=False);(a.output/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path);p.add_argument('--original-cache',type=Path);p.add_argument('--run',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--fixture',action='store_true');p.add_argument('--epochs',type=int,default=4);p.add_argument('--limit',type=int,default=100);p.add_argument('--seeds',type=int,nargs='+',default=[7,17,27]);p.add_argument('--ablate',action='store_true');p.add_argument('--density',action='store_true');p.add_argument('--local-modes',type=int,choices=(5,9),default=5);p.add_argument('--motion-basis',choices=('legacy_additive','delayed_replacement','mixed_progress_restart'),default='legacy_additive');p.add_argument('--aux',type=float,default=.15);p.add_argument('--temperature',type=float,default=.12);p.add_argument('--epsilon',type=float,default=1e-5);main(p.parse_args())
