#!/usr/bin/env python3
"""Real-cache/fixture review: independent statistical sampling vs exact pre
marginals and post-feedback empirical response. Never use sample support for SC.
"""
import argparse,copy,json,sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from rampd_core.datasets.collate import collate
from rampd_core.learning.persistent_actor_modes import PersistentActorModes,atom_mass
from rampd_core.learning.joint_response_rollout import JointResponseRollout,response_allowed
from rampd_core.learning.sampled_joint_worlds import sample_joint_assignments,empirical_response
from rampd_core.learning.response_distribution_review import distribution_review,paired_brier_delta_bounds
from audit_persistent_world_expansion import bind
from probe_persistent_actor_modes import setup

@torch.no_grad()
def evaluate(a):
    torch.set_num_threads(1)
    with torch.enable_grad():sets,base,family,binding,cache_sha,gate=setup(a)
    s=json.loads((a.persistent_run/'summary.json').read_text());m=PersistentActorModes(copy.deepcopy(base),local_modes=s['local_modes'],motion_basis=s.get('motion_basis','legacy_additive'));_,e,h=bind(m,a.persistent_run,a.kind,a.seed,binding,cache_sha);adapter=JointResponseRollout(copy.deepcopy(base));_,_,h2=bind(adapter,a.feedback_run,a.feedback_kind,a.seed,'DECLARED_FIXTURE_NOT_REAL' if a.fixture else binding,cache_sha);m.eval();adapter.eval()
    results=[];rows=[];actor_rows=[]
    for draws in a.draws:
        exact_all=[];pre_all=[];post_all=[];allow_all=[];widths=[];mass=[];unique=[];maes=[];post_changes=[];bound_checks=[]
        for ix,row in enumerate(sets['validation'][:a.limit]):
            b=collate([row]);x=b['inputs'];c=b['candidate'];anchor=x['history'][:,:,-1,:2];p=m(x,c,feature_groups=e['groups']);allowed,sel=response_allowed(x,b['target'],b['valid']);
            if not sel.any():continue
            prop,samp=sample_joint_assignments(p,draws=draws,seed=a.sample_seed+ix);xy=torch.stack([r['xy'] for r in prop['worlds']])[None];pre=empirical_response(xy,anchor,samp,assignments=[(r['scene_mode'],r['local_modes']) for r in prop['worlds']]);rr=adapter.refine_worlds(x,c,prop);post=empirical_response(rr['xy'],anchor,samp,assignments=rr['assignments']);exact=atom_mass(p,anchor).double();cdf=exact[...,1:].cumsum(-1);error=float((pre['cdf'][sel]-cdf[sel]).abs().mean());contained=bool(((cdf>=pre['cdf_lower']-1e-7)&(cdf<=pre['cdf_upper']+1e-7))[sel].all());
            for ai in torch.nonzero(sel[0]).flatten().tolist():
                actor_rows.append(dict(scene=row['scenario_id'],actor_index=ai,draws=draws,allowed=allowed[0,ai].tolist(),exact_pre=exact[0,ai].tolist(),sample_pre=pre['mass'][0,ai].tolist(),sample_post=post['mass'][0,ai].tolist()))
            exact_all.extend(exact[sel].tolist());pre_all.extend(pre['mass'][sel].tolist());post_all.extend(post['mass'][sel].tolist());allow_all.extend(allowed[sel].tolist());widths.append(pre['simultaneous_hoeffding_radius']);mass.append(prop['represented_mass']);unique.append(len(prop['worlds']));maes.append(error);bound_checks.append(contained);post_changes.append(int((pre['hit_bins']!=post['hit_bins']).sum()));rows.append(dict(scene=row['scenario_id'],draws=draws,unique=len(prop['worlds']),exact_selected_atom_mass=prop['represented_mass'],pre_cdf_mae=error,pre_within_bound=contained,hoeffding_radius=widths[-1],changed_bins=post_changes[-1]))
        y=np.asarray(allow_all,dtype=bool);base_mass=np.asarray(exact_all);metrics={}
        for name,z in [('exact_pre',base_mass),('sample_pre',np.asarray(pre_all)),('sample_post',np.asarray(post_all))]:
            r=distribution_review(z,y);k=y[:,0]!=y[:,1:].any(1);binary=~y[:,0];p=1-z[:,0];metrics[name]=dict(known_binary=int(k.sum()),positive_binary=int(binary[k].sum()),AP=float(average_precision_score(binary[k],p[k])) if binary[k].any() else None,Brier=float(np.mean((p[k]-binary[k])**2)) if k.any() else None,distribution=r,paired_vs_exact_pre=paired_brier_delta_bounds(z,base_mass,y))
        metrics['sample_post']['paired_vs_sample_pre']=paired_brier_delta_bounds(np.asarray(post_all),np.asarray(pre_all),y)
        results.append(dict(draws=draws,scenes=len(unique),actors=len(y),mean_unique_worlds=statistics.mean(unique),mean_exact_sampled_atom_mass=statistics.mean(mass),mean_pre_cdf_mae=statistics.mean(maes),mean_hoeffding_radius=statistics.mean(widths),pre_scene_bound_checks=sum(bound_checks),changed_bins=sum(post_changes),metrics=metrics))
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'rows.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));(a.output/'actor_rows.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in actor_rows));out=dict(scope='FIXTURE_MC_REVIEW' if a.fixture else 'FACTUAL_LOGGED_EGO_FINITE_PROPOSAL_MC_REVIEW',hashes=dict(persistent=h,feedback=h2),base_binding=binding,split_gate=gate,sample_seed=a.sample_seed,results=results,formal_sc=False,training_allowed=False,online_allowed=False,real_world_residual=None);(a.output/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False));print([(r['draws'],r['mean_pre_cdf_mae'],r['mean_hoeffding_radius'],r['metrics']['sample_post']['AP']) for r in results]);return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true');p.add_argument('--cache',type=Path);p.add_argument('--original-cache',type=Path);p.add_argument('--run',type=Path);p.add_argument('--persistent-run',type=Path,required=True);p.add_argument('--feedback-run',type=Path,required=True);p.add_argument('--kind',default='local_response');p.add_argument('--feedback-kind',default='geometry_joint_response');p.add_argument('--seed',type=int,default=7);p.add_argument('--sample-seed',type=int,default=11);p.add_argument('--draws',type=int,nargs='+',default=[32,64,128]);p.add_argument('--limit',type=int,default=50);p.add_argument('--output',type=Path,required=True);evaluate(p.parse_args())
