#!/usr/bin/env python3
"""Review bounded world expansion before and AFTER feedback, on same scenes.
Only hypothetical paths/cutoff features select worlds. Labels are used later
for review, never for proposal queries. No proof about ungenerated worlds.
"""
import argparse,json,sys,copy,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.collate import collate
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.learning.persistent_actor_modes import PersistentActorModes,atom_mass,materialize_top_worlds
from rampd_core.learning.joint_response_rollout import JointResponseRollout,response_allowed
from rampd_core.learning.world_witness_expansion import response_queries,expand_queries,refined_response
from rampd_core.learning.trajectory_response_mass import trajectory_first_hit_mass,allowed_mass_range
from probe_persistent_actor_modes import setup
from rampd_core.learning.task_world_selection import choose_refined_pool,partial_prediction_review


def bind(m,run,kind,seed,binding,cache_sha):
    report=json.loads((run/'summary.json').read_text());ck=run/f'{kind}_{seed}.pt';entry=next((r for r in report['results'] if r['kind']==kind and r['seed']==seed),None)
    if not entry or file_sha(ck)!=entry['checkpoint_sha256'] or report['base_binding']!=binding or report['cache_summary_sha256']!=cache_sha:raise ValueError('checkpoint provenance')
    state=torch.load(ck,map_location='cpu',weights_only=True)
    # Binding a hash to a run report alone is insufficient: verify embedded frozen base.
    for key,value in m.base.state_dict().items():
        if not torch.equal(value,state['base.'+key]):raise ValueError('embedded base mismatch '+key)
    m.load_state_dict(state);m.eval();return report,entry,file_sha(ck)


@torch.no_grad()
def review(a):
    torch.set_num_threads(1)
    with torch.enable_grad():sets,base,family,binding,cache_sha,gate=setup(a)
    if a.fixture:
        adapter=JointResponseRollout(copy.deepcopy(base));hashes={}
        if a.persistent_run:
            s=json.loads((a.persistent_run/'summary.json').read_text())
            if s['scope']!='FIXTURE_ONLY':raise ValueError('fixture checkpoint scope')
            m=PersistentActorModes(copy.deepcopy(base),local_modes=s['local_modes'],motion_basis=s.get('motion_basis','legacy_additive'));_,e,h=bind(m,a.persistent_run,a.kind,a.seed,binding,None);groups=e['groups'];hashes['persistent']=h
        else:m=PersistentActorModes(copy.deepcopy(base),local_modes=9);groups=('speed','gap','queue','conflict')
        if a.feedback_run:
            if json.loads((a.feedback_run/'summary.json').read_text())['scope']!='FIXTURE_ONLY':raise ValueError('fixture feedback scope')
            _,_,h=bind(adapter,a.feedback_run,a.feedback_kind,a.seed,'DECLARED_FIXTURE_NOT_REAL',None);hashes['feedback']=h
        scope='FIXTURE_EXPANSION_SOFTWARE_ONLY'
    else:
        if not a.persistent_run or not a.feedback_run:raise ValueError('need persistent and feedback runs')
        s=json.loads((a.persistent_run/'summary.json').read_text());m=PersistentActorModes(copy.deepcopy(base),local_modes=s['local_modes'],motion_basis=s.get('motion_basis','legacy_additive'));r,e,h=bind(m,a.persistent_run,a.kind,a.seed,binding,cache_sha);groups=e['groups'];adapter=JointResponseRollout(copy.deepcopy(base));_,_,h2=bind(adapter,a.feedback_run,a.feedback_kind,a.seed,binding,cache_sha);hashes=dict(persistent=h,feedback=h2);scope='FACTUAL_LOGGED_EGO_REUSED_DEV_BOUNDED_PROPOSAL_REVIEW'
    m.eval();adapter.eval();rows=[]
    for row in sets['validation'][:a.limit]:
        b=collate([row]);x=b['inputs'];c=b['candidate'];anchor=x['history'][:,:,-1,:2];p=m(x,c,feature_groups=groups)
        actors=((x['actor_mask']&(x['category'][...,0]>.5)&(x['history'][:,:,-1,4:6].norm(dim=-1)<.3))[0]).nonzero().flatten().tolist();actors=[i for i in actors if i!=0]
        if not actors:continue
        queries=response_queries(p,anchor[0],actors);order=sorted(queries,key=lambda q:(q.split(':')[1]=='wait',int(q.split(':')[0]),q))
        # Offline evaluation mask used only AFTER proposal production.
        exact=atom_mass(p,anchor);allowed,selected=response_allowed(x,b['target'],b['valid']);full_mass=(exact*allowed).sum(-1)
        for budget in a.budgets:
            for kind in (('likelihood','witness','hybrid') if a.hybrid else ('likelihood','witness')):
                diagnostics=None
                if kind=='hybrid':prop,refined,diagnostics=choose_refined_pool(p,x,c,adapter,actors,budget=budget,max_query_actors=a.max_query_actors,pool_multiplier=a.pool_multiplier)
                else:
                    prop=materialize_top_worlds(p,budget=budget) if kind=='likelihood' else expand_queries(p,queries,budget=budget,query_priority=order)
                    refined=adapter.refine_worlds(x,c,prop)
                xy=torch.stack([r['xy'] for r in prop['worlds']])[None];w=torch.tensor([[r['probability'] for r in prop['worlds']]],dtype=torch.float64);r=torch.tensor([prop['residual']],dtype=torch.float64)
                pre=trajectory_first_hit_mass(xy.double(),anchor.double(),w,r);post=refined_response(refined,anchor)
                def coverage(dist):
                    bins=dist['hit_bins'][0];positive=w[0]>0;H=xy.shape[-2];found=0;available=0
                    for name,(i,mask) in queries.items():
                        if not (mask&p['local_log_weights'][0,:,i].isfinite()).any():continue
                        available+=1;typ=name.split(':')[1];hit=(bins[:,i]==0) if typ=='wait' else ((bins[:,i]>0)&(bins[:,i]<=H//2)) if typ=='early' else bins[:,i]>H//2
                        found+=int((hit&positive).any())
                    am=allowed_mass_range(dist['mass'],allowed,r);info=selected&am['informative'];bounds=partial_prediction_review(dist['mass'],allowed,r);return dict(brier_lower_sum=float(bounds['brier_lower'][selected].sum()),brier_upper_sum=float(bounds['brier_upper'][selected].sum()),horizon_width_sum=float(bounds['horizon_width'][selected].sum()),evaluated=int(selected.sum()),nll_lower_sum=float(-bounds['allowed_upper'][info].log().sum()) if info.any() and (bounds['allowed_upper'][info]>0).all() else None,nll_upper_sum=float(-bounds['allowed_lower'][info].log().sum()) if info.any() and (bounds['allowed_lower'][info]>0).all() else None,query_covered=found,query_available=available,zero_allowed_represented=int(am['zero_represented'][selected].sum()),informative=int(info.sum()),mean_allowed_lower=float(am['lower'][info].mean()) if info.any() else None)
                # Full pre-feedback factored marginals must be inside the subset residual bounds.
                tol=2e-6
                if (pre['mass']-exact>tol).any() or (exact-pre['mass']-r[:,None,None]>tol).any():raise ValueError('subset marginal not contained')
                rows.append(dict(scene=row['scenario_id'],budget=budget,kind=kind,actors=len(actors),worlds=len(prop['worlds']),represented_mass=prop['represented_mass'],residual=prop['residual'],pre=coverage(pre),post=coverage(post),full_factored_zero=int(((full_mass==0)&selected).sum()),post_changed_bins=int((pre['hit_bins']!=post['hit_bins']).sum()),selection=diagnostics))
    if not rows:raise ValueError('no eligible review scenes')
    summary=[]
    for budget in a.budgets:
        for kind in (('likelihood','witness','hybrid') if a.hybrid else ('likelihood','witness')):
            rr=[z for z in rows if z['budget']==budget and z['kind']==kind];n=sum(z['post']['evaluated'] for z in rr);summary.append(dict(post_brier_bounds=[sum(z['post'][k] for z in rr)/n for k in ('brier_lower_sum','brier_upper_sum')],post_mean_horizon_width=sum(z['post']['horizon_width_sum'] for z in rr)/n,evaluated=n,mean_pool_worlds=statistics.mean(z['selection']['pool_worlds'] for z in rr) if kind=='hybrid' else None,budget=budget,kind=kind,scenes=len(rr),mean_represented_mass=statistics.mean(z['represented_mass'] for z in rr),full_factored_zero=sum(z['full_factored_zero'] for z in rr),pre_queries=sum(z['pre']['query_covered'] for z in rr),post_queries=sum(z['post']['query_covered'] for z in rr),queries_available=sum(z['pre']['query_available'] for z in rr),pre_zero=sum(z['pre']['zero_allowed_represented'] for z in rr),post_zero=sum(z['post']['zero_allowed_represented'] for z in rr),changed_bins=sum(z['post_changed_bins'] for z in rr)))
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'rows.jsonl').write_text(''.join(json.dumps(z,allow_nan=False)+'\n' for z in rows));out=dict(scope=scope,hashes=hashes,base_binding=binding,split_gate=gate,summary=summary,real_world_residual=None,formal_sc=False,training_allowed=False,online_allowed=False);(a.output/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=2));return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true');p.add_argument('--cache',type=Path);p.add_argument('--original-cache',type=Path);p.add_argument('--run',type=Path);p.add_argument('--persistent-run',type=Path);p.add_argument('--feedback-run',type=Path);p.add_argument('--kind',default='local_response');p.add_argument('--feedback-kind',default='geometry_joint_response');p.add_argument('--seed',type=int,default=7);p.add_argument('--limit',type=int,default=20);p.add_argument('--budgets',type=int,nargs='+',default=[8,16,32]);p.add_argument('--hybrid',action='store_true');p.add_argument('--max-query-actors',type=int,default=8);p.add_argument('--pool-multiplier',type=int,default=3);p.add_argument('--output',type=Path,required=True);review(p.parse_args())
