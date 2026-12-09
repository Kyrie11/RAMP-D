#!/usr/bin/env python3
"""Historical straight hard family: staged discovery and committed execution."""
import argparse,json,sys,time,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,digest,generate
from rampd_core.multistage_resource_planner import ResourceExecution,search,verify_candidate,check_public
from probe_multistage_velocity_planner import task_and_bank
from probe_continuous_public_control import path,slacks,state
from probe_tube_control_refinement import propose
from replay_curved_execution import plant
from scipy.optimize import minimize


def root_proposer(task, *, allow_declared_obstacles=False, proposal_forecast=None, proposal_receipts=None):
    if task['horizon']!=6 or tuple(task['worlds'])!=('0','1','2','3') or task.get('geometry') is not None or (not allow_declared_obstacles and any(z['obstacles'] for z in task['worlds'].values())):raise ValueError('historical straight root proposal only')
    def run(deadline,checks,integrations):
        c=i=0
        def ret(paths=(),status='PROPOSAL_ONLY'):return dict(paths=list(paths),checks=c,integrations=i,status=status)
        if (checks is not None and checks<10) or (integrations is not None and integrations<12) or time.perf_counter()>=deadline:return ret(status='SKIPPED_ADMISSION')
        nominal=minimize(lambda z:-z[3],[.5,.5,.5,-1.],bounds=[(0.,1.)]*3+[(-10,10)],constraints=[{'type':'ineq','fun':lambda z:[v-z[3] for v in slacks(task,z)]}],method='SLSQP',options={'maxiter':80,'ftol':1e-10})
        z=nominal.x;pads=[]
        for w,p in zip(('0','2'),(path(z[0],z[1],True),path(z[0],z[2],False))):
            cert=[];prev=INITIAL
            for u in p:
                if time.perf_counter()>=deadline:return ret(status='PROPOSAL_DEADLINE')
                i+=1
                try:seg=generate(prev,[u],max_step_s=.0078125)[0]
                except ValueError:return ret(status='PROPOSAL_INTEGRATION_UNKNOWN')
                cert.append(seg);prev=seg['endpoint']
            if time.perf_counter()>=deadline:return ret(status='PROPOSAL_DEADLINE')
            c+=1;r=verify_candidate(task,INITIAL,p,cert,w);x,v,_=state(p,6);e=r['endpoint'];pads.append([max(0.,x-e[0][0]),max(0.,e[0][1]-x),max(0.,v-e[3][0]),max(0.,e[3][1]-v)])
        if time.perf_counter()>=deadline:return ret(status='PROPOSAL_DEADLINE')
        z=propose(task,z,pads).x
        if time.perf_counter()>=deadline:return ret(status='PROPOSAL_DEADLINE')
        base_paths=[path(z[0],z[1],True),path(z[0],z[2],False)]
        if proposal_forecast is not None and deadline-time.perf_counter()>.25:
            from task_conditioned_proposal import propose_risk_variant
            scores,work=proposal_forecast(base_paths,deadline-.1)
            if all(p in scores for p in base_paths) and time.perf_counter()<deadline:
                variant=propose_risk_variant(task,z,pads,[scores[p] for p in base_paths],deadline=deadline)
                proposal_receipts.append(dict(work=work,**variant))
                # Deterministic fallback retained; learned variant cannot certify.
                if time.perf_counter()<deadline:base_paths+=variant['paths']
            else:proposal_receipts.append(dict(status='FORECAST_UNAVAILABLE',work=work))
        return ret(base_paths)
    return run


def run(source,out,seconds=30.,max_checks=64,family=0,dynamic_family=None,ranking="fixed",cycle=None,weights=None,sc_work_run=None,memoize_slabs=False,skip_baseline=False,task_proposal=False,forecast_knots=30):
    out.mkdir(parents=True,exist_ok=False)
    row=next(r for r in json.loads((source/'rows.json').read_text()) if r['family']==family);task=copy.deepcopy(row['task']);
    if dynamic_family is not None:
        from probe_dynamic_task_value import families
        overlay=next(t for n,t,_ in families(True) if n==dynamic_family)
        for w in task['worlds']:task['worlds'][w]['obstacles']=copy.deepcopy(overlay['worlds'][w]['obstacles'])
    bank=task_and_bank()[1];ws=tuple(task['worlds']);pt=[sum(x)/2 for x in INITIAL]
    baseline=None if skip_baseline else search(task,INITIAL,ws,0,bank,first=True,max_step_s=.0078125,stop_when_no_bundle=True,soft_seconds=seconds,max_checks=max_checks)
    base=None if baseline is None else {k:baseline[k] for k in ('status','checks','integrations','elapsed_s','completion_certified','finite_stop_reason','timing_breakdown')}
    e=ResourceExecution(task,INITIAL,pt,require_commit=True)
    proposal_receipts=[]
    if task_proposal and (dynamic_family is None or ranking not in ('cv','base','persistent_pre','feedback')):raise ValueError('task proposal requires explicit forecast mode and dynamic overlay')
    def proposal_forecast(paths,end):
        from probe_dynamic_task_value import forecast
        scores,work,_=forecast(task,paths,cycle,ranking,0.,end,prefix_v2=True,forecast_knots=forecast_knots)
        return scores,work
    opts=dict(reuse_fine=True,memoize_slabs=memoize_slabs,coarse_max_checks=8,proposal_min_seconds=2.,verification_reserve_seconds=2.,proposer=root_proposer(task,allow_declared_obstacles=dynamic_family is not None,proposal_forecast=proposal_forecast if task_proposal else None,proposal_receipts=proposal_receipts));ranker=None
    if ranking!='fixed':
        from probe_multistage_search_value import nominal_penalty
        from rampd_core.learning.multistage_search_value import budget_selector
        opts['selector']=budget_selector(task,ws,{(w,p):nominal_penalty(task,w,p) for w in ws for p in bank})
        # Match the cheap part of the learned enlarged-bank selector.
        opts['expanded_selector']=lambda remaining,observed: budget_selector(task,ws,{(w,p):nominal_penalty(task,w,p) for w,p in remaining})(remaining,observed)
    if ranking=='sc_work':
        from rampd_core.learning.sc_work_pilot import WorkRanker
        from rampd_core.datasets.factual_dataset import file_sha
        if sc_work_run is None:raise ValueError('SC pilot checkpoint required')
        model=json.loads((sc_work_run/'model.json').read_text());receipt=json.loads((sc_work_run/'summary.json').read_text())
        if receipt['model_sha256']!=file_sha(sc_work_run/'model.json'):raise ValueError('SC model binding')
        ranker=WorkRanker(task,ws,lambda w,p:nominal_penalty(task,w,p),model);opts.update(fine_selector=ranker,expanded_selector=ranker)
    elif ranking not in ('fixed','cheap'):
        if dynamic_family is None or ranking!='cv' and cycle is None:raise ValueError('dynamic overlay and bound model required')
        from rampd_core.learning.adaptive_bank_ranker import AdaptiveBankRanker
        from probe_dynamic_task_value import forecast
        def predict(paths,end):
            scores,work,_=forecast(task,paths,cycle,ranking,0.,end,prefix_v2=True,forecast_knots=forecast_knots)
            return {p:max(0.,-q['score']) for p,q in scores.items()},work
        ranker=AdaptiveBankRanker(task,ws,lambda w,p:nominal_penalty(task,w,p),predict,deadline=time.perf_counter()+seconds-.1)
        opts.update(fine_selector=ranker,expanded_selector=ranker.expanded)
    r=e.managed_cycle(bank,soft_seconds=seconds,max_checks=max_checks,staged_refinement=opts)
    result=dict(scope='DECLARED_STRAIGHT_HARD_FAMILY_MANAGED_INTEGRATION_NOT_LEARNED_REA_OR_PHYSICAL_AUTHORIZATION',family=family,dynamic_overlay=dynamic_family,ranking=ranking,weights=weights,forecast_knots=forecast_knots,task_proposal=task_proposal,proposal_receipts=proposal_receipts,ranking_work=[] if ranker is None else ranker.work,task=task,baseline=base,managed={k:v for k,v in r.items() if k not in ('certificate','policy')},task_digest=digest(task),episodes=[],training_allowed=False,formal_sc=False,physical_authorization=False)
    def save():(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    save()
    if r['commit'] is not None:
        check_public(task,ws,{w:z['path'] for w,z in r['policy'].items()},0)
        variants={tuple(tuple(u) for u in p) for rec in proposal_receipts for p in rec.get('paths',[])}
        result['selected_variant_worlds']=[w for w,z in r['policy'].items() if tuple(tuple(u) for u in z['path']) in variants]
        (out/'root_policy.json').write_text(json.dumps(r['policy'],allow_nan=False))
        for truth in ws:
            eng=copy.deepcopy(e);cur=r;trace=[]
            for k in range(task['horizon']):
                if k:cur=eng.managed_cycle([],soft_seconds=seconds,max_checks=0)
                if not cur['commit']:
                    trace.append(dict(status=cur['status'],checks=cur['checks'],integrations=cur['integrations'],post=None));break
                x,_=plant(eng.point,cur['control'],(0.,0.),cur['certificate']);post=eng.observe(k+1,x,task['worlds'][truth]['observations'][k],commit=cur['commit']);trace.append(dict(status=cur['status'],initial_status=cur['initial_status'],checks=cur['checks'],integrations=cur['integrations'],commit=cur['commit'],post=post))
            result['episodes'].append(dict(world=truth,completed=bool(trace[-1]['post'] and trace[-1]['post']['task_completed']),trace=trace));save()
    print(json.dumps({**{k:v for k,v in result.items() if k!='episodes'},'completed':sum(x['completed'] for x in result['episodes'])},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--budget',type=float,default=30.);p.add_argument('--max-checks',type=int,default=64);p.add_argument('--family',type=int,choices=[0,1,2],default=0);p.add_argument('--dynamic-family',choices=['start','slow','direction_change','return']);p.add_argument('--ranking',choices=['fixed','cheap','cv','base','persistent_pre','feedback','sc_work','response_direct'],default='fixed');p.add_argument('--persistent-run',type=Path);p.add_argument('--feedback-run',type=Path);p.add_argument('--factual-run',type=Path);p.add_argument('--sc-work-run',type=Path);p.add_argument('--response-run',type=Path);p.add_argument('--response-variant',choices=['joint_only','joint_plus_pair']);p.add_argument('--forecast-knots',type=int,choices=[30,60],default=30);p.add_argument('--memoize-slabs',action='store_true');p.add_argument('--task-proposal',action='store_true');p.add_argument('--skip-baseline',action='store_true',help='reuse separately audited same-task baseline, not a new baseline claim');a=p.parse_args();cycle=weights=None
    if a.ranking not in ('fixed','cheap','cv','sc_work'):
        import torch
        from probe_prediction_resource_planner import load_models,load_factual_only
        from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
        torch.set_num_threads(1)
        if a.ranking=='response_direct':
            if not all((a.factual_run,a.response_run,a.response_variant)):raise ValueError('diagnostic response and base required')
            from audit_sumo_response_consumer import load_diagnostic_response
            b,f,weights=load_diagnostic_response(a.response_run,a.factual_run,a.response_variant);cycle=ResourcePredictionCycle(b,direct_response=f)
        elif a.ranking=='base':
            if a.factual_run is None:raise ValueError('factual checkpoint required')
            b,weights=load_factual_only(a.factual_run);cycle=ResourcePredictionCycle(b)
        else:
            if not all((a.persistent_run,a.feedback_run,a.factual_run)):raise ValueError('bound model checkpoints required')
            b,pm,f,weights,groups=load_models(a.persistent_run,a.feedback_run,a.factual_run);cycle=ResourcePredictionCycle(b,pm,f,groups=groups)
    run(a.source,a.output,a.budget,a.max_checks,a.family,a.dynamic_family,a.ranking,cycle,weights,a.sc_work_run,a.memoize_slabs,a.skip_baseline,a.task_proposal,a.forecast_knots)
