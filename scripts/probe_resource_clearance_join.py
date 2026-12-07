#!/usr/bin/env python3
"""Original V2 return task, clearance-guided new nominal controls, tube hint,
full Native verification and committed numeric execution. No learned safety or
CARLA authorization. Proposal work counted in the shared soft budget."""
import argparse,copy,hashlib,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.resource_clearance_proposal import clearance_paths,tube_boundary_pads
from rampd_core.curved_branch_reference import INITIAL,digest,generate
from rampd_core.multistage_resource_planner import ResourceExecution,search,verify_candidate,check_public
from rampd_core.learning.multistage_search_value import budget_selector
from probe_multistage_search_value import nominal_penalty
from replay_curved_execution import plant


def proposal_factory(task,receipts):
    """Root-only known INITIAL and two observation groups. Nominal proposals
    can fail. Never authorize via the LP or local error estimates."""
    def propose(end,checks,integrations):
        c=i=0
        def result(paths=(),status='PROPOSAL_ONLY'):
            return dict(paths=list(paths),checks=c,integrations=i,status=status)
        if time.perf_counter()>=end or checks is not None and checks<10 or integrations is not None and integrations<12:return result(status='SKIPPED_ADMISSION')
        q=clearance_paths(task,deadline=end);receipts.append(dict(stage='NOMINAL_CLEARANCE',**q))
        if not q['paths']:return result(status=q['status'])
        pads={};pv=.02;aud=[]
        for branch,p in enumerate(q['paths']):
            prev=INITIAL;cert=[]
            for u in p:
                if time.perf_counter()>=end:return result(status='PROPOSAL_DEADLINE')
                i+=1
                try:s=generate(prev,[u],max_step_s=.0078125)[0]
                except ValueError:return result(status='PROPOSAL_NATIVE_UNKNOWN')
                cert.append(s);prev=s['endpoint']
            if time.perf_counter()>=end:return result(status='PROPOSAL_DEADLINE')
            c+=1;v=verify_candidate(task,INITIAL,p,cert,str(2*branch));vnom=2+sum(u[0]*(5.5-k) for k,u in enumerate(p))
            # This padding is a local candidate-generation hint, not a bound
            # valid for another path. Final verifier uses original task/DIST.
            pv=max(pv,abs(v['endpoint'][3][0]-vnom)+.005,abs(v['endpoint'][3][1]-vnom)+.005)
            for rid,z in tube_boundary_pads(p,cert,q['windows'][str(branch)]).items():pads[branch,rid]=z
            aud.append(dict(world=str(2*branch),status=v['status'],constraint_evidence=v['constraint_evidence']))
        receipts.append(dict(stage='LOCAL_TUBE_HINT',candidate_audits=aud,pads=[dict(branch=b,resource=r,entry=p[0],exit=p[1]) for (b,r),p in sorted(pads.items())],velocity_pad=pv,scope='LOCAL_HINT_NOT_UNIFORM_BOUND'))
        q2=clearance_paths(task,deadline=end,pads_by_branch=pads,pad_v=pv);receipts.append(dict(stage='REVISED_CLEARANCE',**q2));return result(q2['paths'],q2['status'])
    return propose


def run(source,out,seconds=45.,max_checks=64,ranking='cheap',cycle=None,weights=None):
    out.mkdir(parents=True,exist_ok=False);f=source/'families.json';row=next(r for r in json.loads(f.read_text()) if r['family']=='return');task=row['task'];assert digest(task)==row['task_digest'];bank=list(map(lambda p:tuple(map(tuple,p)),row['bank']));ws=tuple(task['worlds']);point=[sum(x)/2 for x in INITIAL];receipts=[]
    def cheap(w,p):return nominal_penalty(task,w,p)
    def choose(remaining,observed):return budget_selector(task,ws,{c:cheap(*c) for c in remaining})(remaining,observed)
    b=search(task,INITIAL,ws,0,bank,first=True,max_step_s=.0078125,stop_when_no_bundle=True,soft_seconds=seconds,max_checks=max_checks,selector=choose)
    result=dict(scope='ORIGINAL_DECLARED_RETURN_RESOURCE_CLEARANCE_PIPELINE_NOT_FORMAL_REA_OR_PHYSICAL_AUTHORIZATION',source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),task=task,task_digest=row['task_digest'],ranking=ranking,weights=weights,baseline={k:b[k] for k in ('status','checks','integrations','elapsed_s','completion_certified','finite_stop_reason')},proposal_receipts=receipts,episodes=[],training_allowed=False,formal_sc=False,physical_authorization=False)
    def save():(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    save();e=ResourceExecution(task,INITIAL,point,require_commit=True);opts=dict(reuse_fine=True,coarse_max_checks=8,proposal_min_seconds=2.,verification_reserve_seconds=3.,proposer=proposal_factory(task,receipts),selector=choose,expanded_selector=choose);ranker=None
    if ranking!='cheap':
        from rampd_core.learning.adaptive_bank_ranker import AdaptiveBankRanker
        from probe_dynamic_task_value import forecast
        if ranking!='cv' and cycle is None:raise ValueError('bound weights required')
        def pred(paths,end):
            s,w,_=forecast(task,paths,cycle,ranking,0.,end,prefix_v2=True,return_history=True,history_on=True)
            return {p:max(0.,-v['score']) for p,v in s.items()},w
        ranker=AdaptiveBankRanker(task,ws,cheap,pred,deadline=time.perf_counter()+seconds-.1)
        opts.update(fine_selector=ranker,expanded_selector=ranker.expanded)
    r=e.managed_cycle(bank,soft_seconds=seconds,max_checks=max_checks,staged_refinement=opts);result['managed']={k:v for k,v in r.items() if k not in ('certificate','policy')};result['ranking_work']=[] if ranker is None else ranker.work;save()
    if r['commit']:
        check_public(task,ws,{w:z['path'] for w,z in r['policy'].items()},0);(out/'root_policy.json').write_text(json.dumps(r['policy'],allow_nan=False))
        for truth in ws:
            eng=copy.deepcopy(e);cur=r;trace=[]
            for k in range(task['horizon']):
                if k:cur=eng.managed_cycle([],soft_seconds=seconds,max_checks=0)
                if not cur['commit']:
                    trace.append(dict(status=cur['status'],checks=cur['checks'],integrations=cur['integrations'],post=None));break
                x,_=plant(eng.point,cur['control'],(0.,0.),cur['certificate']);post=eng.observe(k+1,x,task['worlds'][truth]['observations'][k],commit=cur['commit']);trace.append(dict(status=cur['status'],checks=cur['checks'],integrations=cur['integrations'],commit=cur['commit'],post=post))
            result['episodes'].append(dict(world=truth,completed=bool(trace[-1]['post'] and trace[-1]['post']['task_completed']),trace=trace));save()
    print({k:result[k] for k in ('baseline','managed')},'completed',sum(x['completed'] for x in result['episodes']));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--budget',type=float,default=45.);p.add_argument('--max-checks',type=int,default=64);p.add_argument('--ranking',choices=['cheap','cv','base','persistent_pre','feedback'],default='cheap');p.add_argument('--persistent-run',type=Path);p.add_argument('--feedback-run',type=Path);p.add_argument('--factual-run',type=Path);a=p.parse_args();cycle=weights=None
    if a.ranking not in ('cheap','cv'):
        if not all((a.persistent_run,a.feedback_run,a.factual_run)):raise ValueError('bound checkpoints required')
        import torch
        from probe_prediction_resource_planner import load_models
        from rampd_core.learning.planning_resource_score import ResourcePredictionCycle
        torch.set_num_threads(1);b,pm,f,weights,groups=load_models(a.persistent_run,a.feedback_run,a.factual_run);cycle=ResourcePredictionCycle(b,pm,f,groups=groups)
    run(a.source,a.output,a.budget,a.max_checks,a.ranking,cycle,weights)
