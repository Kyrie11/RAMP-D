"""Opt-in coarse -> fine -> feedback search with a shared soft deadline.
No stage can authorize a candidate without the existing full-support search.
No preemption of an in-flight native integration or proposer is promised.
"""
import math,time
from .multistage_resource_planner import search


def refine_under_budget(task,initial,support,offset,paths,*,seconds,proposer=None,
                        coarse_fraction=.30,fine_fraction=.30,max_checks=None,
                        max_integrations=None,selector=None,proposal_min_seconds=0.,verification_reserve_seconds=0.):
    if not math.isfinite(seconds) or seconds<0 or not 0<coarse_fraction<1 or not 0<fine_fraction<1 or coarse_fraction+fine_fraction>=1:raise ValueError('refinement budget')
    if any(v is not None and (type(v) is not int or v<0) for v in (max_checks,max_integrations)):raise ValueError('work budget')
    if any(not math.isfinite(v) or v<0 for v in (proposal_min_seconds,verification_reserve_seconds)):raise ValueError('proposal admission budget')
    start=time.perf_counter();deadline=start+seconds;support=tuple(support);bank=list(paths);stages=[];checks=integrations=0;result=None
    def left(cap,used):return None if cap is None else max(0,cap-used)
    def run(name,step,bank,end,sel=None):
        nonlocal checks,integrations,result
        remaining=min(end,deadline)-time.perf_counter()
        if remaining<=0:return False
        r=search(task,initial,support,offset,bank,first=True,soft_seconds=remaining,max_step_s=step,max_checks=left(max_checks,checks),max_integrations=left(max_integrations,integrations),selector=sel)
        checks+=r['checks'];integrations+=r['integrations'];stages.append(dict(stage=name,result=r['status'],checks=r['checks'],integrations=r['integrations'],seconds=r['elapsed_s'],overrun=r['soft_budget_overrun']))
        # Discard any late candidate even if local timing rounded differently.
        if r['completion_certified'] and time.perf_counter()<=deadline:
            result=r;return True
        return False
    if not run('CHEAP_COARSE',.03125,bank,start+seconds*coarse_fraction,selector):
        if not run('FINE_SAME_BANK',.0078125,bank,deadline if proposer is None else start+seconds*(coarse_fraction+fine_fraction),selector):
            if proposer is not None and deadline-time.perf_counter()>proposal_min_seconds+verification_reserve_seconds and (max_checks is None or checks<max_checks) and (max_integrations is None or integrations<max_integrations):
                now=time.perf_counter();proposal=proposer(deadline-verification_reserve_seconds,left(max_checks,checks),left(max_integrations,integrations))
                # Proposal computation may itself invoke Native. It must report
                # its actual work; counts are not inferred from candidate count.
                pc,pi=proposal['checks'],proposal['integrations']
                if any(type(v) is not int or v<0 for v in (pc,pi)) or (max_checks is not None and pc>max_checks-checks) or (max_integrations is not None and pi>max_integrations-integrations):raise ValueError('proposal work budget')
                checks+=pc;integrations+=pi;stages.append(dict(stage='TUBE_PROPOSAL',result='PROPOSAL_ONLY',checks=pc,integrations=pi,seconds=time.perf_counter()-now,overrun=time.perf_counter()>deadline))
                if proposal['paths'] and time.perf_counter()<=deadline-verification_reserve_seconds:run('VERIFY_FEEDBACK',.0078125,list(proposal['paths']),deadline)
            elif proposer is not None:
                stages.append(dict(stage='TUBE_PROPOSAL',result='SKIPPED_ADMISSION',checks=0,integrations=0,seconds=0.,overrun=False))
    elapsed=time.perf_counter()-start
    if elapsed>seconds:result=None
    return dict(status=result['status'] if result else 'UNKNOWN',completion_certified=result is not None,policy=result['policy'] if result else None,result=result,stages=stages,checks=checks,integrations=integrations,elapsed_s=elapsed,budget_s=seconds,soft_budget_overrun=elapsed>seconds,formal_sc=False,online_allowed=False,physical_authorization=False)
