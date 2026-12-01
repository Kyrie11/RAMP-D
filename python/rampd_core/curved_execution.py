"""Declared continuous execution adapter: only replay-verified controls.
No neural score authorizes actions. A simulated point observation is not a
real sensor certificate; a violation invalidates the scoped task certificate.
"""
from fractions import Fraction as Q
from .curved_branch_reference import solve,box,INITIAL,PREFIX,TAILS,GOAL
from .safe_continuation import start_sc_execution,advance_sc_execution,SCExecutionError

class Execution:
    def __init__(self,certs,initial,*,worlds_override=None):
        # Reverify from the original witnesses; never authorize from a summary.
        from copy import deepcopy
        certs=deepcopy(certs)
        proof=solve(certs,return_kernel=True,worlds_override=deepcopy(worlds_override))
        if not isinstance(proof,tuple) or proof[0]['status']!='VERIFIED_RESTRICTED_CURVED_CONDITIONAL_POLICY':raise SCExecutionError('UNVERIFIED_EXECUTION_SUPPORT')
        self.report,self.kernel=proof
        self._certs=certs;self.budget=start_sc_execution(self.kernel,'root');self.time=Q(0);self.branch=None;self.index=0;self._pending=None;self.failed=False;self.done=False;self.current=tuple(initial)
        self._require(box(INITIAL).contains(initial),'INITIAL_OUTSIDE_SUPPORT')
    @property
    def pending(self):
        # Read-only diagnostic snapshot, not the internal authorization witness.
        from copy import deepcopy
        return deepcopy(self._pending)
    def _require(self,ok,reason):
        if not ok:self.failed=True;raise SCExecutionError(reason)
    def next_control(self):
        self._require(not self.failed and not self.done and self._pending is None,'EXECUTION_NOT_READY')
        if self.branch is None:cert=self._certs['prefix'][0];u=PREFIX
        else:cert=self._certs[self.branch][self.index];u=TAILS[self.branch][self.index]
        self._require(box(cert['initial']).contains(self.current),'STATE_OUTSIDE_CERTIFIED_INITIAL_BOX')
        self._require(self.budget.remaining_completion_s>=1,'COMPLETION_BUDGET_EXHAUSTED')
        self._pending=cert;return dict(start=str(self.time),duration='1',jerk=u[0],steering_rate=u[1],remaining_rank=self.budget.remaining_rank,remaining_completion=str(self.budget.remaining_completion_s))
    def observe(self,time,state,observation):
        try:
            return self._observe(time,state,observation)
        except Exception as exc:
            self.failed=True
            if isinstance(exc,SCExecutionError):raise
            raise SCExecutionError("MALFORMED_EXECUTION_OBSERVATION") from exc
    def _observe(self,time,state,observation):
        from dataclasses import replace
        self._require(type(time) in (int,str,Q),'INVALID_OBSERVATION_CLOCK')
        self._require(not self.failed and self._pending is not None and Q(time)==self.time+1,'INVALID_OBSERVATION_CLOCK')
        self._require(box(self._pending['endpoint']).contains(state),'STATE_OUTSIDE_CERTIFIED_POST')
        if self.branch is None:
            self._require(observation in TAILS,'UNKNOWN_PUBLIC_OBSERVATION')
            self.budget=advance_sc_execution(self.kernel,self.budget,observation,observation);self.branch=observation
        else:
            self._require(observation==self.branch,'OBSERVATION_CONTRADICTS_SUPPORT')
            self.index+=1;self.budget=replace(self.budget,remaining_completion_s=self.budget.remaining_completion_s-1)
            if self.index==len(TAILS[self.branch]):
                self._require(box(GOAL).contains(state),'TERMINAL_NOT_ACCEPTED');self.done=True
        self.time=Q(time);self.current=tuple(state);self._pending=None
        return dict(time=str(self.time),branch=self.branch,rank=self.budget.remaining_rank,remaining_completion=str(self.budget.remaining_completion_s),done=self.done)
