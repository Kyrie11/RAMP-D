"""Optional ranking of unresolved cells and newly generated paths.
Prediction cache is scoped to ONE immutable root and statistical model.
Only ordering changes; it cannot change the verifier roster or certify a path.
"""
import math,time
from .multistage_search_value import budget_selector

class AdaptiveBankRanker:
    def __init__(self,task,support,cheap_penalty,forecast,*,deadline,cheap_checks=4,min_seconds=.25,offset=0):
        if not math.isfinite(deadline) or not math.isfinite(min_seconds) or min_seconds<0 or type(cheap_checks)!=int or cheap_checks<0:raise ValueError('ranker budget')
        self.task=task;self.support=tuple(support);self.cheap=cheap_penalty;self.forecast=forecast;self.deadline=deadline;self.cheap_checks=cheap_checks;self.min_seconds=min_seconds;self.offset=offset;self.extra={};self.attempted=set();self.work=[]
    def select(self,remaining,observed,*,expanded=False):
        remaining=tuple(remaining);paths=list(dict.fromkeys(p for _,p in remaining));new=[p for p in paths if p not in self.attempted]
        if new and (expanded or len(observed)>=self.cheap_checks) and self.deadline-time.perf_counter()>self.min_seconds:
            self.attempted.update(new);t=time.perf_counter();scores,work=self.forecast(new,self.deadline-self.min_seconds)
            if not set(scores)<=set(new) or any(not math.isfinite(v) or v<0 for v in scores.values()):raise ValueError('forecast cost')
            self.extra.update(scores);self.work.append(dict(expanded=expanded,requested=len(new),returned=len(scores),seconds=time.perf_counter()-t,work=work))
        penalties={c:self.cheap(*c)+self.extra.get(c[1],0.) for c in remaining}
        if any(not math.isfinite(v) or v<0 for v in penalties.values()):raise ValueError('ranking cost')
        return budget_selector(self.task,self.support,penalties,self.offset)(remaining,observed)
    def __call__(self,remaining,observed):return self.select(remaining,observed)
    def expanded(self,remaining,observed):return self.select(remaining,observed,expanded=True)
