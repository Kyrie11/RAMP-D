"""Reuse scoped proof evidence for planning losses, without fake negatives.
The caller must independently authenticate the finite policy and time-cell roster.
No teacher output here is a certificate or training authorization.
"""
import math
import torch
from ..planning_coverage import signature


def finite_policy_targets(rows, *, complete_policy_class=False):
    if type(complete_policy_class) is not bool:raise ValueError('policy-class evidence')
    _,table,_=signature(rows,tuple(rows))
    verdicts={p:v[0] for p,v in table.items()}
    # A single per-world PASS is not a public policy PASS.
    positive=sorted(p for p,v in verdicts.items() if v=='PASS')
    viability=1 if positive else 0 if complete_policy_class and all(v=='FAIL' for v in verdicts.values()) else -1
    return dict(viability=viability,policy_verdicts=verdicts,certified_policies=positive,
                margin_lower_targets={p:table[p][2] for p in positive},
                completion_upper_targets={p:table[p][3] for p in positive},formal_sc=False)


def finite_deferral_bounds(cells,*,complete_time_partition=False):
    """Cells have [lo,hi], outcome and (optional) certified feasible witness.
    PASS only certifies witness time, not whole cell. FAIL proves no feasible
    point in cell. UNKNOWN stays possible. All refer to identical prefix/class.
    Caller supplies independently proved partition completeness including tail.
    A finite hi is used only when partition covers entire declared time domain.
    """
    if type(complete_time_partition) is not bool or not cells:raise ValueError('time partition')
    lower=[];possible=[];last=None
    for c in cells:
        lo,hi,v=c['lo'],c['hi'],c['verdict'];d=c.get('witness')
        if not all(math.isfinite(x) and x>=0 for x in (lo,hi)) or lo>hi or v not in ('PASS','FAIL','UNKNOWN') or last is not None and (lo<last or complete_time_partition and lo!=last):raise ValueError('time cell')
        if last is None and complete_time_partition and lo!=0:raise ValueError('complete partition starts at zero')
        last=hi
        if v=='PASS':
            if d is None or not math.isfinite(d) or not lo<=d<=hi:raise ValueError('feasible witness')
            lower.append(d)
        elif d is not None:raise ValueError('unexpected witness')
        if v!='FAIL':possible.append(hi)
    if complete_time_partition and not possible:return dict(status='INFEASIBLE_DECLARED_TIME_CLASS',lower=None,upper=None,formal_sc=False)
    return dict(status='BOUNDED' if lower and complete_time_partition else 'PARTIAL',lower=max(lower) if lower else None,upper=max(possible) if complete_time_partition else None,formal_sc=False)


def witness_bag_loss(logits,witness,query_known):
    """Listwise positive-evidence retrieval loss; one known witness suffices.
    Uninspected worlds must not be counted as negative. Only observed witness
    entries participate; independent comparator masks belong in pair loss.
    This positive-only loss is a coverage auxiliary, NOT a discriminative ranker.
    """
    if logits.ndim!=2 or witness.shape!=logits.shape or witness.dtype!=torch.bool or query_known.shape!=logits.shape[1:] or query_known.dtype!=torch.bool:raise ValueError('bag roster')
    if not torch.isfinite(logits).all() or (query_known&~witness.any(0)).any():raise ValueError('known witness missing')
    if not query_known.any():return None,0
    # Stable log P(all known witnesses missed) under soft coverage surrogate.
    # log(1-exp(logmiss)) stable even for small probabilities.
    # logsumexp of disjoint first-success terms avoids cancellation when logits
    # are very negative; non-witness entries have exactly zero gradient.
    terms=[]
    for j in torch.nonzero(query_known).flatten().tolist():
        z=logits[witness[:,j],j];miss=torch.nn.functional.logsigmoid(-z)
        prefix=torch.cat((torch.zeros_like(miss[:1]),miss.cumsum(0)[:-1]));terms.append(-torch.logsumexp(prefix+torch.nn.functional.logsigmoid(z),0))
    return torch.stack(terms).mean(),len(terms)


def verified_pair_loss(logits,positive,negative):
    """Rank verified witnesses against independently proved non-witnesses ONLY.
    Unknown, unevaluated, or ties omitted. For extrema a valid negative needs
    proof of non-membership in the same declared comparison class.
    """
    if logits.ndim!=2 or positive.shape!=logits.shape or negative.shape!=logits.shape or positive.dtype!=torch.bool or negative.dtype!=torch.bool or (positive&negative).any() or not torch.isfinite(logits).all():raise ValueError('pair roster')
    terms=[]
    for j in range(logits.shape[1]):
        a=logits[positive[:,j],j];b=logits[negative[:,j],j]
        if len(a) and len(b):terms.append(torch.nn.functional.softplus(b[None,:]-a[:,None]).flatten())
    return (torch.cat(terms).mean(),sum(len(t) for t in terms)) if terms else (None,0)


def coalition_coverage_loss(logits, coalitions, *, budget_weight=.1):
    """One query: some complete verified blocking coalition should be selected.
    AND within each coalition, OR across alternative sufficient witnesses.
    Soft products are differentiable coverage surrogates, not event probabilities.
    Cost regularization is a search-budget preference, not a negative label.
    Unknown/absent queries are skipped by caller.
    """
    if logits.ndim!=1 or not len(logits) or not torch.isfinite(logits).all() or not coalitions or not math.isfinite(budget_weight) or budget_weight<0:raise ValueError('coalition query')
    ids=[]
    for c in coalitions:
        if not c or len(set(c))!=len(c) or any(type(i) is not int or not 0<=i<len(logits) for i in c):raise ValueError('coalition roster')
        ids.append(tuple(sorted(c)))
    if len(set(ids))!=len(ids):raise ValueError('duplicate coalition')
    # Stable in extreme logits. Products are a surrogate; overlapping coalitions
    # are not asserted independent. Clamp only the log(1-q) branch at 1.
    logq=torch.stack([torch.nn.functional.logsigmoid(logits[list(c)]).sum() for c in ids]);miss=torch.log1p(-logq.exp().clamp(max=1-torch.finfo(logits.dtype).eps))
    pre=torch.cat((torch.zeros_like(miss[:1]),miss.cumsum(0)[:-1]));loss=-torch.logsumexp(pre+logq,0)
    return loss+budget_weight*logits.sigmoid().mean()
