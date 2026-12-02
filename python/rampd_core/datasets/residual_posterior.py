"""Finite statistical Bayes update with explicit unrepresented mass.
Exact fractions of supplied probabilities. Hard support is deliberately not touched.
"""
from fractions import Fraction as Q


def posterior_bounds(weights,likelihoods,residual,*,residual_likelihood=None):
    if set(weights)!=set(likelihoods) or not weights:raise ValueError('world roster')
    def q(x):
        if isinstance(x,bool):raise ValueError('boolean probability')
        r=Q(str(x));
        if not 0<=r<=1:raise ValueError('probability')
        return r
    w={i:q(x) for i,x in weights.items()}; l={i:q(x) for i,x in likelihoods.items()}; r=q(residual)
    if sum(w.values())+r!=1:raise ValueError('mass conservation')
    lo,hi=(Q(0),Q(1)) if residual_likelihood is None else tuple(map(q,residual_likelihood))
    if lo>hi:raise ValueError('likelihood bounds')
    a={i:w[i]*l[i] for i in w};s=sum(a.values());zlo=s+r*lo;zhi=s+r*hi
    if zlo==0:
        # Observation may have zero probability, or all posterior mass is unrepresented.
        return dict(status='UNKNOWN_ZERO_LOWER_EVIDENCE',world_bounds=None,residual_bounds=None,hard_support_unchanged=True,formal_sc=False)
    b={i:(v/zhi,v/zlo) for i,v in a.items()};rb=(r*lo/zlo,r*hi/zhi)
    return dict(status='EXACT_STATISTICAL_POSTERIOR' if zlo==zhi else 'INTERVAL_STATISTICAL_POSTERIOR',world_bounds=b,residual_bounds=rb,evidence_bounds=(zlo,zhi),hard_support_unchanged=True,formal_sc=False)
