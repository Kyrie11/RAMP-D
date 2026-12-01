"""Scoped loss kernels, not proof generation or a grant of training authority.
All masks must be supplied by an independently audited evidence source. Values
of different scopes cannot be substituted for one another. Each term reports
its actual normalization denominator; UNKNOWN has no gradient contribution.
"""
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from .masked_losses import joint_nll
from .marked_transition import marked_support_nll
from .partial_supervision import viability_binary_loss,interval_violation

@dataclass(frozen=True)
class Term:
    value:torch.Tensor|None
    denominator:int
    semantic:str

def _mask(mask,authorized):
    if mask.dtype!=torch.bool or authorized.dtype!=torch.bool or mask.shape!=authorized.shape:raise ValueError('scope mask')
    return mask&authorized

def joint_term(pred,target,valid,authorized,*,sigma=1.):
    m=_mask(valid,authorized);return Term(joint_nll(pred,target,m,sigma,family='radial_laplace'),int(m.sum()),'SHARED_WORLD_TRAJECTORY_DENSITY')

def marked_term(logp,allowed,known,authorized,*,head):
    if head not in ('event','observation'):raise ValueError('marked head')
    m=_mask(known,authorized);return Term(marked_support_nll(logp,allowed,m),int((m&~allowed.all(-1)).sum()),'FIRST_SAMPLED_MARK_OR_SURVIVAL')

def occupancy_term(logits,labels,known,authorized):
    m=_mask(known,authorized)
    if logits.shape!=labels.shape or logits.shape!=m.shape or labels.dtype!=torch.bool:raise ValueError('occupancy sample shape')
    n=int(m.sum())
    if not n:return Term(None,0,'SAMPLED_ACTOR_CONTACT_ONLY')
    if not torch.isfinite(logits[m]).all():raise ValueError('active occupancy logits')
    return Term(F.binary_cross_entropy_with_logits(logits[m],labels[m].to(logits.dtype)),n,'SAMPLED_ACTOR_CONTACT_ONLY')

def causal_response_term(pred_a,pred_b,observed_a,observed_b,known,authorized):
    """Matched response delta, not independent mode-ID matching. Use a matched
    hypothesized world or a consistently defined marginal point statistic.
    A zero effect is valid; no invariant external-event assertion follows.
    """
    m=_mask(known,authorized)
    if pred_a.shape!=(*m.shape,2) or any(v.shape!=pred_a.shape for v in (pred_b,observed_a,observed_b)):raise ValueError('paired response shape')
    n=int(m.sum())
    if not n:return Term(None,0,'MATCHED_RESPONSE_DELTA_ONLY')
    a,b,c,d=(v[m] for v in (pred_a,pred_b,observed_a,observed_b))
    if not all(torch.isfinite(v).all() for v in (a,b,c,d)):raise ValueError('active pair evidence')
    return Term(((b-a)-(d-c)).norm(dim=-1).mean(),n,'MATCHED_RESPONSE_DELTA_ONLY')

def exogenous_invariance_term(logp_a,logp_b,authorized):
    """Only for proven common exogenous setup; not actuated events."""
    if logp_a.shape!=logp_b.shape or logp_a.shape[:-1]!=authorized.shape or authorized.dtype!=torch.bool:raise ValueError('paired distribution shape')
    n=int(authorized.sum())
    if not n:return Term(None,0,'MATCHED_EXOGENOUS_DISTRIBUTION')
    a,b=logp_a[authorized],logp_b[authorized]
    for p in (a,b):
        if torch.isnan(p).any() or torch.isposinf(p).any() or not torch.allclose(p.logsumexp(-1),torch.zeros_like(p[...,0]),atol=2e-5):raise ValueError('normalized log probabilities')
    return Term((a.exp()-b.exp()).square().sum(-1).mean(),n,'MATCHED_EXOGENOUS_DISTRIBUTION')

def viability_term(logits,labels,authorized):
    return Term(viability_binary_loss(logits,labels,authorized),int((authorized&(labels>=0)).sum()),'TRISTATE_SAME_DECLARED_POLICY_CLASS')

def margin_bound_term(pred,certified_lower_bound,known,authorized):
    """Regress the certified bound itself, not a fabricated exact full margin.
    Prediction is a search score, NEVER an independently certified bound.
    """
    m=_mask(known,authorized)
    if pred.shape!=m.shape or certified_lower_bound.shape!=m.shape:raise ValueError('margin bound shape')
    n=int(m.sum())
    if not n:return Term(None,0,'SCOPED_CERTIFIED_BOUND_TARGET')
    if not torch.isfinite(pred[m]).all() or not torch.isfinite(certified_lower_bound[m]).all():raise ValueError('active margin bound')
    return Term((pred[m]-certified_lower_bound[m]).square().mean(),n,'SCOPED_CERTIFIED_BOUND_TARGET')

def deadline_term(pred,lower,upper,lower_known,upper_known,authorized):
    """Finite interval consistency. Unbounded/unknown are separately masked.
    Each scalar must refer to the SAME quantity/prefix; do not mix T and D.
    """
    lo=_mask(lower_known,authorized);hi=_mask(upper_known,authorized)
    return Term(interval_violation(pred,lower,upper,lo,hi),int((lo|hi).sum()),'SAME_PREFIX_FINITE_TIME_INTERVAL')
