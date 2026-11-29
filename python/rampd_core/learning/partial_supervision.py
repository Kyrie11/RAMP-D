"""Masked interval and tri-state objectives. Evidence authorization is external.
Never converts an unknown/timeout into a negative label, or a bound into truth.
"""
import torch
from torch.nn import functional as F


def interval_violation(pred,lower,upper,lower_known,upper_known):
    if any(x.shape!=pred.shape for x in (lower,upper,lower_known,upper_known)) or lower_known.dtype!=torch.bool or upper_known.dtype!=torch.bool:raise ValueError('interval shape/mask')
    known=lower_known|upper_known
    if not torch.isfinite(pred[known]).all() or not torch.isfinite(lower[lower_known]).all() or not torch.isfinite(upper[upper_known]).all() or (lower[lower_known&upper_known]>upper[lower_known&upper_known]).any():raise ValueError('invalid interval')
    if not known.any():return None
    lo=F.relu(lower[lower_known]-pred[lower_known]).square().sum();hi=F.relu(pred[upper_known]-upper[upper_known]).square().sum()
    return (lo+hi)/known.sum()


def viability_binary_loss(logits,labels,authorized):
    """labels: 1 certified positive, 0 complete negative in same declared class,
    -1 unknown. Caller must supply per-field authorization from independent proof.
    """
    if logits.shape!=labels.shape or logits.shape!=authorized.shape or authorized.dtype!=torch.bool or labels.dtype not in (torch.int32,torch.int64) or not ((labels==-1)|(labels==0)|(labels==1)).all():raise ValueError('viability contract')
    valid=authorized&(labels>=0)
    if not valid.any():return None
    if not torch.isfinite(logits[valid]).all():raise ValueError('invalid logits')
    return F.binary_cross_entropy_with_logits(logits[valid],labels[valid].to(logits.dtype))
