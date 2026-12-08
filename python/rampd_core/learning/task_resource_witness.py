"""Predicted task-resource blocking attribution. No actor deletion or causal
claim. All inputs are candidate-predicted occupancy and declared task windows.
Independent verifier support is never modified.
"""
import numpy as np


def resource_blocking_witness(occupancy,required,rule_open,weights):
    """[W,A,R,T] sampled predicted occupancy, [R,T] required resource-time
    cells for a particular candidate, [W,R,T] permission and W prior weights.
    Excludes rule-blocked cells (actor attribution would be misleading).
    Reports sole and shared blockers, NOT a certified feasibility delta.
    """
    c=np.asarray(occupancy);d=np.asarray(required);o=np.asarray(rule_open);w=np.asarray(weights,float)
    if c.ndim!=4 or c.dtype!=bool or d.dtype!=bool or o.dtype!=bool or d.shape!=c.shape[2:] or o.shape!=(c.shape[0],*d.shape) or w.shape!=(c.shape[0],) or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1):raise ValueError('task witness contract')
    cells=o&d[None];count=c.sum(1);blocks=c&cells[:,None];sole=blocks&(count[:,None]==1);shared=blocks&(count[:,None]>1)
    any_block=blocks.any((2,3));return dict(weighted_block_probability=(w[:,None]*any_block).sum(0).tolist(),possible_blocker=any_block.any(0).tolist(),sole_block_cells=sole.sum((0,2,3)).tolist(),shared_block_cells=shared.sum((0,2,3)).tolist(),rule_blocked_cells=(d[None]&~o).sum(axis=(1,2)).tolist(),scope='PREDICTED_SAMPLED_RESOURCE_WITNESS_NOT_CAUSAL_OR_CERTIFIED',hard_support_unchanged=True)
