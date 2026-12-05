"""Sampled occupancy sequence statistics. No continuous or future-clearance claim."""
from .resource_partial_labels import sampled_exit_receipt, transition_support


def sequence_receipt(bits):
    if len(bits)<2 or any(b is not None and type(b) is not bool for b in bits):
        raise ValueError('tri-state sequence')
    # Exact DP over previous occupancy, whether an exit has occurred, and whether
    # an entry following an exit has occurred. Unknown is not a negative label.
    choices=lambda b:(False,True) if b is None else (b,)
    states={(b,False,False) for b in choices(bits[0])}
    for b in bits[1:]:
        states={(c,e or (a and not c),r or (e and not a and c))
                for a,e,r in states for c in choices(b)}
    # Clear at every sampled knot >= j. Exact marginal bounds, not independent
    # completions and not continuous clearance. Include anchor (j=0).
    lo=[];hi=[];certain=True;possible=True
    for b in reversed(bits):
        certain=certain and b is False;possible=possible and b is not True
        lo.append(certain);hi.append(possible)
    return dict(**sampled_exit_receipt(bits),first_enter_allowed=transition_support(bits,'enter'),
                reentry_allowed=sorted({r for _,_,r in states}),
                clear_suffix_lower=list(reversed(lo)),clear_suffix_upper=list(reversed(hi)),
                occupied_samples_lower=sum(b is True for b in bits),
                occupied_samples_upper=sum(b is not False for b in bits))


def compare_release(truth,prediction):
    """Matched first exits vs detection errors and re-entry; no invented times.
    A known no-exit through H is right-censored, not infinite clearance.
    """
    if len(truth)!=len(prediction) or any(type(b) is not bool for b in prediction):raise ValueError('complete prediction and aligned clock required')
    t=sequence_receipt(truth);p=sequence_receipt(prediction);k=p['first_exit_allowed'][0]
    def relation(j):
        if j==k==0:return 'NO_EXIT_WITHIN_HORIZON'
        if not j:return 'PREDICTED_EXIT_NOT_OBSERVED_WITHIN_HORIZON'
        if not k:return 'MISSED_EXIT'
        return 'EARLY' if k<j else 'LATE' if k>j else 'MATCHED_BIN'
    return dict(first_exit_error_allowed=sorted({relation(j) for j in t['first_exit_allowed']}),
                true_reentry_allowed=t['reentry_allowed'],predicted_reentry=p['reentry_allowed'][0],
                false_clear_suffix_definite=sum(a and not b for a,b in zip(p['clear_suffix_lower'],t['clear_suffix_upper'])),
                false_clear_suffix_possible=sum(a and not b for a,b in zip(p['clear_suffix_lower'],t['clear_suffix_lower'])),
                scope='SAMPLED_HORIZON_NOT_PERMISSION')
