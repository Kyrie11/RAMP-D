"""Scoped nominal world -> resource-window proposal bridge.
The caller supplies independently enumerated, public-prefix-compatible paths.
No hidden realized path is selected. Probability mass only ranks proposals;
all paths, including zero-weight paths, participate in declared checks.
"""
from collections import Counter
import math
import torch
from .marked_coupling import bind_mark_masses


def resource_window_proposals(probabilities, paths, duration=2):
    """Paths: world_id, mark pair, per-tick Boolean blocked vector.
    All on same fixed ego query and time grid. A window is a *proposal*, not
    an intervention or a continuous driving certificate. Unknown mass is
    retained in the statistical interval, not used to remove worlds.
    """
    if type(duration) is not int or duration<1 or not paths: raise ValueError('window duration / roster')
    if any(set(p)!= {'world_id','event','observation','blocked'} for p in paths): raise ValueError('path fields')
    H=len(paths[0]['blocked'])
    if H<duration or any(len(p['blocked'])!=H or any(type(v) is not bool for v in p['blocked']) for p in paths):raise ValueError('window clock / blocked evidence')
    n=Counter((p['event'],p['observation']) for p in paths)
    masses=bind_mark_masses(probabilities,[(p['world_id'],p['event'],p['observation'],1/n[p['event'],p['observation']]) for p in paths])
    rows=[]
    for t in range(H-duration+1):
        blocked=[p['world_id'] for p in paths if any(p['blocked'][t:t+duration])]
        lower=math.fsum(masses['mass_by_world'][w] for w in blocked)
        rows.append(dict(start_tick=t,end_tick=t+duration,blocked_mass_lower=lower,blocked_mass_upper=min(1.,lower+masses['residual']),blocked_worlds=blocked))
    order=sorted(range(len(rows)),key=lambda j:(rows[j]['blocked_mass_upper'],j))
    # The independent declared check is only over these frozen paths. The
    # statistical weight never participates. No implied hard-support claim.
    first=next((i+1 for i,j in enumerate(order) if not rows[j]['blocked_worlds']),None)
    return dict(rows=rows,order=order,first_declared_clear_check=first,masses=masses,scope='FIXED_QUERY_NOMINAL_WINDOW_PROPOSALS_NOT_CAUSAL_OR_CONTINUOUS',physical_authorization=False)
