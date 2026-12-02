"""Re-use actual V3 response weights on generated joint condition paths.
Score conditional compatibility only; never multiply the response likelihood into
joint weights. The V3 frozen-reference geometry semantics are preserved.
"""
import math
import numpy as np
import torch
from .response_world_proposal import static_features,leader_features
from .response_hazard import hazard_log_mass
from ..datasets.response_path import condition_sample
from ..datasets.response_evidence import projected_gap


@torch.no_grad()
def review_v3_paths(pred,history,actor_ids,actor_id,public_v3,checkpoint,*,gap_tolerance=.002):
    """One scene, fixed 30 samples. `public_v3` is only the cutoff input block.
    Return per-mode conditional response distributions and realized-path scores.
    Generated headings from position differences are proxies, not measured yaw.
    """
    xy=pred['xy'];logits=pred['logits'];ids=list(map(str,actor_ids));actor_id=str(actor_id)
    if xy.ndim!=5 or xy.shape[0]!=1 or xy.shape[3:]!=(30,2) or history.shape[:2]!=(1,len(ids)) or xy.shape[2]!=len(ids) or logits.shape!=xy.shape[:2] or len(set(ids))!=len(ids):raise ValueError('V3 joint roster')
    if actor_id not in ids:raise ValueError('actor not represented')
    i=ids.index(actor_id);cur=history[0,:,-1].cpu().numpy();p=xy[0].detach().cpu().numpy();leaders=public_v3['leader_candidates'];leadids=[str(q['actor_id']) for q in leaders]
    if len(leadids)>4 or len(set(leadids))!=len(leadids) or actor_id in leadids or not set(leadids)<=set(ids):raise ValueError('leader not represented')
    if not np.isfinite(p).all() or np.linalg.norm(cur[i,4:6])>=.3:raise ValueError('V3 cohort')
    def state(a,point,velocity,heading):
        return dict(x=float(point[0]),y=float(point[1]),vx=float(velocity[0]),vy=float(velocity[1]),heading=float(heading),length=float(cur[a,6]),width=float(cur[a,7]),valid=True)
    ref=state(i,cur[i,:2],cur[i,4:6],math.atan2(cur[i,2],cur[i,3]));seq=[]
    for mode in p:
        paths=[]
        for q,lid in zip(leaders,leadids):
            a=ids.index(lid);head=math.atan2(cur[a,2],cur[a,3]);prev=cur[a,:2];vel=cur[a,4:6];anchor=state(a,prev,vel,head);gap=projected_gap(ref,anchor)
            if gap is None or q['projected_gap_m'] is None or abs(gap-q['projected_gap_m'])>gap_tolerance:raise ValueError('anchor gap mismatch')
            vals=[condition_sample(ref,anchor,q['projected_gap_m'])]
            for point in mode[a,:-1]:
                vel=(point-prev)/.1
                if np.linalg.norm(vel)>.2:head=math.atan2(vel[1],vel[0])
                vals.append(condition_sample(ref,state(a,point,vel,head),q['projected_gap_m']));prev=point
            paths.append(vals)
        seq.append(leader_features(paths,H=30))
    x=torch.tensor([static_features(public_v3)]*len(p),dtype=torch.float32);d=torch.as_tensor(np.asarray(seq),dtype=torch.float32);mass=hazard_log_mass(checkpoint.model(x,d)).exp();w=logits[0].softmax(-1).detach().cpu();hard=[]
    for mode in p:
        hits=np.flatnonzero(np.linalg.norm(mode[i]-cur[i,:2],axis=-1)>=.5);hard.append(int(hits[0])+1 if len(hits) else 0)
    score=mass[torch.arange(len(p)),torch.tensor(hard)]
    return dict(path_bins=hard,path_compatibility=score.tolist(),conditional_mass=mass.tolist(),mixed_conditional_mass=(mass*w[:,None]).sum(0).tolist(),mode_weights=w.tolist(),scope='CONDITIONAL_COMPATIBILITY_NOT_JOINT_PATH_PROBABILITY',formal_sc=False)
