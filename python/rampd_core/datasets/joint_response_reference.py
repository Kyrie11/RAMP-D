"""Declared time-unrolled four-actor response domain; not a physical simulator.
Current hypothesized private signals belong to a world, not public observations.
Known interlock/geometry is propagated; learned response only selects a move
within this compliant unit-step motion class. No general response support claim.
"""
from .shared_resource_scenario import ROSTER, RESOURCE, rectangle, _serialize
from ..finite_joint_reference import contact
from functools import lru_cache
from fractions import Fraction as Q
from ..shared_resource_controller import SharedResourceController
from .split_manifest import canonical_digest

IDS=tuple(ROSTER)

@lru_cache(maxsize=512)
def geometry(direction,s,move):
    a=rectangle(direction,Q(s));b=rectangle(direction,Q(s+move))
    return contact(a,a,RESOURCE,RESOURCE) is not None,contact(a,b,RESOURCE,RESOURCE)


def rollout(*,family,wait,ack,release,reaction,steps=120,green=16,policy=None,initial_ack=0):
    if type(family) is not int or not 0<=family<=8 or type(wait) is not int or wait<0 or type(ack) is not int or ack<0 or type(steps) is not int or steps<2 or type(green) is not int or green<1:raise ValueError('configuration')
    if type(initial_ack) is not int or initial_ack<0:raise ValueError('initial ACK')
    if len(release)!=4 or len(reaction)!=4 or any(type(v) is not int or v<0 for v in (*release,*reaction)):raise ValueError('delay roster')
    states=dict(zip(IDS,(-10-family%3,-16-family%3,-10-family//3,-16-family//3)))
    ctrl=SharedResourceController(ROSTER,green_ticks=green,clearance_ticks=2)
    pending=[(initial_ack,ctrl.command)];applied=None;old=ctrl.command;empty=None;prevpermit=None;permitage=0;age=dict.fromkeys(IDS,0);prev=dict.fromkeys(IDS,0);frames=[]
    for k in range(steps):
        if pending and pending[0][0]<=k:_,applied=pending.pop(0)
        occ={i:geometry(ROSTER[i],states[i],0)[0] for i in IDS};g=ctrl.step(k,occ,prior_swept_empty=empty,ack=applied)
        if ctrl.command!=old:pending.append((k+max(1,ack),ctrl.command));old=ctrl.command
        permit=g['permit'];permitage=permitage+1 if permit is not None and permit==prevpermit else int(permit is not None);prevpermit=permit
        perceived={i:permit if permitage>release[j] else None for j,i in enumerate(IDS)}
        feats=[];eligible=[];reasons=[]
        for j,i in enumerate(IDS):
            s=states[i];peers=[q for q in IDS if ROSTER[q]==ROSTER[i] and states[q]>s];lead=min(peers,key=lambda q:states[q]) if peers else None;gap=states[lead]-s if lead else 60
            # Under this exact geometry the contact interval in either progress axis is [-8,20].
            entry=not occ[i] and -8<=s+1<=20;blocked=gap<=5;unaware=entry and perceived[i]!=ROSTER[i]
            ok=not(blocked or unaware or s>=45 or (i=='e' and k<wait));age[i]=age[i]+1 if ok else 0
            eligible.append(ok);reasons.append('TERMINAL' if s>=45 else 'EGO_WAIT' if i=='e' and k<wait else 'NO_OBSERVED_ENTRY_PERMISSION' if unaware else 'QUEUE_BLOCKED' if blocked else 'ELIGIBLE')
            feats.append([min(age[i],10)/10,prev[i],min(gap,60)/60,prev[lead] if lead else 0, float(lead is not None),s/45,float(occ[i]),float(entry),float(perceived[i]==ROSTER[i]),float(permit==ROSTER[i])])
        # Policy sees current hypothesis features, no actual future or reaction parameter.
        proposed=policy(feats) if policy else [age[i]>reaction[j] for j,i in enumerate(IDS)]
        if len(proposed)!=4:raise ValueError('response roster')
        moves={i:int(eligible[j] and (True if i=='e' else bool(proposed[j]))) for j,i in enumerate(IDS)}
        nxt={i:states[i]+moves[i] for i in IDS};spans={i:geometry(ROSTER[i],states[i],moves[i])[1] for i in IDS};empty=all(s is None for s in spans.values())
        # Conditional causes are simulator proxies, not human intent. Preserve multiple facts in features/eligible.
        reasons=[('REACTION_WAIT' if not moves[i] else 'MOVING') if r=='ELIGIBLE' else r for i,r in zip(IDS,reasons)]
        causes={i:dict(unreceived_release=bool(permit==ROSTER[i] and perceived[i]!=ROSTER[i] and -20<=states[i]<=20),received_queue_blocked=bool(perceived[i]==ROSTER[i] and feats[j][2]<=5/60 and -20<=states[i]<=20),received_reaction_wait=bool(perceived[i]==ROSTER[i] and eligible[j] and not moves[i] and -20<=states[i]<=20)) for j,i in enumerate(IDS)}
        frames.append(dict(cause_flags=causes,tick=k,state=dict(states),next_state=nxt,actions=moves,occupancy=occ,spans=_serialize(spans),command=g['command'],permit=permit,observed=perceived,features=feats,eligible=eligible,reasons=reasons))
        states=nxt;prev=moves
    out=dict(generated_by='DECLARED_RESPONSE' if policy is None else 'PREDICTED_RESPONSE',schema='rampd.declared_unrolled_response.v1',family=family,wait=wait,ack=ack,release=list(release),reaction=list(reaction),green=green,steps=steps,frames=frames,domain='DECLARED_COMPLIANT_UNIT_STEP_ONLY',formal_sc=False,real_world_training_allowed=False)
    if initial_ack:out['initial_ack']=initial_ack
    out['digest']=canonical_digest(out);return out

def supervision(run,split):
    """Exact replay gate; labels conditional on world, never public hidden truth."""
    if split not in ('training','validation') or (run['family']<6)!=(split=='training'):raise ValueError('split/family')
    cfg={k:run[k] for k in ('family','wait','ack','release','reaction','green','steps')}
    cfg['initial_ack']=run.get('initial_ack',0)
    if rollout(**cfg)!=run:raise ValueError('source replay mismatch')
    for f,g in zip(run['frames'],run['frames'][1:]):
        # Entry/exit and swept occupancy are different from endpoint samples.
        yield dict(family=run['family'],split=split,run_digest=run['digest'],tick=f['tick'],actor_ids=list(IDS),hypothesis_features=f['features'],eligible=f['eligible'],targets=dict(move=[f['actions'][i] for i in IDS],response_reason=f['reasons'],cause_flags=f['cause_flags'],next_progress=[f['next_state'][i] for i in IDS],occupancy=[g['occupancy'][i] for i in IDS],swept_occupancy=[f['spans'][i] is not None for i in IDS],entry=[not f['occupancy'][i] and f['spans'][i] is not None for i in IDS],exit=[f['spans'][i] is not None and not g['occupancy'][i] for i in IDS],event=g['command']['direction'],event_change=g['command']!=f['command'],observation=g['observed']['e'],observed_own_release=[f['observed'][i]==ROSTER[i] for i in IDS]),model_training_allowed=split=='training',real_world_training_allowed=False,formal_sc=False)
