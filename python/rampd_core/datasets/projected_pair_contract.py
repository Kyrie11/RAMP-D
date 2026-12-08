"""Typed paired labels for the existing projected rule intervention adapter.
Declared external event vs changed candidate are separate comparisons. Review
only; a WOMD anchor never turns the synthetic response into factual truth.
"""
from fractions import Fraction as Q
from .incident_response import paired,audit_pair
from .projected_labels import export_pair
from .split_manifest import canonical_digest


def paired_labels(pair):
    if not audit_pair(pair)['ok']:raise ValueError('projected trace audit')
    spec=pair['spec'];runs=pair['runs'];expected=paired(spec,steps=runs['A']['requested_steps'])
    if any(pair[k]!=expected[k] for k in ('spec_sha256','runs','ego_intervention','rule_intervention','alternative_response','all_training_masks','formal_sc')):raise ValueError('projected exact replay')
    marks={r['run']:r for r in export_pair(pair)};ids=sorted(runs['A']['frames'][0]['state']);ego=spec['ego_id'];others=[i for i in ids if i!=ego];out=[]
    for a,b,kind in [('A','B','EGO_CONTROL_ONLY'),('CAUTIOUS_A','CAUTIOUS_B','EGO_CONTROL_ONLY'),('NO_EVENT','A','EXTERNAL_RULE_ONLY')]:
        ra,rb=runs[a],runs[b];fa,fb=ra['frames'],rb['frames'];dt=Q(ra['decision_dt']);H=ra['requested_steps']
        if H!=rb['requested_steps']:raise ValueError('pair horizon')
        if fa[0]['state']!=fb[0]['state'] or ra['decision_dt']!=rb['decision_dt']:raise ValueError('pair initial state/clock')
        # A/B braking starts at t=.4, so all public and physical snapshots up to that cutoff must match.
        if kind=='EGO_CONTROL_ONLY' and (any(x!=y for x,y in zip(fa,fb) if Q(x['t'])<=Q('.4')) or min(Q(fa[-1]['t']),Q(fb[-1]['t']))<Q('.4')):raise ValueError('pair common prefix')
        n=min(len(fa),len(fb));m=[k<n for k in range(1,H+1)]
        # Shared external schedule is independently declared. Local observation can change with pose.
        external=kind=='EGO_CONTROL_ONLY'
        if external and any(x['rule_active']!=y['rule_active'] for x,y in zip(fa,fb)):raise ValueError('external invariance')
        d=[];arms=[]
        for r in (ra,rb):
            fs=r['frames'];arms.append([dict(t=str(k*dt),state=[fs[k]['state'][i] for i in ids],occupancy=[i in fs[k]['occupied'] for i in ids],received=[fs[k]['public'][i]['received'] for i in ids],local_blocked=[fs[k]['public'][i].get('local_blocked') for i in ids]) if k<len(fs) else None for k in range(1,H+1)])
        for k,known in enumerate(m,1):d.append([fb[k]['state'][i][0]-fa[k]['state'][i][0] for i in others] if known else None)
        row=dict(schema='rampd.projected_paired_supervision.v1',family_id=spec['family_id'],split=spec['split'],source_digest=spec['source_digest'],spec_sha256=pair['spec_sha256'],cutoff=spec['cutoff'],arm_names=[a,b],intervention=kind,dt_s=float(dt),actor_ids=ids,response_actor_ids=others,arms=arms,paired_motion_mask=m,paired_position_delta_m=d,marks=[marks[a],marks[b]],external_event_invariance_mask=external,external_event_invariance_target=True if external else None,scope='PROJECTED_DECLARED_MECHANISM_REVIEW_ONLY',training_allowed=False,online_allowed=False,formal_sc=False,real_world_training_allowed=False)
        row['digest']=canonical_digest(row);out.append(row)
    return out
