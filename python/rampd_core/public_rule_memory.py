"""Public rule messages: historical evidence is not an active permission.
Declared message schema with revision ordering; no physical authority.
"""
from fractions import Fraction as Q
from copy import deepcopy


def active_rule_view(messages,cutoff):
    t=Q(str(cutoff));seen={};latest={};historical=[]
    for m in messages:
        if set(m)!= {'resource','revision','issue','receipt','effective','expiry','value'}:raise ValueError('rule message schema')
        r=m['resource'];v=m['revision'];i,a,b,e=map(lambda k:Q(str(m[k])),('issue','receipt','effective','expiry'))
        if not isinstance(r,str) or not r or type(v) is not int or v<0 or not 0<=i<=a or not 0<=b<e:raise ValueError('rule message identity/clock')
        if a>t:continue
        key=(r,v);canonical=(i,b,e,m['value']);old=seen.setdefault(key,canonical)
        if old!=canonical:raise ValueError('conflicting rule revision')
        historical.append(deepcopy(m))
        if b<=t and (r not in latest or v>latest[r]['revision']):latest[r]=m
    # No rollback to an earlier revision after expiry. Future effective
    # revisions remain historical received knowledge until their start.
    return dict(active={r:deepcopy(m) for r,m in latest.items() if t<Q(str(m['expiry']))},history=historical,expired_resources=sorted(r for r,m in latest.items() if t>=Q(str(m['expiry']))),scope='PUBLIC_MESSAGE_VIEW_NOT_HARD_PERMISSION',support_update_allowed=False)


def observer_hypothesis_views(public_ego_messages, world_received_messages, cutoff):
    """Each world declares its own other-agent received message history.
    Ego is always constructed from the SAME delivered public packet list.
    Historical/expired receipts may affect a latent belief, never grant actual
    permission. This is an input contract, not a learned cognition model.
    The caller must not select the realized world before public distinction.
    """
    if not isinstance(world_received_messages,dict) or not world_received_messages:raise ValueError('declared worlds required')
    ego=active_rule_view(public_ego_messages,cutoff);out={}
    for w,observers in world_received_messages.items():
        if not isinstance(w,str) or not w or not isinstance(observers,dict) or 'ego' in observers or any(not isinstance(a,str) or not a for a in observers):raise ValueError('world/observer identity')
        out[w]=dict(ego=deepcopy(ego),others={a:active_rule_view(packets,cutoff) for a,packets in observers.items()})
    return dict(worlds=out,scope='DECLARED_OBSERVER_CONDITIONS_NOT_ACTUAL_RULE_PERMISSION_OR_COGNITION_PROOF',support_update_allowed=False)
