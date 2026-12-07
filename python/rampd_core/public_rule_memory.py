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
