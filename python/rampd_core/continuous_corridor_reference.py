"""Exact rational straight-line six-state reference, NOT Native SC.
Restricted controls: rest WAIT, then fixed jerk-limited rest-to-rest maneuver.
Other actor is a declared longitudinal affine envelope, not a simulated driver.
Independent polynomial replay; conservative slab checks never authorize unknown.
"""
from fractions import Fraction as Q
from dataclasses import dataclass
from functools import lru_cache


def q(x):
    if isinstance(x,(float,bool)) or not isinstance(x,(int,str,Q)):raise ValueError('exact rational required')
    return Q(x)

@dataclass(frozen=True)
class CorridorWorld:
    name:str
    opens:Q
    receipt:Q
    actor_delay:Q
    def __post_init__(self):
        for n in ('opens','receipt','actor_delay'):object.__setattr__(self,n,q(getattr(self,n)))
        if not self.name or min(self.opens,self.receipt,self.actor_delay)<0 or self.receipt<self.opens:raise ValueError('world clocks')
    def observed(self,t):return ('OPEN_RECEIVED',str(self.receipt)) if t>=self.receipt else ('SILENCE',)
    def other(self,t):return Q(8)+2*max(Q(0),t-self.actor_delay)

# rear axle position, heading, speed, accel and steer; y=psi=delta=0.
# Switch times, change of jerk: +1,-2,0,+2,-1.
def state(t):
    t=q(t)
    if not 0<=t<=8:raise ValueError('maneuver time')
    x=v=a=Q(0)
    for start,dj in ((0,1),(2,-2),(6,2),(8,-1)):
        r=max(Q(0),t-start);x+=dj*r**3/6;v+=dj*r*r/2;a+=dj*r
    return (x,Q(0),Q(0),v,a,Q(0))

def step(s,j,dt):
    x,y,psi,v,a,d=s
    if y or psi or d:raise ValueError('straight reference only')
    return (x+v*dt+a*dt*dt/2+j*dt**3/6,y,psi,v+a*dt+j*dt*dt/2,a+j*dt,d)


def verify(world,start,deadline=16,*,substep=Q(1,4)):
    start,deadline,substep=map(q,(start,deadline,substep))
    if start<0 or deadline<=0 or substep<=0 or Q(2)%substep:raise ValueError('clock grid')
    if start+8>deadline:return dict(ok=False,reason='DEADLINE',controls=[],knots=[])
    # Exact jerk segment recurrence checked against independent truncated-power formula.
    s=state(0);knots=[];controls=[];min_gap=None;first_contact=None;last_contact=None
    for phase,j in enumerate((1,-1,-1,1)):
        controls.append(dict(start=str(start+2*phase),duration='2',jerk=str(j),steering_rate='0'))
        for n in range(int(2/substep)):
            t=Q(2*phase)+n*substep;end=t+substep;e=step(s,Q(j),substep)
            if s!=state(t) or e!=state(end):raise AssertionError('independent polynomial mismatch')
            # v>=0 proved by the explicit four-phase quadratic; |a|<=2, v<=4,
            # lateral acceleration zero, dry-road mu*g >= 2.0 (declared).
            assert 0<=s[3]<=4 and 0<=e[3]<=4 and abs(s[4])<=2 and abs(e[4])<=2
            lo,hi=s[0],e[0];left=lo-1;right=hi+3;other_left=world.other(start+t)-1
            gap=other_left-right;min_gap=gap if min_gap is None else min(min_gap,gap)
            if left< -2 or right>20 or gap<=0:return dict(ok=False,reason='ROAD_OR_COLLISION_UNPROVED',controls=[],knots=[])
            if left<=10 and right>=6:
                first_contact=start+t if first_contact is None else first_contact;last_contact=start+end
                if start+t<world.opens or other_left<=10:return dict(ok=False,reason='PERMISSION_OR_CLEARANCE_UNPROVED',controls=[],knots=[])
            knots.append([str(start+t),*[str(z) for z in s]]);s=e
    knots.append([str(start+8),*[str(z) for z in s]])
    if s!=(Q(16),Q(0),Q(0),Q(0),Q(0),Q(0)) or s[0]-1<=10:raise AssertionError('terminal acceptance')
    return dict(ok=True,reason='EXACT_RESTRICTED_TUBE',controls=controls,knots=knots,arrival=str(start+8),resource_contact_outer=[str(first_contact),str(last_contact)],collision_axis_margin_lower=str(min_gap),terminal_state=[str(z) for z in s],formal_sc=False)


def solve(worlds,deadline=16,*,tick=Q(1,2)):
    worlds=tuple(worlds);deadline,tick=map(q,(deadline,tick))
    if not worlds or len({w.name for w in worlds})!=len(worlds) or tick<=0 or deadline%tick:raise ValueError('support or clock')
    # WAIT tube: ego fixed at x=0 (front=3); other rear>=7; ego outside resource.
    def groups(B,t):
        d={}
        for i in B:d.setdefault(worlds[i].observed(t),[]).append(i)
        return {str(k):tuple(v) for k,v in sorted(d.items())}
    @lru_cache(None)
    def node(B,t):
        checks=[verify(worlds[i],t,deadline) for i in B]
        if all(r['ok'] for r in checks):return dict(action='GO',time=str(t),rank=0,completion_upper=str(t+8),controls=checks[0]['controls'])
        if t+tick+8>deadline:return None
        children={o:node(C,t+tick) for o,C in groups(B,t+tick).items()}
        if any(c is None for c in children.values()):return None
        return dict(action='WAIT',time=str(t),until=str(t+tick),controls=[dict(start=str(t),duration=str(tick),jerk='0',steering_rate='0')],rank=1+max(c['rank'] for c in children.values()),completion_upper=str(max(Q(c['completion_upper']) for c in children.values())),branches=children)
    policy={o:node(B,Q(0)) for o,B in groups(tuple(range(len(worlds))),Q(0)).items()}
    if any(p is None for p in policy.values()):return dict(status='UNKNOWN_NO_VERIFIED_RESTRICTED_POLICY',policy=None,formal_sc=False,training_allowed=False)
    replay={}
    for w in worlds:
        t=Q(0);p=policy[str(w.observed(t))];wait=[]
        while p['action']=='WAIT':
            assert Q(p['time'])==t and Q(p['until'])==t+tick
            wait.extend(p['controls']);t+=tick;child=p['branches'][str(w.observed(t))];assert child['rank']<p['rank'];p=child
        r=verify(w,t,deadline,substep=Q(1,8));assert r['ok'] and r['controls']==p['controls'];r['wait_controls']=wait;replay[w.name]=r
    return dict(status='VERIFIED_RESTRICTED_CONTINUOUS_POLICY',policy=policy,replay=replay,scope='STRAIGHT_ZERO_DISTURBANCE_DECLARED_AFFINE_ACTOR',formal_sc=False,training_allowed=False)
