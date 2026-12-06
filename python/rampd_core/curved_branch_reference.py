"""Independent declared curved feedback example: exact public observation clock,
interval Post, full footprint tube, branch-specific tails. Not general SC.
The finite option family consists of n one-second straight prefixes then one
of two three-second steering tails. A deadline bound applies only to this family.
"""
from fractions import Fraction as Q
import hashlib,json
from pathlib import Path
from .curved_tail_reference import box,gap,INITIAL,DIST,PARAMS,GEOM
from .interval import Interval,sin,cos
from .model import ControlBounds,friction_value_enclosure
from .reachability import integrate,PicardOptions,TubeStatus
from .certificate import to_dict,replay_certificate
from .footprint import SweptFootprint
from .belief import BeliefCell,SupportAtom
from .invariant import SafeDomain,ActionWitness,AtomTransition,EvidenceVerdict,ObservationSuccessors
from .safe_continuation import SCContract,TerminalTailCertificate,compute_sc_inner,replay_sc_inner,start_sc_execution,advance_sc_execution
ROAD=((-2.,14.),(-3.,3.)); RESOURCE=((5.,5.5),(-3.,3.))
GOAL=[[7.7,8.3],[-.8,.8],[-.1,.1],[1.99,2.01],[0.,0.],[-1e-8,1e-8]]
WORLDS={'upper':{'obstacle':((9.,12.),(-2.5,-1.13)),'opens':'1/4'},'lower':{'obstacle':((9.,12.),(1.13,2.5)),'opens':'3/8'}}
PREFIX=(0.,0.); TAILS={'upper':[(0.,.08),(0.,-.08),(0.,0.)],'lower':[(0.,-.08),(0.,.08),(0.,0.)]}
DEADLINE=Q(4); STEP=Q(1)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def generate(initial,controls,*,max_step_s=.03125):
    state=box(initial);out=[]
    for u in controls:
        r=integrate(state,ControlBounds.point(*u),PARAMS,1.,PicardOptions(max_step_s=max_step_s),derivative_disturbance=tuple(Interval(*x) for x in DIST))
        if r.status!=TubeStatus.VALIDATED:raise ValueError('Native UNKNOWN: '+r.reason)
        out.append(to_dict(r));state=r.endpoint
    return out

def _time_interval(a,b):
    """Outward binary64 enclosure of exact rational time boundaries."""
    import math
    lo,hi=float(a),float(b)
    if Q(lo)>a:lo=math.nextafter(lo,-math.inf)
    if Q(hi)<b:hi=math.nextafter(hi,math.inf)
    return Interval(lo,hi)


def obstacle_box(world,a,b,*,inner=False):
    """Declared translating axis-aligned obstacle. Bounded velocity on each
    axis (possibly varying) from t=0; outer sweep for separation, inner
    intersection at a single time for a sufficient collision witness."""
    import math
    r=world['obstacle'];vel=world.get('obstacle_velocity')
    if len(r)!=2 or any(len(x)!=2 or not all(math.isfinite(v) for v in x) or x[0]>=x[1] for x in r):raise ValueError('declared obstacle')
    a,b=Q(a),Q(b)
    if a<0 or b<a or inner and a!=b:raise ValueError('obstacle clock')
    if vel is None:return tuple(tuple(x) for x in r)
    if len(vel)!=2 or any(len(v)!=2 or not all(math.isfinite(x) for x in v) or v[0]>v[1] for v in vel):raise ValueError('declared obstacle velocity')
    ref=Q(world.get("obstacle_reference_time_s",0))
    if ref<0:raise ValueError("obstacle reference clock")
    clock=_time_interval(a-ref,b-ref);out=[]
    for (lo,hi),v in zip(r,vel):
        d=Interval(*v)*clock;l=Interval.point(lo)+d;h=Interval.point(hi)+d
        bounds=(l.hi,h.lo) if inner else (l.lo,h.hi)
        if bounds[0]>bounds[1]:return None
        out.append(bounds)
    return tuple(out)


class CandidateReplayCache:
    """Per-search exact-byte cache of *dynamics replay only*. World/time/goal
    checks always execute. Final authorization uses the public fresh verifier.
    """
    def __init__(self):self._checked={};self.calls=0;self.hits=0
    def _replay(self,z):
        k=digest(z)
        if k in self._checked:self.hits+=1;return self._checked[k]
        self.calls+=1;v=replay_certificate(z).ok;self._checked[k]=v;return v
    def verify(self,*args,**kwargs):return _verify_path(*args,**kwargs,replay=self._replay)


def verify_path(initial,certs,controls,world,offset=Q(0),terminal=False,*,world_override=None,deadline=DEADLINE):
    return _verify_path(initial,certs,controls,world,offset,terminal,world_override=world_override,deadline=deadline,replay=lambda z:replay_certificate(z).ok)


def _verify_path(initial,certs,controls,world,offset=Q(0),terminal=False,*,world_override=None,deadline=DEADLINE,replay):
    if len(certs)!=len(controls) or not certs:raise ValueError('path shape')
    w=WORLDS[world] if world_override is None else world_override
    if world not in WORLDS or Q(deadline)<=0 or Q(w['opens'])<0:raise ValueError('declared task clock')
    import math
    if len(w['obstacle'])!=2 or any(len(r)!=2 or not all(math.isfinite(x) for x in r) or r[0]>=r[1] for r in w['obstacle']):raise ValueError('declared obstacle')
    from .continuous_resource_contract import resource_specs,slab_resource_checks,possible_intervals
    specs=resource_specs(w,ROAD)
    if Q(offset)<0:raise ValueError("negative absolute offset")
    # A full mission starts before the first strip; suffixes inherit the prefix.
    if specs is not None and offset==0:
        f0=SweptFootprint(box(initial),GEOM,Q(0),Q(0)).aabb
        if f0.x.hi>=specs[0][1][0][0]:raise ValueError("initial resource not cleared before entry")
    prev=initial;rows=[];bad=[]
    for i,(z,u) in enumerate(zip(certs,controls)):
        if (not replay(z) or z['initial']!=prev or z['control']!=[[v,v] for v in u] or z['derivative_disturbance']!=DIST or z['params']!=PARAMS.__dict__ or Q(float.fromhex(z['horizon_hex']))!=STEP):raise ValueError('Native witness linkage')
        for seg in z['segments']:
            a,b=(offset+i+Q(*map(int,seg[k])) for k in ('start_time_exact','end_time_exact'));s=box(seg['tube']);f=SweptFootprint(s,GEOM,a,b).aabb;xy=((f.x.lo,f.x.hi),(f.y.lo,f.y.hi))
            road=min(min((Interval.point(x[0])-Interval.point(r[0])).lo,(Interval.point(r[1])-Interval.point(x[1])).lo) for x,r in zip(xy,ROAD))
            obstacle=obstacle_box(w,a,b);sep=max(gap(x,r) for x,r in zip(xy,obstacle));touch=max(gap(x,r) for x,r in zip(xy,RESOURCE))<=0;permission=not touch or a>=Q(w['opens']);clear=max(gap(x,r) for x,r in zip(obstacle,RESOURCE))>0
            resources=None
            if specs is not None:
                resources=slab_resource_checks(specs,xy,obstacle,a,b)
                permission=all(x['window_ok'] for x in resources);clear=all(x['capacity_ok'] for x in resources)
            fr=friction_value_enclosure(s,PARAMS).hi;limits=s.v.lo>=0 and s.v.hi<=4 and s.a.lo>=-2 and s.a.hi<=2 and max(abs(s.delta.lo),abs(s.delta.hi))<=.2 and abs(u[0])<=1 and abs(u[1])<=.1
            row=dict(start=str(a),end=str(b),road_lower=road,collision_lower=sep,friction_upper=fr,permission=permission,other_clear=clear,limits=limits)
            if resources is not None:row['resources']=resources
            rows.append(row)
            if not (road>=0 and sep>0 and fr<=1 and limits and permission and clear):bad.append(row)
        prev=z['endpoint']
    t=offset+len(certs);end=box(prev);accepted=not terminal or (box(GOAL).contains(end) and SweptFootprint(end,GEOM,t,t).aabb.x.lo>RESOURCE[0][1] and t<=Q(deadline))
    if specs is not None and terminal:
        # Full clearance beyond the final strip, together with continuous
        # motion starting before the first, implies ordered strip traversal.
        accepted=box(GOAL).contains(end) and SweptFootprint(end,GEOM,t,t).aabb.x.lo>specs[-1][1][0][1] and t<=Q(deadline)
    # A fixed body point inside the obstacle for ALL endpoint states is a
    # sufficient collision witness (not merely overlap of outer footprints).
    px,py,psi,*_=end.as_tuple();corner_y=1. if world=='lower' else -1.
    qx=px+Interval.point(3.)*cos(psi)-Interval.point(corner_y)*sin(psi)
    qy=py+Interval.point(3.)*sin(psi)+Interval.point(corner_y)*cos(psi)
    inner=obstacle_box(w,t,t,inner=True);collision=inner is not None and all(Interval(*r).contains(x) for r,x in zip(inner,(qx,qy)))
    result=dict(ok=not bad and accepted,endpoint=prev,rows=rows,failed_slabs=len(bad),accepted=accepted,endpoint_collision_proved=collision,body_point_box=[[qx.lo,qx.hi],[qy.lo,qy.hi]])
    if specs is not None:result['possible_resource_intervals']=possible_intervals(rows)
    return result

def solve(certs,receipt=Q(1),*,return_kernel=False,worlds_override=None):
    worlds=WORLDS if worlds_override is None else worlds_override
    if set(worlds)!=set(WORLDS):raise ValueError('world roster')
    receipt=Q(receipt)
    if receipt not in (Q(1),Q(2)):raise ValueError('this declared experiment uses receipt at tick 1 or 2')
    if set(certs)!={'prefix',*TAILS}:raise ValueError('incomplete option witnesses')
    # Exact discrete observation at each decision time; no hidden-world input
    # to the root action. Both worlds share the same prefix certificate.
    if len(certs['prefix'])!=1:raise ValueError('prefix length')
    prefix={w:verify_path(INITIAL,certs['prefix'],[PREFIX],w,world_override=worlds[w]) for w in WORLDS}
    end=certs['prefix'][-1]['endpoint'];checks={o:{w:verify_path(end,certs[o],TAILS[o],w,STEP,True,world_override=worlds[w]) for w in WORLDS} for o in TAILS}
    # Distinguish a proven collision from a merely unresolved verification.
    cross=all(checks[o][w]['endpoint_collision_proved'] for o in TAILS for w in WORLDS if o!=w)
    good=all(prefix[w]['ok'] and checks[w][w]['ok'] for w in WORLDS)
    report=dict(scope='DECLARED_CURVED_TWO_WORLD_FIXED_STRAIGHT_PREFIX_TWO_STEERING_TAILS_POSITION_DISTURBANCE' if worlds_override is None else 'DECLARED_CURVED_BOUNDED_TRANSLATING_OBSTACLE_CONDITIONAL_POLICY',receipt=str(receipt),prefix=prefix,checks=checks,formal_sc=False,full_joint_training_allowed=False,restricted_cross_collision_proved=cross,deferral=dict(quantity='FIXED_PREFIX_BRANCH_DECISION_DEFERRAL_IN_DECLARED_OPTION_FAMILY',lower=None,upper=None),status='UNKNOWN')
    if worlds_override is not None:report['worlds']=worlds
    # Deadline and 3-second fixed tails force n<=1. The option family has
    # no other actions; late receipt prevents selecting distinct tails at t=1.
    # n=0 candidates are not excluded by this proof; don't claim family
    # infeasibility unless separately checked. For the fixed prefix n=1,
    # all branches have been checked and the deadline forces decision at 1.
    if not good:return report
    if receipt>STEP:
        report['status']='NO_COMMON_TAIL_AT_FIXED_PREFIX' if cross else 'UNKNOWN_LATE_INFORMATION'
        report['physical_commitment_upper']='1'
        report['observation_separation']='2'
        return report
    def atom(w,t,state):return SupportAtom(w+'@'+str(t),box(state),mode={'world':w,'clock':str(t)})
    root_atoms=tuple(atom(w,0,INITIAL) for w in WORLDS);children={w:BeliefCell(w,(atom(w,1,end),)) for w in WORLDS}
    trs=tuple(AtomTransition(a.atom_id,EvidenceVerdict.PROVED,digest(prefix[w]),(ObservationSuccessors(w,children[w].atoms),)) for a,w in zip(root_atoms,WORLDS));act=ActionWitness('STRAIGHT_PREFIX',PREFIX,trs);root=BeliefCell('root',root_atoms,(act,));cells=[root,*children.values()]
    ctx=SCContract(digest({'worlds':worlds,'receipt':str(receipt)}),digest({'step':'1','deadline':'4'}),digest({'certs':certs,'dist':DIST,'road':ROAD,'resource':RESOURCE,'geom':GEOM.__dict__,'params':PARAMS.__dict__}),digest({'goal':GOAL,'clear':True}),STEP,1)
    tails=[TerminalTailCertificate(w,digest(TAILS[w]),digest(checks[w][w]),Q(3),ctx.protocol_digest,ctx.clock_digest,ctx.model_digest,ctx.task_digest) for w in WORLDS];tm={t.cell_id:t for t in tails}
    domain=SafeDomain(box([[-2.,14.],[-3.,3.],[-.3,.3],[0.,4.],[-2.,2.],[-.2,.2]]),allowed_modes=(('world',tuple(WORLDS)),),required_mode_fields=('clock','world'),friction=PARAMS)
    def ev(ec,k):return k==ctx and ec.cell==root and ec.action==act and ec.source_atom in root_atoms and ec.transition==trs[root_atoms.index(ec.source_atom)]
    def branch(c,a,k):return k==ctx and c==root and a==act and {b.observation for t in a.transitions for b in t.branches}==set(WORLDS)
    def terminal(c,t,k):return k==ctx and c==children.get(c.cell_id) and t==tm.get(c.cell_id)
    args=(cells,domain,ctx,tails);kw=dict(evidence_replayer=ev,branch_cover_replayer=branch,terminal_replayer=terminal);r=compute_sc_inner(*args,**kw)
    if r.ranks!={'root':1,'upper':0,'lower':0} or not replay_sc_inner(r,*args,**kw):raise ValueError('SC replay failed')
    b=start_sc_execution(r,'root');report['execution']={w:advance_sc_execution(r,b,w,w).remaining_rank for w in WORLDS};report['kernel']=r.to_dict();report['status']='VERIFIED_RESTRICTED_CURVED_CONDITIONAL_POLICY';report['deferral']=dict(quantity='FIXED_PREFIX_BRANCH_DECISION_DEFERRAL_IN_DECLARED_OPTION_FAMILY',lower='1',upper='1' if cross else None,observation_separation=str(receipt),general_continuous=False);return (report,r) if return_kernel else report

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);prefix=generate(INITIAL,[PREFIX]);end=prefix[-1]['endpoint'];certs={'prefix':prefix,**{w:generate(end,u) for w,u in TAILS.items()}};(out/'certificates.json').write_text(json.dumps(certs));r=solve(certs);late=solve(certs,Q(2));r['late_information_status']=late['status'];r['late_information']={k:late[k] for k in ('status','deferral','physical_commitment_upper','observation_separation')};r['certificates_sha256']=hashlib.sha256((out/'certificates.json').read_bytes()).hexdigest();(out/'summary.json').write_text(json.dumps(r,indent=2));return r
