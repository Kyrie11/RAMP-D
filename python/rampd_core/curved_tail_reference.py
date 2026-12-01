"""Declared curved/position-disturbed terminal-tail subgate.
Replays MPFR ODE witnesses and independently checks full swept footprints.
This is NOT a general feedback SC or real-road support certificate.
"""
from fractions import Fraction as Q
import hashlib,json
from pathlib import Path
from .interval import Interval
from .model import StateBounds,ControlBounds,BicycleParameters,friction_value_enclosure
from .footprint import VehicleGeometry,SweptFootprint
from .reachability import integrate,PicardOptions,TubeStatus
from .certificate import to_dict,replay_certificate

INITIAL=[[-.01,.01],[-.01,.01],[-.005,.005],[2.,2.],[0.,0.],[0.,0.]]
DIST=[[-.005,.005],[-.005,.005],[0.,0.],[0.,0.],[0.,0.],[0.,0.]]
CONTROLS=[(0.,.08),(0.,-.08),(0.,0.)]
PARAMS=BicycleParameters(2.8,.4)
GEOM=VehicleGeometry(4.,2.,1.,0.)
ROAD=((-2.,10.),(-3.,3.))
RESOURCE=((4.,4.5),(-2.5,2.5))
GOAL_EXACT_SPEED=[[5.8,6.2],[.05,.65],[.04,.08],[2.,2.],[0.,0.],[-1e-8,1e-8]]
# Separate task with a 0.01 m/s speed tolerance; no substitution for exact-speed goal.
GOAL=[[5.8,6.2],[.05,.65],[.04,.08],[1.99,2.01],[0.,0.],[-1e-8,1e-8]]
# Different declared worlds, same public controls. Complete only by declaration.
WORLDS={'early':dict(opens='1/4',obstacle=[[-2.,10.],[4.,6.]]),'late':dict(opens='3/8',obstacle=[[-2.,10.],[-6.,-4.]])}

def box(data):return StateBounds(*(Interval(*p) for p in data))
def gap(a,b):
    # a and b are closed interval projections, exact binary64 endpoints.
    return max((Interval.point(b[0])-Interval.point(a[1])).lo,(Interval.point(a[0])-Interval.point(b[1])).lo)
def check(certs,worlds=None,goal=None):
    worlds=WORLDS if worlds is None else worlds;goal=GOAL if goal is None else goal
    if not worlds or len(certs)!=len(CONTROLS):raise ValueError('complete declared support and controls required')
    previous=INITIAL;clock=Q(0);rows=[];problems=[]
    for i,(z,u) in enumerate(zip(certs,CONTROLS)):
        if not replay_certificate(z).ok:raise ValueError('invalid Native inclusion')
        if z['initial']!=previous or z['control']!=[[x,x] for x in u] or z['derivative_disturbance']!=DIST or z['params']!=PARAMS.__dict__ or float.fromhex(z['horizon_hex'])!=1.:raise ValueError('certificate identity/linkage')
        for seg in z['segments']:
            a=clock+Q(*map(int,seg['start_time_exact']));b=clock+Q(*map(int,seg['end_time_exact']));s=box(seg['tube']);foot=SweptFootprint(s,GEOM,a,b).aabb;xy=((foot.x.lo,foot.x.hi),(foot.y.lo,foot.y.hi));road=min((Interval.point(x[0])-Interval.point(r[0])).lo for x,r in zip(xy,ROAD));road=min(road,min((Interval.point(r[1])-Interval.point(x[1])).lo for x,r in zip(xy,ROAD)))
            fr=friction_value_enclosure(s,PARAMS).hi;limits=s.v.lo>=0 and s.v.hi<=4 and s.a.lo>=-2 and s.a.hi<=2 and max(abs(s.delta.lo),abs(s.delta.hi))<=.2 and abs(u[0])<=1 and abs(u[1])<=.1
            possible=max(gap(x,r) for x,r in zip(xy,RESOURCE))<=0
            for name,w in worlds.items():
                sep=max(gap(x,r) for x,r in zip(xy,w['obstacle']));permission=(not possible or a>=Q(w['opens']));other_clear=max(gap(x,r) for x,r in zip(w['obstacle'],RESOURCE))>0
                if not (road>=0 and fr<=1 and limits and sep>0 and permission and other_clear):problems.append(dict(world=name,start=str(a),road=road,friction=fr,limits=limits,separation=sep,permission=permission,competing_clear=other_clear))
                rows.append(dict(world=name,start=str(a),end=str(b),road_lower=road,collision_axis_lower=sep,friction_upper=fr,possible_resource_contact=possible,permission=permission,competing_clear=other_clear))
        previous=z['endpoint'];clock+=1
    end=box(previous);f=SweptFootprint(end,GEOM,clock,clock).aabb;clear=f.x.lo>RESOURCE[0][1];accepted=box(goal).contains(end) and clear
    return dict(status='VERIFIED_DECLARED_CURVED_TERMINAL_TAIL' if not problems and accepted else 'UNKNOWN_UNPROVED_CURVED_TAIL',scope='CURVED_BICYCLE_POSITION_DERIVATIVE_DISTURBANCE_FIXED_CONTROL_DECLARED_RECTANGULAR_ROAD_RESOURCE_AND_STATIC_OBSTACLES',post=True,safetube=not problems,terminal_acceptance=accepted,endpoint=previous,goal=goal,terminal_resource_clear=clear,rows=rows,problems=problems,formal_sc=False,full_joint_training_allowed=False,viability_declared_positive=not problems and accepted,friction_scope='NOMINAL_ACCELERATION_MODEL_POSITION_ONLY_DISTURBANCE',support_complete_real=False)

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);state=box(INITIAL);certs=[]
    for i,u in enumerate(CONTROLS):
        r=integrate(state,ControlBounds.point(*u),PARAMS,1.,PicardOptions(max_step_s=.03125),derivative_disturbance=tuple(Interval(*x) for x in DIST))
        if r.status!=TubeStatus.VALIDATED:raise ValueError('Native returned UNKNOWN: '+r.reason)
        z=to_dict(r);certs.append(z);(out/f'control_{i}.json').write_text(json.dumps(z));state=r.endpoint
    report=check(certs);report['exact_speed_task_status']=check(certs,goal=GOAL_EXACT_SPEED)['status'];report['certificate_sha256']=[hashlib.sha256((out/f'control_{i}.json').read_bytes()).hexdigest() for i in range(len(certs))];(out/'summary.json').write_text(json.dumps(report,indent=2));return report

def rank_zero(certs):
    """Bind a replayed, nonadaptive completion tail to the original SC kernel.
    Rank zero means a proved 3 s tail, not instantaneous arrival."
    """
    from .belief import BeliefCell,SupportAtom
    from .invariant import SafeDomain
    from .safe_continuation import SCContract,TerminalTailCertificate,compute_sc_inner,replay_sc_inner
    def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    r=check(certs)
    if not r['viability_declared_positive']:return None
    ctx=SCContract(digest(WORLDS),digest({'controls':CONTROLS,'duration_each':1}),digest({'initial':INITIAL,'dist':DIST,'road':ROAD,'resource':RESOURCE,'vehicle':GEOM.__dict__,'params':PARAMS.__dict__,'certs':certs}),digest({'goal':GOAL,'resource_clear':True,'max_time':'3'}),Q(1),0)
    atoms=tuple(SupportAtom(name,box(INITIAL),other={'obstacle_x':Interval(*w['obstacle'][0]),'obstacle_y':Interval(*w['obstacle'][1])},mode={'world':name}) for name,w in WORLDS.items());cell=BeliefCell('curved_root',atoms)
    domain=SafeDomain(box(INITIAL),other_bounds=(('obstacle_x',Interval(-2,10)),('obstacle_y',Interval(-6,6))),allowed_modes=(('world',tuple(WORLDS)),),friction=PARAMS)
    tail=TerminalTailCertificate(cell.cell_id,digest(CONTROLS),digest(r),Q(3),ctx.protocol_digest,ctx.clock_digest,ctx.model_digest,ctx.task_digest)
    def replay(c,t,k):return c==cell and t==tail and k==ctx and check(certs)['viability_declared_positive'] is True
    kw=dict(evidence_replayer=None,branch_cover_replayer=None,terminal_replayer=replay);args=([cell],domain,ctx,[tail]);result=compute_sc_inner(*args,**kw)
    if result.ranks!={'curved_root':0} or result.completion_upper_s!={'curved_root':Q(3)} or not replay_sc_inner(result,*args,**kw):raise ValueError('rank-zero kernel replay')
    return result.to_dict()
