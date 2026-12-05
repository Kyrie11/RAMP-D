import itertools,math,random,pytest
from rampd_core.learning.persistent_public_tracks import PublicTrackRegistry
from rampd_core.learning.multistage_search_value import minimum_bundle,discovery_targets


def test_persistent_missing_target_and_late_order():
    a=lambda t,r,x:dict(source_time_s=t,received_time_s=r,channel='TRACK_MEASUREMENT',actor=dict(id='a',category='vehicle',state=[x,0.,0.,0.,0.,4.,2.]))
    g=PublicTrackRegistry();g.update([a(0.,0.,2.),a(1.,4.,99.)],0.);g.update([a(.5,2.,3.)],2.)
    z=g.snapshot()[0];assert z['actor']['state'][0]==3. and z['age_s']==1.5 and z['position_outer'] is None
    g.update([a(0.,2.,2.)],3.);assert g.snapshot()[0]['source_time_s']==.5
    with pytest.raises(ValueError):g.update([a(.5,3.,4.)],3.)
    with pytest.raises(ValueError):g.update([],2.)


def test_search_progress_union_vs_direct_recompute():
    rng=random.Random(41);ws=('a','b','c','d');task=dict(horizon=3,worlds={w:dict(observations=[str(i//2),w,'SILENCE']) for i,w in enumerate(ws)});bank=list(itertools.product(((0.,0.),(1.,0.)),repeat=3));checks=0
    for _ in range(200):
        v={(w,p):rng.choice(('PASS','PASS','FAIL','UNKNOWN')) for w in ws for p in bank};seen={c for c in v if rng.random()<.35};n,labels=discovery_targets(task,ws,v,seen)
        if n is None:continue
        for c,y in labels.items():
            costs={k:0. if k in seen or k==c else 1. for k,x in v.items() if x=='PASS'};m=minimum_bundle(task,ws,costs)[0];assert y['remaining_after']==m and y['discovery_progress']==n-m;checks+=1
    assert checks>100


def test_native_continuous_pose_and_capacity():
    from rampd_core.continuous_resource_evidence import polygon_possible,capacity_slabs,arbitrary_attitude_outer
    from rampd_core.footprint import SweptFootprint,VehicleGeometry
    from rampd_core.model import StateBounds
    from fractions import Fraction as Q
    from shapely.geometry import Polygon
    poly=[(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)];geom=VehicleGeometry(4,2);rng=random.Random(11);contacts=0;false_possible=0
    for i in range(720):
        x,y=rng.uniform(-4,4),rng.uniform(-4,4);h=(i%360)*math.pi/180;fp=SweptFootprint(StateBounds.point([x,y,h,0,0,0]),geom,Q(0),Q(1),'a');c,s=math.cos(h),math.sin(h);shape=Polygon([(x+c*a-s*b,y+s*a+c*b) for a,b in ((-2,-1),(2,-1),(2,1),(-2,1))]);hit=shape.intersects(Polygon(poly));maybe=polygon_possible(fp,poly);assert not hit or maybe;contacts+=hit;false_possible+=maybe and not hit
    assert contacts>0
    fp=lambda i,x,a,b:SweptFootprint(StateBounds.point([x,0,0,0,0,0]),geom,Q(a),Q(b),i)
    resources={'r1':poly,'r2':[(x+1,y) for x,y in poly]};g={'group':['r1','r2']}
    tubes={'a':[fp('a',0,0,1)],'b':[fp('b',10,0,Q(1,2)),fp('b',1,Q(1,2),1)]};r=capacity_slabs(tubes,resources,g,['a','b'],0,1,roster_complete=True);assert r[0]['upper']['group']==1 and r[1]['upper']['group']==2
    assert capacity_slabs(tubes,resources,g,['a','b','missing'],0,1,roster_complete=True)[0]['upper']['group'] is None
    assert capacity_slabs({},resources,g,[],0,1,roster_complete=True)[0]['clear']['group']
    assert not capacity_slabs({},resources,g,[],0,1,roster_complete=False)[0]['clear']['group']
    # Both samples can be outside while their continuous conditional enclosure
    # still intersects the resource; do not claim clearance.
    env=arbitrary_attitude_outer('a',0,1,[-5,0],[5,0],speed_cap=10,error_radius=0,dimensions_upper=[4,2,2]);assert polygon_possible(env,poly)
    far=arbitrary_attitude_outer('a',0,1,[50,0],[51,0],speed_cap=3,error_radius=.1,dimensions_upper=[4,2,2]);assert not polygon_possible(far,poly)
    reg=PublicTrackRegistry();reg.update([dict(source_time_s=0.,received_time_s=0.,channel='TRACK_MEASUREMENT',actor=dict(id='a',category='vehicle',state=[2.,0.,0.,0.,0.,4.,2.]))],2.);bound=reg.snapshot({'a':3.},{'a':.1})[0]['position_outer'];assert bound[0][0]<=-4.1 and bound[0][1]>=8.1
    print('pose checks',720,'contacts',contacts,'conservative extras',false_possible)


def test_native_straight_center_continuation_keeps_padding():
    from rampd_core.multistage_resource_planner import ResourceExecution
    t=dict(horizon=2,declared_complete=True,road=[[-5,20],[-3,3]],goal=[[3.8,4.2],[-.1,.1],[-.01,.01],[1.9,2.1],[-.01,.01],[-.01,.01]],geometry=dict(length_m=1.,width_m=.5,center_offset_x_m=0.,center_offset_y_m=0.),center_reference_straight_only=True,worlds={'w':dict(observations=['S','S'],obstacles=[],resource_windows=[dict(id='a',x=[1.,1.3],open='0',close='2'),dict(id='b',x=[2.,2.3],open='0',close='2')])})
    ex=ResourceExecution(t,[[x,x] for x in (0.,0.,0.,2.,0.,0.)],(0.,0.,0.,2.,0.,0.));u=(0.,0.);r=ex.plan([[u,u]]);assert r['completion_certified'];ex.observe(1,[2.,0.,0.,2.,0.,0.],'S');assert ex.initial[2][0]<0<ex.initial[2][1];assert ex.plan([[u]])['completion_certified']
