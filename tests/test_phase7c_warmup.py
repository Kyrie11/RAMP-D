import hashlib,json,sys,math
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from straight_shadow_anchor import anchor_diagnostics,warmup_decision,warmup_config
from probe_logged_state_planner import construct
from audit_actuator_conformance import run as audit

MAPS=[dict(kind='lane',start=[0.,0.],end=[80.,0.])]
POLYS={r:[[lo,-1.8],[hi,-1.8],[hi,1.8],[lo,1.8]] for r,lo,hi in [('r1',24.,27.),('r2',30.,34.)]}

def frame(i,v=2.5,x=16.,y=0.,yaw=0.):
    return dict(time_s=i/10,actors=[dict(id='ego',state=[0.,0.,0.,0.,0.,4.,2.]),dict(id='target',state=[x,y,yaw,v,0.,4.,2.])])

@pytest.mark.parametrize('key,kw', [('speed_mps',{'v':4.}),('acceleration_fd_mps2',{'v':2.65}),('yaw_rad',{'yaw':.11}),('lateral_m',{'y':.31})])
def test_hard_domain_unchanged(key,kw):
    fs=[frame(24),frame(25,**kw)];d=anchor_diagnostics(fs,MAPS,POLYS)
    assert key in d['violations'] and not d['eligible']
    with pytest.raises(ValueError,match=key):construct(fs,MAPS,POLYS)


def test_fixed_preserves_26_tick_and_reports_failure():
    cfg=warmup_config();fs=[frame(i) for i in range(25)]
    assert warmup_decision(fs,MAPS,POLYS,cfg)['decision']=='CONTINUE'
    fs.append(frame(25,v=2.65));assert warmup_decision(fs,MAPS,POLYS,cfg)['decision']=='WARMUP_OUTSIDE_DECLARED_DOMAIN'
    fs[-1]=frame(25);assert warmup_decision(fs,MAPS,POLYS,cfg)['decision']=='READY'
    _,initial,_,_,_=construct(fs[-11:],MAPS,POLYS);assert initial[3]==[2.5,2.5] and initial[4]==[0.,0.]


def test_settle_waits_then_accepts_unchanged_measured_state():
    cfg=warmup_config(settle=True,max_ticks=60,spawn_distance=12.)
    fs=[frame(i,v=2.5) for i in range(25)]+[frame(25,v=2.65)]
    assert warmup_decision(fs,MAPS,POLYS,cfg)['decision']=='CONTINUE'
    for i in range(26,31):
        fs.append(frame(i,v=2.6,x=16.+.26*(i-25)))
        assert warmup_decision(fs,MAPS,POLYS,cfg)['decision']=='CONTINUE'
    fs.append(frame(31,v=2.6,x=17.56));d=warmup_decision(fs,MAPS,POLYS,cfg)
    assert d['decision']=='READY' and d['stable_count']==5
    _,initial,_,_,_=construct(fs[-11:],MAPS,POLYS);assert initial[3]==[2.6,2.6]


def test_settle_timeout_and_resource_stop():
    cfg=warmup_config(settle=True,max_ticks=26,spawn_distance=12.)
    fs=[frame(i,v=1.) for i in range(26)]
    assert warmup_decision(fs,MAPS,POLYS,cfg)['decision']=='WARMUP_SETTLING_UNRESOLVED'
    fs=[frame(0,x=21.),frame(1,x=21.6)]
    assert warmup_decision(fs,MAPS,POLYS,cfg)['decision']=='WARMUP_RESOURCE_HEADROOM_EXHAUSTED'
    fs[-1]=frame(1,x=22.1)
    with pytest.raises(ValueError,match='first resource'):construct(fs,MAPS,POLYS)


def test_failed_receipt_audit_and_tamper(tmp_path):
    cfg=warmup_config();fs=[frame(i) for i in range(25)]+[frame(25,v=2.65)]
    snap=[dict(frame=i,time_s=f['time_s']) for i,f in enumerate(fs)]
    rows=[dict(tick=j,frame=j-1,**warmup_decision(fs[:j],MAPS,POLYS,cfg)) for j in range(1,len(fs)+1)]
    d=dict(status=rows[-1]['decision'],frames=fs,snapshots=snap,plans=[],trial=[],cleanup_errors=[],physical_authorization=False,warmup_config=cfg,warmup=rows,map_segments=MAPS,resource_polygons=POLYS)
    def write():
        p=tmp_path/'trace.json';p.write_text(json.dumps(d));(tmp_path/'summary.json').write_text(json.dumps(dict(status=d['status'],sha256=hashlib.sha256(p.read_bytes()).hexdigest(),warmup_final=rows[-1],warmup_ticks=len(rows))))
    write();r=audit(tmp_path);assert not r['conformance_evaluated'] and r['warmup']['final']['anchor']['violations']
    rows[-1]['anchor']['speed_mps']=0.;write()
    with pytest.raises(ValueError,match='decision replay'):audit(tmp_path)


def test_nonfinite_and_clock_rejected():
    with pytest.raises(ValueError,match='invalid anchor'):
        anchor_diagnostics([frame(0),frame(1,v=math.nan)],MAPS,POLYS)
    with pytest.raises(ValueError,match='clock'):
        warmup_decision([frame(0),frame(2)],MAPS,POLYS,warmup_config())


def test_legacy_no_plan_audit(tmp_path):
    fs=[frame(i) for i in range(25)]+[frame(25,v=2.65)]
    snap=[dict(frame=i,time_s=f['time_s']) for i,f in enumerate(fs)]
    d=dict(status='INCOMPLETE',frames=fs,snapshots=snap,plans=[],trial=[],cleanup_errors=[],physical_authorization=False,site={'chosen_waypoint':{'x_m':0.,'y_m':0.,'yaw_deg':0.}})
    p=tmp_path/'trace.json';p.write_text(json.dumps(d));(tmp_path/'summary.json').write_text(json.dumps(dict(status=d['status'],sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
    r=audit(tmp_path);assert not r['conformance_evaluated'] and r['warmup']['scope'].startswith('LEGACY') and 'acceleration_fd_mps2' in r['warmup']['final']['violations']
