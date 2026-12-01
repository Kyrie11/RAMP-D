from pathlib import Path
import sys,json,copy
from fractions import Fraction as Q
import pytest,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_scoped_world import World,terms
from probe_factual_following import examples,Following

def test_shared_mode_geometry_terminal_cap_and_gradients():
    model=World(67,8);x=torch.zeros(2,67);start=torch.tensor([[45.,-8.,20.,0.],[0.,0.,0.,0.]])
    s,w,e,o,p,q=model(x,start);assert s.shape==(2,3,4,8) and (s[...,1:]>=s[...,:-1]).all() and s.max()<=45
    assert torch.equal(s[0,:,0],torch.full((3,8),45.));assert torch.allclose(e.exp().sum(-1),torch.ones(2),atol=1e-6) and torch.allclose(o.exp().sum(-1),torch.ones(2),atol=1e-6)
    assert ((q>=0)&(q<=1+1e-6)).all();target=start[...,None].expand(-1,-1,8);t,_=terms(model,(x,start,target,torch.zeros(2,2,dtype=torch.long),torch.zeros(2,4,8,dtype=torch.bool)));sum(t.values()).backward();assert all(torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None)

def test_factual_probe_selection_no_future_input():
    h=[[[0,0,0,1,0,0,4,2,-1,1],[0,0,0,1,0,0,4,2,0,1]],[[10,0,0,1,1,0,4,2,-1,1],[10,0,0,1,1,0,4,2,0,1]]]
    row=dict(scenario_id='s',source_digest='d',actor_ids=['f','e'],ego_id='e',inputs=dict(history=h,category=[[1,0,0,0,0]]*2,forecast_dt=[i*.1 for i in range(1,31)]),targets=dict(xy=[[[0,0]]*30,[[10,0]]*30],valid=[[True]*30]*2));a=examples(row);assert len(a)==1 and a[0]['leader']=='e';b=copy.deepcopy(row);b['targets']['xy'][1]=[[100,0]]*30;b['targets']['xy'][0]=[[1,0]]*30;q=examples(b);assert a[0]['x']==q[0]['x'] and a[0]['y']!=q[0]['y']
    x=torch.tensor([a[0]['x']]);m=Following('residual');p=m(x);assert (p>=0).all() and (p[:,1:]>=p[:,:-1]).all();p.sum().backward();assert all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None)

def test_curved_conditional_native(tmp_path):
    from rampd_core.curved_branch_reference import run,solve
    from rampd_core.curved_execution import Execution
    from rampd_core.safe_continuation import SCExecutionError
    from export_curved_branch_teacher import export
    r=run(tmp_path/'branch');f=tmp_path/'branch/certificates.json';z=json.loads(f.read_text());assert r['restricted_cross_collision_proved'] and dict(r['kernel']['rank_pairs'])=={'root':1,'upper':0,'lower':0};assert r['deferral']['lower']==r['deferral']['upper']=='1';assert r['late_information_status']=='NO_COMMON_TAIL_AT_FIXED_PREFIX';assert r['late_information']['deferral']['lower'] is None
    bad=copy.deepcopy(z);del bad['lower']
    with pytest.raises(ValueError):solve(bad)
    bad=copy.deepcopy(z);bad['upper'][0]['initial'][0][0]-=.01
    with pytest.raises(ValueError):solve(bad)
    with pytest.raises(ValueError):solve(z,Q(0))
    ex=Execution(z,[0,0,0,2,0,0]);assert ex.next_control()['steering_rate']==0
    with pytest.raises(SCExecutionError):ex.observe(1,[2,0,0,2,0,0],'UNKNOWN')
    with pytest.raises(SCExecutionError):ex.next_control()
    q=export(f,tmp_path/'teacher');assert q['rows']==12 and q['positive'] and q['restricted_negative'] and not q['general_deferral_authorized'];assert any(v['quantity']=='GENERAL_CONTINUOUS_BRANCH_DEFERRAL' and v['denominator']==0 for v in q['diagnostics'])
