from pathlib import Path
import os,sys,json,torch,pytest
from rampd_core.learning.mechanism_response import MechanismResidual

def fixture():
    H=8
    return dict(s=torch.tensor([[0.,8.,0.]]),v=torch.tensor([[1.,0.,0.]]),length=torch.tensor([[4.,4.,0.]]),roster=torch.tensor([[True,True,False]]),ego=torch.arange(H+1).float()[None]/10,clock=torch.tensor([[10.3,18.,2.]]),event=torch.tensor([True]),receipt=torch.tensor([[0.,0.,0.]]),lag=torch.tensor([.2]),obs=torch.tensor([[1.,0.,2.,25.]]),profile=torch.tensor([0.]),physical_at=torch.ones(1,H,dtype=torch.bool),received_at=torch.zeros(1,3,H,dtype=torch.bool),mature_index=torch.tensor([[-1,-1,0,1,2,3,4,5]]))

def test_mechanism_zero_init_and_causal_prefix():
    b=fixture();m=MechanismResidual('residual');p,v,a=m(b);q,_,_=MechanismResidual('profiled')(b);assert torch.equal(p,q)
    other=dict(b,ego=b['ego'].clone());other['ego'][:,5:]+=20.;other['physical_at']=b['physical_at'].clone();other['physical_at'][:,5:]=False
    pp,_,_=m(other);assert torch.equal(p[...,:4],pp[...,:4]);assert torch.equal(p[:,0],b['ego'][:,1:]);assert torch.isfinite(p).all();assert torch.all(v>=0)
    p[:,1].sum().backward();assert all(torch.isfinite(x.grad).all() for x in m.net.parameters() if x.grad is not None)

def test_profiles_are_hypotheses_and_padding_does_not_lead():
    b=fixture();m=MechanismResidual('idm');p,_,_=m(b);c=dict(b,s=b['s'].clone());c['s'][:,2]=8.1;pp,_,_=m(c);assert torch.equal(p[:,:2],pp[:,:2])
    assert not torch.isnan(p).any()

def test_path_preflight_missing(tmp_path):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from check_planning_paths import check
    r=check(tmp_path,tmp_path/'out.json');assert r['missing'] and r['status']=='MISSING_REQUIRED_INPUTS';assert r['paths']['PAIRS']==str(tmp_path/'reports')

def test_curved_native_rank_zero_and_late_open_rejected(tmp_path):
    # The full Native suite supplies the actual library. The pure learning
    # regression explicitly excludes this case, not a hidden pass.
    from rampd_core.curved_tail_reference import run,check,rank_zero,WORLDS,GOAL_EXACT_SPEED
    r=run(tmp_path/'curve');certs=[json.loads((tmp_path/'curve'/f'control_{i}.json').read_text()) for i in range(3)];assert r['viability_declared_positive'] and not r['formal_sc'];assert rank_zero(certs)['rank_pairs']==[['curved_root',0]]
    assert not check(certs,goal=GOAL_EXACT_SPEED)['terminal_acceptance'];late=dict(WORLDS,late=dict(WORLDS['late'],opens='3'));assert not check(certs,worlds=late)['safetube']
    bad=json.loads(json.dumps(certs));bad[1]['initial'][0][0]-=.1
    with pytest.raises(ValueError):check(bad)
