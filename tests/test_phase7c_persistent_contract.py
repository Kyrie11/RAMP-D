import itertools,math,sys,importlib.util
from pathlib import Path
import pytest
import torch
from rampd_core.learning.trajectory_density_response import disk_probability,density_first_hit
from rampd_core.learning.persistent_actor_modes import PersistentActorModes,factored_nll,atom_mass,materialize_top_worlds,soft_mass
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.masked_losses import joint_nll
from rampd_core.learning.joint_response_rollout import JointResponseRollout
from rampd_core.datasets.collate import collate
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from probe_joint_response_rollout import fixtures


def test_density_analytic_center_and_survival():
    xy=torch.zeros(1,1,1,3,2);a=torch.zeros(1,1,2);logits=torch.zeros(1,1)
    for f,p in [('gaussian',1-math.exp(-.125)),('radial_laplace',1-1.5*math.exp(-.5))]:
        q=disk_probability(xy,a[:,None,:,None],family=f);assert q[0,0,0,0].item()==pytest.approx(p,abs=1e-12)
        m=density_first_hit(dict(xy=xy,logits=logits),a,family=f)['mass'][0,0];assert m.tolist()==pytest.approx([p**3,1-p,p*(1-p),p*p*(1-p)],abs=1e-12);assert m.sum()==pytest.approx(1.)


def test_factored_density_matches_enumerated_joint_and_missing():
    torch.manual_seed(2);b=collate(fixtures()['training'][:1]);base=FactualJointModel(16,2,4);m=PersistentActorModes(base,local_modes=5);p=m(b['inputs'],b['candidate']);l=factored_nll(p,b['target'],b['valid']);xy=[];w=[]
    for k in range(2):
        for ls in itertools.product(range(5),repeat=2):
            local=[0,0,*ls];xy.append(p['xy'][0,k,torch.arange(4),local]);w.append(p['scene_logits'][0].log_softmax(-1)[k]+p['local_log_weights'][0,k,torch.arange(4),local].sum())
    q=dict(xy=torch.stack(xy)[None],logits=torch.stack(w)[None]);assert torch.allclose(l,joint_nll(q,b['target'],b['valid'],family='radial_laplace'),atol=1e-6)
    x=b['target'].clone();x[~b['valid']]=float('nan');assert torch.equal(l,factored_nll(p,x,b['valid']));l.backward();assert m.local_logits.weight.grad.abs().sum()>0 and all(x.grad is None for x in base.parameters())


def test_persistent_prefix_and_top_world_mass_not_renormalized():
    b=collate(fixtures()['training'][:1]);m=PersistentActorModes(FactualJointModel(16,2,4),local_modes=9);p=m(b['inputs'],b['candidate']);c=b['candidate'].clone();c[:,15:,:2]+=2;q=m(b['inputs'],c);assert torch.equal(p['local_log_weights'],q['local_log_weights']);assert torch.allclose(p['xy'][...,:15,:],q['xy'][...,:15,:]);a=b['inputs']['history'][:,:,-1,:2];assert torch.allclose(atom_mass(p,a).sum(-1),torch.ones(1,4));assert torch.allclose(soft_mass(p,a).sum(-1),torch.ones(1,4));
    top=materialize_top_worlds(p,budget=5,required=[(0,(0,0,8,8))]);assert len(top['worlds'])==5;assert top['represented_mass']<1;assert top['represented_mass']+top['residual']==pytest.approx(1);assert any(x['local_modes']==(0,0,8,8) for x in top['worlds']);assert top['real_world_residual'] is None
    full=materialize_top_worlds(p,budget=200);assert full['represented_mass']==pytest.approx(1,abs=2e-6);assert len(full['worlds'])==2*9*9
    # Compare bounded heap to full enumeration when no mandatory atom.
    t=materialize_top_worlds(p,budget=6);assert [x['probability'] for x in t['worlds']]==pytest.approx(sorted([x['probability'] for x in full['worlds']],reverse=True)[:6]);
    adapter=JointResponseRollout(m.base);r=adapter.refine_worlds(b['inputs'],b['candidate'],top);assert 'logits' not in r and r['residual']==top['residual'];assert torch.allclose(r['xy'][0],torch.stack([x['xy'] for x in top['worlds']]),atol=3e-5)


def test_region_actor_receipt_unknown_is_not_no_receipt():
    from rampd_core.learning.world_context import RegionContext,ClosureHypothesis
    b=collate(fixtures()['training'][:1]);x=b['inputs'];cur=x['history'][:,:,-1];ids=('ego','A','B','C');worlds=('w1','w2');ws=[ClosureHypothesis(w,.2,1.,.3,actor_receipts=(('ego',.5),('A',.2),('B',None))) for w in worlds];r=RegionContext(scene_id='fixture',actor_ids=ids,cutoff=0.,polygon=[(-30,-10),(30,-10),(30,10),(-30,10)],worlds=ws,heading=cur[...,[3,2]],actor_mask=x['actor_mask'],dimensions=cur[...,6:8]);m=JointResponseRollout(FactualJointModel(16,2,4));p=m(x,b['candidate'],context_step=r,context_identity=dict(scene_id='fixture',actor_ids=ids,world_ids=worlds,cutoff=0.));assert not p['context_known'][0,0,3,:,5].any();assert p['context_known'][0,0,2,:,5].any();d=r.audit[2]['worlds'][0]['actor_message_context'];assert d['A']['receipt'] and d['B']['receipt'] is False and d['C']['receipt'] is None and not d['ego']['receipt']


def test_auxiliary_export_import_preserves_real_package():
    import rampd_core
    f=Path(__file__).resolve().parents[1]/'scripts/a72_export_auxiliary_v2.py';spec=importlib.util.spec_from_file_location('export_check',f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);assert sys.modules['rampd_core'] is rampd_core and callable(rampd_core.__getattr__)
