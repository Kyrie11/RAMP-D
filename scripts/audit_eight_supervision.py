#!/usr/bin/env python3
"""Eight-head scoped arithmetic/evidence audit. No joint training authorization."""
import argparse,json,sys,math
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.factual_dataset import load_cache,file_sha
from rampd_core.datasets.collate import collate
from rampd_core.datasets.derived_supervision import factual_motion_rows,factual_deceleration_rows
from rampd_core.datasets.sampled_label_contract import enrich_geometry
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.joint_response_reference import IDS
from rampd_core.datasets.shared_resource_scenario import simulate
from rampd_core.affine_margin_teacher import shared_collision_margin
from rampd_core.task_commitment_game import Route,World,Task,CommitmentGame
from rampd_core.continuous_corridor_reference import CorridorWorld,solve
from rampd_core.learning.supervision_objectives import *
from audit_joint_transition_labels import audit

def run(root,cache,out):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);reports={};checks={};sets,cache_summary=load_cache(cache)
    # Replay actual uploaded derived motion labels against cache, not a file name alone.
    for split,rs in sets.items():
        for kind,fn in [('motion',factual_motion_rows),('deceleration',factual_deceleration_rows)]:
            old=list(map(json.loads,(root/'derived'/f'{split}_{kind}.jsonl').open()));fresh=[q for r in rs for q in fn(r)]
            assert len(old)==len(fresh) and all(a=={k:v for k,v in b.items() if k!='all_sample_support_training_allowed'} for a,b in zip(old,fresh));checks[split+'_'+kind]=len(old)
            if kind=='motion':checks[split+'_all_sample_support_known']=sum(q['all_sample_support']['known'] and not all(q['all_sample_support']['allowed']) for q in fresh)
    # Joint loss on actual source-bound factual cache. Diagnostic predictions, no optimizer.
    b=collate(sets['validation'][:5]);m=b['valid'];tar=b['target'].double();xy=torch.stack((b['cv'].double(),b['cv'].double()+.2),1).requires_grad_();logits=torch.zeros(len(m),2,dtype=torch.float64,requires_grad=True);q=joint_term(dict(xy=xy,logits=logits),tar,m,torch.ones_like(m));expected=0.
    for j in range(len(m)):
        costs=[-sum(math.hypot(*(xy[j,l][m[j]][z]-tar[j][m[j]][z]).detach().tolist())+math.log(2*math.pi) for z in range(int(m[j].sum()))) for l in range(2)];mx=max(costs);expected-=mx+math.log(sum(math.exp(z-mx) for z in costs)/2)
    expected/=q.denominator;assert abs(float(q.value.detach())-expected)<1e-9;q.value.backward();assert torch.isfinite(xy.grad).all() and not xy.grad.masked_select(~m[:,None,:,:,None].expand_as(xy)).any();reports['joint']=dict(scope='FACTUAL_CACHE_ONLY',denominator=q.denominator,reference_error=abs(float(q.value.detach())-expected))
    # Raw source replay for declared event, observation, occupancy and pair labels.
    source=root/'transition_labels';audit(source,out/'declared_replay');declared=json.loads((out/'declared_replay/summary.json').read_text());assert declared['files']==json.loads((root/'transition_audit/summary.json').read_text())['files'];checks.update(declared['counts']);rows=list(map(json.loads,(source/'validation.jsonl').open()));H=rows[0]['horizon'];n=len(rows)
    for head,key in [('event','command_mark'),('observation','observation_mark')]:
        y=torch.tensor([r['targets'][key] for r in rows]);lp=torch.zeros(n,1+3*H,requires_grad=True);allowed=torch.nn.functional.one_hot(y,1+3*H).bool();known=torch.ones(n,dtype=torch.bool);q=marked_term(lp.log_softmax(-1),allowed,known,known,head=head);assert abs(float(q.value.detach())-math.log(1+3*H))<1e-5;q.value.backward();assert torch.isfinite(lp.grad).all();reports[head]=dict(scope='DECLARED_FIRST_COMMAND_CHANGE' if head=='event' else 'DECLARED_EGO_SIGNAL_CHANGE_NOT_RECEIPT_EXISTENCE',denominator=q.denominator,reference_error=abs(float(q.value.detach())-math.log(1+3*H)))
    y=torch.tensor([r['targets']['occupancy'] for r in rows],dtype=torch.bool);p=torch.zeros_like(y,dtype=torch.float32,requires_grad=True);known=torch.ones_like(y);q=occupancy_term(p,y,known,known);assert abs(float(q.value.detach())-math.log(2))<1e-5;q.value.backward();reports['occupancy']=dict(scope='DECLARED_SAMPLED_ACTOR_CONTACT',denominator=q.denominator,reference_error=abs(float(q.value.detach())-math.log(2)))
    # Cross-check current uploaded normalized geometry/sidecar identity and sampled contract.
    side={r['scenario_id']:r for r in map(json.loads,(root/'map_source/sidecar.jsonl').open())};geo=list(map(json.loads,(root/'derived/geometry_signal.jsonl').open()));stats=Counter()
    for r in geo:
        q=enrich_geometry(r);s=side[r['scenario_id']];assert s['digest']==canonical_digest({k:v for k,v in s.items() if k!='digest'});assert q['static_map_digest'] and q['static_map_digest']==s['static_map_digest'] and q['source_digest']==s['source_digest'];assert not q['all_traffic_empty_known'] and not q['continuous_clearance_known'];stats['map_binding']+=1
        for a in q['actors']:stats['known_sample_contact']+=sum(v is not None for v in a['sampled_contact']);stats['positive_sample_contact']+=sum(v is True for v in a['sampled_contact'])
    checks.update(stats)
    # Paired source effect; preserve zero effects. All configurations except Ego wait match.
    groups=defaultdict(dict)
    for r in map(json.loads,(source/'source_runs.jsonl').open()):
        key=(r['family'],r['ack'],r.get('initial_ack',0),tuple(r['release']),tuple(r['reaction']),r['green'],r['steps']);assert r['wait'] not in groups[key];groups[key][r['wait']]=r
    aa=[];bb=[];command_zero=0;other_zero=0
    for key,g in groups.items():
        assert set(g)=={0,8};a,b=g[0],g[8];assert a['frames'][0]['state']==b['frames'][0]['state'];assert all(a['frames'][0]['actions'][i]==b['frames'][0]['actions'][i] for i in IDS[1:]);command_zero+=all(f['command']['direction']==h['command']['direction'] for f,h in zip(a['frames'],b['frames']));other_zero+=all(all(f['state'][i]==h['state'][i] for i in IDS[1:]) for f,h in zip(a['frames'],b['frames']))
        for f,h in zip(a['frames'],b['frames']):
            for i in IDS[1:]:aa.append([f['next_state'][i],0]);bb.append([h['next_state'][i],0])
    a=torch.tensor(aa,dtype=torch.float64);b=torch.tensor(bb,dtype=torch.float64);p=a.clone().requires_grad_();r=b.clone().requires_grad_();m=torch.ones(len(a),dtype=torch.bool);q=causal_response_term(p,r,a,b,m,m);assert float(q.value.detach())==0;q.value.backward();reports['causal']=dict(scope='DECLARED_MATCHED_PROGRESS_DELTA_ONLY',denominator=q.denominator,pairs=len(groups),pairs_zero_command_direction_effect=command_zero,pairs_zero_other_motion_effect=other_zero,exogenous_invariance='NOT_NEW_SOURCE_VALIDATED')
    # Finite game reference, independent refined grid, restricted positive and unknown.
    A=Route('A','left','0','8.25','3','1');B=Route('B','right','0','9.25','3','1');C=Route('COMMON','detour','0','12','9','1');task=Task('goal','12',('A','B','COMMON'));vi=[];dead=[]
    for t,common in [('3.25',False),('6.25',False),('6.25',True)]:
        g=CommitmentGame([World('A',(A,)+( (C,) if common else ()),t,'A'),World('B',(B,)+( (C,) if common else ()),t,'B')],task);s=g.solve();assert s['viable']==g.independent_refined_grid()['viable'];vi.append(int(s['viable']));d=g.branch_deadline({'A':'A','B':'B'});assert Q(d['D_defer_reference'])==Q('5.25') and Q(d['T_sep_reference'])==Q(t);dead.extend([float(Q(d['D_defer_reference'])),float(Q(d['T_sep_reference']))])
    worlds=[CorridorWorld('early','5/2',3,0),CorridorWorld('late','11/2',6,2)];cont=solve(worlds);assert cont['status']=='VERIFIED_RESTRICTED_CONTINUOUS_POLICY' and solve(worlds,10)['status'].startswith('UNKNOWN');vi.append(-1);labels=torch.tensor(vi);p=torch.zeros(len(vi),requires_grad=True);m=torch.ones_like(labels,dtype=torch.bool);q=viability_term(p,labels,m);q.value.backward();assert p.grad[-1]==0;reports['viability']=dict(scope='COMPLETE_FINITE_ROUTE_GAME_ONLY',denominator=q.denominator,labels=vi,restricted_continuous_positive=True,unrestricted_negative_authorized=False)
    # Separate collision component; regression target is the bound, not true full margin.
    margins=[shared_collision_margin(simulate(seed=i)) for i in range(4)];y=torch.tensor([float(Q(v['collision_axis_margin_m'])) for v in margins],dtype=torch.float64);p=(y+.1).detach().requires_grad_();m=torch.ones_like(y,dtype=torch.bool);q=margin_bound_term(p,y,m,m);assert abs(float(q.value.detach())-.01)<1e-10;q.value.backward();reports['margin']=dict(scope='EXACT_AFFINE_COLLISION_COMPONENT_ONLY',denominator=q.denominator,pair_slabs=sum(x['pair_slabs'] for x in margins),minimum=float(y.min()),reference_error=abs(float(q.value.detach())-.01))
    y=torch.tensor(dead,dtype=torch.float64);p=(y+.1).detach().requires_grad_();m=torch.ones_like(y,dtype=torch.bool);q=deadline_term(p,y,y,m,m,m);assert abs(float(q.value.detach())-.01)<1e-10;q.value.backward();reports['deadline']=dict(scope='FIXED_SAFE_WAIT_PREFIX_DESIGNATED_BRANCHES',denominator=q.denominator,exact_time_targets=dead,reference_error=abs(float(q.value.detach())-.01))
    assert len(reports)==8;result=dict(status='SCOPED_EIGHT_LOSS_ARITHMETIC_PASS_NOT_FINAL_TRAINING_AUTHORIZATION',heads=reports,checks=checks,formal_sc=False,full_joint_training_allowed=False);(out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':
 if not __debug__:raise RuntimeError('audit must run without -O')
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.cache,a.output)
