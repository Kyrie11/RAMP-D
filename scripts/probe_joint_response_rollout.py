#!/usr/bin/env python3
"""Bounded factual-cache experiment. Same scene roster, explicit logged ego query.
Synthetic --fixture is software/optimization smoke only. No model promotion.
"""
import argparse,copy,json,sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch,numpy as np
from rampd_core.datasets.factual_dataset import load_cache,file_sha,cache_metadata
from rampd_core.datasets.split_manifest import validate_external_evaluation
from rampd_core.datasets.collate import collate
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.joint_response_rollout import JointResponseRollout,response_allowed,smooth_first_hit,auxiliary_nll,response_outputs
from rampd_core.learning.masked_losses import joint_nll,metric_sums
from rampd_core.learning.response_distribution_review import distribution_review,paired_brier_delta_bounds


def fixtures():
    # Separate declared scene families. No hidden driver model input.
    sets={s:[] for s in ('training','validation')}
    for split,n,offset in [('training',24,0),('validation',12,100)]:
        for i in range(n):
            rng=random.Random(offset+i);H=30;dt=[(j+1)/10 for j in range(H)];gap=rng.uniform(1,5);speed=rng.uniform(.7,2.3);delay=rng.uniform(.2,2.6);x=[-20.,0.,-4.5-gap,-9.-2*gap];v=[0.,speed,0.,0.];rows=[];targets=[];valid=[]
            for a in range(4):
                rows.append([[x[a]+v[a]*t,0.,0.,1.,v[a],0.,4.5,1.8,t,1.] for t in [-1.,-.5,0.]])
                # Some remain waiting, some follow. Target generated for fixture only.
                tar=[[x[a]+(v[a]*t if a<2 else min(2.,max(0.,t-delay-(a-2)*.35))*speed),0.] for t in dt];targets.append(tar);valid.append([a!=0 and not (i%5==0 and a==3 and j>23) for j in range(H)])
            sets[split].append(dict(schema='rampd.factual_features.v2',scenario_id=f'{split}-{i}',source_digest=f'{split}-{i}',split=split,training_allowed=split=='training',actor_ids=['ego','A','B','C'],ego_id='ego',inputs=dict(history=rows,category=[[1.,0.,0.,0.,0.]]*4,map=[[-30.,0.,30.,0.,0.,0.,0.,0.,1.,0.,0.,0.,0.,0.,0.,0.]],forecast_dt=dt),candidate=dict(domain='OFFLINE_LOGGED_EGO_PATH_SURROGATE',path=[[-20.,0.,t] for t in dt]),targets=dict(xy=targets,valid=valid),baseline_cv=[[[a+b*t,0.] for t in dt] for a,b in zip(x,v)],heads=dict(joint=True),domain='REAL_FACTUAL_LOGGED_EGO_PATH_SURROGATE'))
    return sets


def batches(rows,indices=None):
    ids=list(range(len(rows))) if indices is None else indices
    for i in range(0,len(ids),4):yield collate([rows[j] for j in ids[i:i+4]])


def predict(model,b,kind):
    groups=('speed','gap','queue','conflict','age')
    omit=kind.removeprefix('without_') if kind.startswith('without_') else None
    return model(b['inputs'],b['candidate'],dynamic=kind!='history_adapter',feature_groups=tuple(g for g in groups if g!=omit) if omit else None) if isinstance(model,JointResponseRollout) else model(b['inputs'],b['candidate'])


@torch.no_grad()
def evaluate(model,rows,kind,family):
    model.eval();P=[];A=[];tot={};nll=0.;sub_sum=0.;sub_n=0
    for b in batches(rows):
        p=predict(model,b,kind);s=metric_sums(p,b['target'],b['valid'],b['cv']);l=joint_nll(p,b['target'],b['valid'],family=family);nll+=float(l)*s['knots']
        for k,v in s.items():tot[k]=tot.get(k,0)+v
        a,m=response_allowed(b['inputs'],b['target'],b['valid']);hard=response_outputs(p,b['inputs'])['mass'];P.extend(hard[m].cpu().tolist());A.extend(a[m].cpu().tolist()); top=p['logits'].argmax(-1);err=(p['xy'][torch.arange(len(top)),top]-b['target']).norm(dim=-1);sel=m&~a[...,0];ms=sel[...,None]&b['valid'];sub_sum+=float(err[ms].sum());sub_n+=int(ms.sum())
    if not P:raise ValueError('no low-speed vehicle cohort')
    p=np.array(P);a=np.array(A,dtype=bool);r=distribution_review(p,a);known=a[:,0]!=a[:,1:].any(1);y=~a[:,0];prob=1-p[:,0];
    from sklearn.metrics import average_precision_score
    return dict(AP=float(average_precision_score(y[known],prob[known])) if y[known].any() else None,Brier=float(np.mean((prob[known]-y[known])**2)) if known.any() else None,known=int(known.sum()),positives=int(y[known].sum()),NLL=nll/tot['knots'],ADE=tot['top1_sum']/tot['knots'],joint_minADE=tot['joint_min_sum']/tot['knots'],start_ADE=sub_sum/sub_n if sub_n else None,hard_response=r),p,a


def run(args):
    if min(args.limit,args.epochs)<1:raise ValueError('positive limit/epochs')
    torch.set_num_threads(1);args.output.mkdir(parents=True,exist_ok=False)
    if args.fixture:
        sets=fixtures();settings=dict(d=16,modes=3,neighbors=4);torch.manual_seed(1);base=FactualJointModel(**settings);opt=torch.optim.Adam(base.parameters(),lr=.004)
        for _ in range(3):
            for b in batches(sets['training']):
                l=joint_nll(predict(base,b,'base'),b['target'],b['valid']);opt.zero_grad();l.backward();opt.step()
        binding='DECLARED_FIXTURE_NOT_REAL';family='gaussian';split_gate=None
    else:
        if not args.cache or not args.run or not args.original_cache:raise ValueError('cache, original-cache, run required')
        sets,summary=load_cache(args.cache);r=json.loads((args.run/'training_report.json').read_text());old=json.loads((args.original_cache/'summary.json').read_text());w=args.run/'weights.pt';settings=r['settings'];
        if file_sha(w)!=r['weights_sha256'] or file_sha(args.original_cache/'summary.json')!=r['cache_summary_sha256'] or old['manifest_sha256']!=r['cache_manifest_sha256'] or old['settings']!=summary['settings']:raise ValueError('checkpoint/cache binding')
        old_manifest,_,_=cache_metadata(args.original_cache);new_manifest,_,_=cache_metadata(args.cache);split_gate=validate_external_evaluation(old_manifest,new_manifest);family=settings.get('objective','gaussian')
        base=FactualJointModel(settings['d'],settings['modes'],settings['neighbors'],**{k:settings.get(k,False) for k in ('motion_context','soft_gate','query_modes','local_history','anchor_cv','trajectory_modes')});base.load_state_dict(torch.load(w,map_location='cpu',weights_only=True));binding=file_sha(w)
        for k in sets:sets[k]=sorted(sets[k],key=lambda x:x['scenario_id'])[:args.limit]
    base.require_prefix_consistent_mode_prior();ref,p0,a0=evaluate(base,sets['validation'],'base',family);results=[]
    for seed in args.seeds:
        kinds=('history_adapter','geometry_joint','geometry_joint_response')+tuple('without_'+g for g in ('speed','gap','queue','conflict','age')) if args.ablate else ('history_adapter','geometry_joint','geometry_joint_response')
        for kind in kinds:
            torch.manual_seed(seed);m=JointResponseRollout(copy.deepcopy(base));opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.002);rng=random.Random(seed);updates=0
            for _ in range(args.epochs):
                ix=list(range(len(sets['training'])));rng.shuffle(ix)
                for b in batches(sets['training'],ix):
                    p=predict(m,b,kind);loss=joint_nll(p,b['target'],b['valid'],family=family);allowed,sel=response_allowed(b['inputs'],b['target'],b['valid']);aux=auxiliary_nll(smooth_first_hit(p['xy'],b['inputs']['history'][:,:,-1,:2],p['logits'].softmax(-1),temperature=args.temperature,epsilon=args.epsilon),allowed,sel)
                    if (kind=='geometry_joint_response' or kind.startswith('without_')) and aux is not None:loss=loss+args.aux*aux
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step();updates+=1
            r,p,a=evaluate(m,sets['validation'],kind,family);assert np.array_equal(a,a0);r.update(kind=kind,seed=seed,updates=updates,paired=paired_brier_delta_bounds(p,p0,a));ck=args.output/f'{kind}_{seed}.pt';torch.save(m.state_dict(),ck);r['checkpoint_sha256']=file_sha(ck);results.append(r);print(kind,seed,r['ADE'],r['AP'],flush=True)
    s=dict(scope='FIXTURE_ONLY' if args.fixture else 'BOUNDED_FACTUAL_LOGGED_EGO_QUERY_REUSED_DEV',base_binding=binding,cache_summary_sha256=None if args.fixture else file_sha(args.cache/'summary.json'),density_family=family,split_gate=split_gate,hard_probability_scope='REPRESENTATIVE_PATH_ATOMS_ONLY',real_world_residual=None,counts={k:len(v) for k,v in sets.items()},auxiliary_settings=dict(weight=args.aux,temperature=args.temperature,epsilon=args.epsilon),baseline=ref,results=results,formal_sc=False,online_allowed=False,training_allowed=False);(args.output/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path);p.add_argument('--original-cache',type=Path);p.add_argument('--run',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=2);p.add_argument('--limit',type=int,default=50);p.add_argument('--fixture',action='store_true');p.add_argument('--ablate',action='store_true');p.add_argument('--seeds',type=int,nargs='+',default=[7,17,27]);p.add_argument('--aux',type=float,default=.15);p.add_argument('--temperature',type=float,default=.12);p.add_argument('--epsilon',type=float,default=1e-5);a=p.parse_args();run(a)
