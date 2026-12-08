#!/usr/bin/env python3
"""Raw WOMD rolling-cutoff controlled missingness pilot; no online promotion."""
import argparse,copy,json,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.split_manifest import stream_records,validate_manifest,canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.feature_contract import build_features
from rampd_core.datasets.collate import collate
from rampd_core.learning.joint_decoder import FactualJointModel
from rampd_core.learning.stale_residual_adapter import controlled_stale,StaleResidualAdapter,physical_missingness_diagnostics
from rampd_core.learning.masked_losses import joint_nll


def rolling_features(record,cutoff,horizon=30):
    r=copy.deepcopy(record);m=r['scene']['manifest'];m['current_time_index']=cutoff
    for a in r['scene']['tracks']:
        for j,z in enumerate(a['states']):z['observed']=j<=cutoff
    return build_features(r,horizon=horizon,history_steps=26,max_agents=1000,max_map=256)


def run(a):
    if min(a.epochs,a.batch_size,a.threads,a.train_cap,a.validation_cap)<1:raise ValueError('training budget')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);rng=random.Random(a.seed)
    m=json.loads(a.manifest.read_text());old=json.loads((a.base_cache/'manifest.json').read_text());validate_manifest(m);validate_manifest(old)
    if m.get('evaluation_only') or m.get('stale_evaluation_only'):raise ValueError('evaluation-only roster cannot train adapter')
    report=json.loads((a.base_run/'training_report.json').read_text());ck=a.base_run/'weights.pt';base_hash=file_sha(ck)
    if base_hash!=report['weights_sha256'] or file_sha(a.base_cache/'summary.json')!=report['cache_summary_sha256'] or canonical_digest(old)!=report['cache_manifest_sha256']:raise ValueError('base data/weight identity')
    prior=old['records']+old.get('excluded_validation_records',[]);prior_ids={r['scenario_id'] for r in prior};prior_hash={r['record_sha256'] for r in prior};prior_val={r['scenario_id'] for r in prior if r['split']=='validation'}
    if any((r['split']=='validation' and (r['scenario_id'] in prior_ids or r['record_sha256'] in prior_hash)) or (r['split']=='training' and r['scenario_id'] in prior_val) for r in m['records']):raise ValueError('fresh validation or prior-validation exclusion violated')
    settings=report['settings'];cfg={k:settings[k] for k in ('d','modes','neighbors')};cfg.update({k:settings.get(k,False) for k in ('motion_context','local_history','soft_gate','query_modes','anchor_cv','trajectory_modes')})
    original=torch.load(ck,map_location='cpu',weights_only=True);base=FactualJointModel(**cfg);base.load_state_dict(original);base.require_prefix_consistent_mode_prior();model=StaleResidualAdapter(base).to(a.device);opt=torch.optim.AdamW(model.correction.parameters(),lr=1e-4)
    # Keep a bounded pilot in memory. One rolling cutoff per raw scenario, no
    # overlapping windows across split. Future ego path is offline query only.
    rows={'training':[],'validation':[]};rejected=[]
    selected=set()
    for split,cap in [('training',a.train_cap),('validation',a.validation_cap)]:
        ids=sorted(r['scenario_id'] for r in m['records'] if r['split']==split);selected.update(rng.sample(ids,min(len(ids),cap)))
    for r in stream_records(m,selected_ids=selected):
        meta=r['scene']['manifest'];split=meta['split'];k=25
        try:row=rolling_features(r,k)
        except ValueError as e:rejected.append(dict(scenario_id=meta['scenario_id'],reason=str(e)));continue
        rows[split].append(row)
    if not all(rows.values()):raise ValueError('empty split')
    a.output.mkdir(parents=True,exist_ok=False)
    def batches(split,shuffle=False):
        order=list(range(len(rows[split])))
        if shuffle:rng.shuffle(order)
        for j in range(0,len(order),a.batch_size):
            b=collate([rows[split][i] for i in order[j:j+a.batch_size]])
            yield {k:({x:y.to(a.device) for x,y in v.items()} if isinstance(v,dict) else v.to(a.device)) for k,v in b.items()}
    @torch.no_grad()
    def evaluate():
        ans={}
        for delay in (0,2,5,10,15):
            sums={'base':0.,'adapter':0.,'cv':0.};knots=0;actors=0;matches=0;nll={'base':0.,'adapter':0.}
            for b in batches('validation'):
                x,e=controlled_stale(b['inputs'],delay);c=b['candidate'];y=b['target'];v=b['valid']&(x['anchor_is_estimate'][...,None] if delay else x['actor_mask'][...,None]);n=int(v.sum())
                if not n:continue
                p=model.base(x,c);q=model(x,c,e) if delay==0 else model.correct(x,e,p)
                if delay==0:
                    if not torch.equal(p['xy'],q['xy']) or not torch.equal(p['logits'],q['logits']):raise ValueError('normal identity changed')
                    matches+=len(c)
                z=x['anchor_state'];cv=z[:,:,None,:2]+z[:,:,None,4:6]*x['dt'][:,None,:,None]
                for name,pred in [('base',p),('adapter',q)]:
                    w=pred['logits'].softmax(-1);err=(pred['xy']-y[:,None]).norm(dim=-1);sums[name]+=float((err*v[:,None]*w[:,:,None,None]).sum());nll[name]+=float(joint_nll(pred,y,v,family='radial_laplace'))*n
                sums['cv']+=float(((cv-y).norm(dim=-1)*v).sum());knots+=n;actors+=int(v.any(-1).sum())
            ans[str(delay)]=dict(valid_knots=knots,actors=actors,normal_exact_scenes=matches,expected_ade={k:v/knots for k,v in sums.items()} if knots else None,radial_nll={k:v/knots for k,v in nll.items()} if knots else None)
        return ans
    history=[dict(epoch=0,validation=evaluate())]
    for ep in range(1,a.epochs+1):
        active=0
        for b in batches('training',True):
            delay=rng.choice((2,5,10,15));x,e=controlled_stale(b['inputs'],delay);valid=b['valid']&x['anchor_is_estimate'][...,None];opt.zero_grad(set_to_none=True);p=model(x,b['candidate'],e);loss=joint_nll(p,b['target'],valid,family='radial_laplace')
            if loss is None:continue
            loss.backward();torch.nn.utils.clip_grad_norm_(model.correction.parameters(),5.,error_if_nonfinite=True);opt.step();active+=1
        if not active:raise ValueError('no informative missingness samples')
        history.append(dict(epoch=ep,active_batches=active,validation=evaluate()))
    if any(not torch.equal(v.cpu(),original[k]) for k,v in model.base.state_dict().items()):raise ValueError('base changed')
    diagnostics={}
    if a.diagnose_physics:
        from collections import Counter
        with torch.no_grad():
            for delay in (2,5,10,15):
                groups={}
                for b in batches('validation'):
                    x,e=controlled_stale(b['inputs'],delay);p=model.base(x,b['candidate']);q=model.correct(x,e,p)
                    for key,z in physical_missingness_diagnostics(b['inputs'],x,e,b['target'],b['valid'],p,q).items():groups.setdefault(key,Counter()).update(z)
                diagnostics[str(delay)]={key:dict(z) for key,z in groups.items()}
    path=a.output/'adapter.pt';torch.save(model.correction.state_dict(),path)
    result=dict(scope='OFFLINE_CONTROLLED_MISSINGNESS_CONDITIONAL_FACTUAL_ROSTER_NOT_PERCEPTION',base_sha256=base_hash,manifest_sha256=canonical_digest(m),adapter_sha256=file_sha(path),seed=a.seed,selected_scenario_ids=sorted(selected),rows={k:len(v) for k,v in rows.items()},rejected=rejected,history=history,physics_diagnostics_scope='OFFLINE_TRUTH_STRATIFICATION_OVERLAPPING_GROUPS_NOT_ONLINE_FEATURES',physics_diagnostics=diagnostics,training_allowed=False,online_allowed=False,formal_sc=False)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(history[-1])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--base-cache',type=Path,required=True);p.add_argument('--base-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch-size',type=int,default=2);p.add_argument('--threads',type=int,default=2);p.add_argument('--seed',type=int,default=7);p.add_argument('--device',default='cpu');p.add_argument('--diagnose-physics',action='store_true');p.add_argument('--train-cap',type=int,default=500);p.add_argument('--validation-cap',type=int,default=300);run(p.parse_args())
