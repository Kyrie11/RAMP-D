#!/usr/bin/env python3
"""Reuse existing JointResponseRollout and masked losses on captured SUMO pairs.
No simulation, no new label or grant. Same-root queries separate from factual
windows. Development-only comparison, not an independent final test.
"""
import argparse,copy,json,math,random,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.factual_checkpoint import load_factual_only
from rampd_core.learning.public_track_inputs import build_track_inputs,local_candidate
from rampd_core.learning.joint_response_rollout import JointResponseRollout
from rampd_core.learning.masked_losses import joint_nll
from rampd_core.learning.supervision_objectives import causal_response_term
from audit_sumo_joint_signal import frames,query,static_map,horizon_stats
from export_sumo_crossing_views import replay
from probe_sumo_crossing_intervention import VARIANTS

# Original 3s factual windows and 6s matched roots; 6s is chosen from the
# pre-existing coverage diagnostic, not a calibrated 24s forecasting claim.
WINDOW=30; ROOT=60

def load(source):
    source=Path(source);s=json.loads((source/'summary.json').read_text());p=source/'pairs.jsonl'
    if s['labels_sha256']!=file_sha(p) or not s.get('retain_footprints') or any(s[k] is not False for k in ('training_allowed','online_allowed','formal_sc')):raise ValueError('source identity')
    rows={};fam={}
    for split,paths in s['source_roster'].items():
        for path in paths:
            d=Path(path);q=replay(d,retain_footprints=True);q['split']=split;q['digest']=canonical_digest(q);key=q['digest']
            if key in rows or fam.setdefault(q['topology_family'],split)!=split:raise ValueError('source duplicate/split')
            rows[key]=(q,d)
    data=[];seen=set()
    for line in p.open():
        r=json.loads(line);key=r['digest']
        if key in seen or key not in rows or r!=rows[key][0]:raise ValueError('pair replay mismatch')
        seen.add(key);horizon_stats(r);data.append((r,static_map(rows[key][1])))
    if len(seen)!=len(rows) or len(seen)!=s['pairs']:raise ValueError('source count')
    return data,file_sha(p)

def example(r,history,arm_frames,k,n,maps):
    ids=r['actor_ids'];x,rec=build_track_inputs(history,ids[0],maps,horizon=n,mode='ORACLE_STATE_BASELINE',cutoff_time_s=history[-1]['time_s']);c=local_candidate(query(arm_frames,k,n),rec,x['dt'])
    if len(rec['actor_ids'])!=len(ids) or set(rec['actor_ids'])!=set(ids):raise ValueError('actor coverage')
    h=rec['yaw'];rot=np.array([[math.cos(h),math.sin(h)],[-math.sin(h),math.cos(h)]]);future=np.array([[a['state'][:2] for a in f['actors']] for f in arm_frames[k+1:k+1+n]])[:,[ids.index(i) for i in rec['actor_ids']]].transpose(1,0,2);y=torch.tensor((future-np.array(rec['origin']))@rot.T,dtype=torch.float32)[None];m=torch.ones(y.shape[:-1],dtype=torch.bool);m[:,0]=False;cur=x['history'][:,:,-1];cv=cur[:,:,None,:2]+cur[:,:,None,4:6]*x['dt'][:,None,:,None]
    return dict(x=x,c=c,y=y,m=m,cv=cv,actor_ids=rec['actor_ids'])

def mechanism_of(r):
    # The published exporter deliberately omits this key for perpendicular.
    # Do NOT normalize the source row itself: digest/replay cover its bytes.
    v=r.get('mechanism','perpendicular')
    if v not in VARIANTS:raise ValueError('unknown SUMO mechanism: '+repr(v))
    return v

def prepare(r,maps):
    f={a:frames(r,a) for a in ('A','B')};root=r['intervention_release_ticks'][0];n=min(ROOT,len(f['A'])-root-1,len(f['B'])-root-1);common=f['A'][max(0,root-10):root+1]
    if n<WINDOW:raise ValueError('short paired root')
    pair=[example(r,common,f[a],root,n,maps) for a in ('A','B')];windows=[]
    for a,ff in f.items():
        # Complete factual histories after the initial 1s. At later A/B times
        # the histories differ, so these NEVER enter a matched causal loss.
        for k in range(10,len(ff)-WINDOW,WINDOW):windows.append(example(r,ff[k-10:k+1],ff,k,WINDOW,maps))
    if not windows:raise ValueError('no factual windows')
    if pair[0]['actor_ids']!=pair[1]['actor_ids'] or any(not torch.equal(pair[0]['x'][k],pair[1]['x'][k]) for k in pair[0]['x']):raise ValueError('root input mismatch')
    return dict(family=r['topology_family'],split=r['split'],mechanism=mechanism_of(r),digest=r['digest'],pair=pair,windows=windows)

def audit_inputs(source,out):
    """Replay existing captures and check the actual tensor consumer, no fit.
    A 6s root diagnostic is a slice, not the full physical response horizon.
    """
    torch.set_num_threads(1);data,sha=load(source);counts=Counter();groups=defaultdict(list);rows=[]
    for r,maps in data:
        item=prepare(r,maps);root=r['intervention_release_ticks'][0];stats=horizon_stats(r)
        a,b=item['pair'];mask=a['m']&b['m'];n=a['y'].shape[2]
        for e in [a,b]+item['windows']:
            if e['y'].shape[:-1]!=e['m'].shape or e['c'].shape[1]!=e['y'].shape[2] or not e['m'].any() or not torch.isfinite(e['y'][e['m']]).all():raise ValueError('consumer target shape/finite mask')
            if not torch.allclose(e['c'][0,:,2],e['x']['dt'][0]):raise ValueError('consumer candidate clock')
        times=[np.asarray(r['arms'][arm]['actual_times_s']) for arm in ('A','B')]
        if any(not np.allclose(t-t[0],np.arange(len(t))*r['dt_s'],atol=1e-7,rtol=0) for t in times):raise ValueError('source clock')
        # Verify the existing masked loss accepts exactly the actual active knots.
        term=causal_response_term(a['y'],b['y'],a['y'],b['y'],mask,mask)
        if term.denominator!=int(mask.sum()) or term.value is None or float(term.value)!=0.:raise ValueError('paired loss parity')
        k=item['split']+':'+item['mechanism'];counts[k]+=1;groups[k].append(item['family'])
        rows.append(dict(digest=item['digest'],family=item['family'],split=item['split'],mechanism=item['mechanism'],root_tick=root,root_source_time_s=float(times[0][root]),full_pair_horizon_s=float(times[0][-1]-times[0][root]),consumer_root_horizon_s=n*r['dt_s'],paired_actor_knots=int(mask.sum()),factual_windows=len(item['windows']),factual_actor_knots=sum(int(e['m'].sum()) for e in item['windows']),**stats))
    if not rows or set(r['family'] for r in rows if r['split']=='training')&set(r['family'] for r in rows if r['split']=='validation'):raise ValueError('empty or overlapping roster')
    result=dict(scope='EXISTING_SUMO_SOURCE_REPLAY_AND_TENSOR_CONSUMABILITY_NOT_MODEL_PERFORMANCE',source_sha256=sha,pairs=len(rows),by_split_mechanism=dict(counts),families={k:len(set(v)) for k,v in groups.items()},factual_windows=sum(r['factual_windows'] for r in rows),root_paired_actor_knots=sum(r['paired_actor_knots'] for r in rows),training_allowed=False,online_allowed=False,formal_sc=False)
    out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/'rows.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));(out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result

def pred(model,e):return model(e['x'],e['c'])
def mu(p):return (p['xy']*p['logits'].softmax(-1)[:,:,None,None,None]).sum(1)
def cvpred(e):return dict(xy=e['cv'][:,None],logits=e['cv'].new_zeros(1,1))
def loss_pair(pa,pb,a,b):return causal_response_term(mu(pa),mu(pb),a['y'],b['y'],a['m']&b['m'],a['m']&b['m'])

def step_loss(model,item,window,paired):
    a,b=item['pair'];pa,pb=pred(model,a),pred(model,b);pw=pred(model,window);joint=(joint_nll(pa,a['y'],a['m'],family='radial_laplace')+joint_nll(pb,b['y'],b['m'],family='radial_laplace')+joint_nll(pw,window['y'],window['m'],family='radial_laplace'))/3;term=loss_pair(pa,pb,a,b)
    return joint+(term.value if paired and term.value is not None else 0),joint,term

@torch.no_grad()
def evaluate(model,items,method):
    rows=[]
    for item in items:
        a,b=item['pair'];f=lambda e:cvpred(e) if method=='CV' else pred(model,e);p,q=f(a),f(b);n=a['y'].shape[2];s=Counter()
        for e in item['windows']:
            pp=f(e);m=e['m'];s['n']+=int(m.sum());s['mean']+=float((mu(pp)-e['y']).norm(dim=-1)[m].sum());top=pp['xy'][0,pp['logits'][0].argmax()];s['top1']+=float((top-e['y'][0]).norm(dim=-1)[m[0]].sum())
        m=a['m']&b['m'];effects={}
        for h in (10,20,30,60):
            if h>n:continue
            mask=m[...,:h];actual=(b['y']-a['y'])[...,:h,:];delta=(mu(q)-mu(p))[...,:h,:];effects[str(h/10)]=dict(n=int(mask.sum()),MAE_m=float((delta-actual).norm(dim=-1)[mask].mean()),zero_MAE_m=float(actual.norm(dim=-1)[mask].mean()),mean_predicted_effect_m=float(delta.norm(dim=-1)[mask].mean()))
        rows.append(dict(family=item['family'],mechanism=item['mechanism'],digest=item['digest'],method=method,factual_knots=s['n'],ADE_m=s['mean']/s['n'],top1_ADE_m=s['top1']/s['n'],effects=effects))
    return rows

def aggregate(rows):
    out={};groups=defaultdict(list)
    for r in rows:groups[(r['method'],r['mechanism'])].append(r)
    for (method,mech),rr in groups.items():
        fam=defaultdict(list)
        for r in rr:fam[r['family']].append(r)
        macro=lambda fn:float(np.mean([np.mean([fn(r) for r in a]) for a in fam.values()]))
        out[method+':'+mech]=dict(pairs=len(rr),families=len(fam),ADE_m=macro(lambda r:r['ADE_m']),top1_ADE_m=macro(lambda r:r['top1_ADE_m']),effects={h:{k:macro(lambda r:r['effects'][h][k]) for k in ('MAE_m','zero_MAE_m','mean_predicted_effect_m')} for h in set.intersection(*(set(r['effects']) for r in rr))})
    return out

def run(source,fit,out,epochs=3,seed=7):
    if epochs<1:raise ValueError('epochs')
    torch.set_num_threads(1);data,sha=load(source);items=[prepare(r,m) for r,m in data];train=[r for r in items if r['split']=='training'];val=[r for r in items if r['split']=='validation'];tf=defaultdict(list)
    for r in train:tf[r['family']].append(r)
    if not train or not val or set(tf)&{r['family'] for r in val}:raise ValueError('split')
    base,binding=load_factual_only(Path(fit));base.requires_grad_(False);out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=evaluate(base,val,'frozen_base')+evaluate(None,val,'CV');logs=[];initial=None;checkpoints={}
    # Fixed matched family sampling; same seed/initial state/window schedule.
    schedule=[];rng=random.Random(seed)
    for ep in range(epochs):
        fs=sorted(tf);rng.shuffle(fs);schedule.append([(f,[rng.randrange(10**6) for _ in tf[f]]) for f in fs])
    for paired in (False,True):
        torch.manual_seed(seed);model=JointResponseRollout(copy.deepcopy(base));params=[v for v in model.parameters() if v.requires_grad];init={k:v.detach().clone() for k,v in model.state_dict().items()}
        if initial is None:initial=init
        elif any(not torch.equal(v,initial[k]) for k,v in init.items()):raise ValueError('unmatched initialization')
        opt=torch.optim.AdamW(params,lr=.003);method='joint_plus_pair' if paired else 'joint_only'
        for ep,seq in enumerate(schedule):
            losses=[]
            for f,js in seq:
                opt.zero_grad();n=len(tf[f]);family_losses=[]
                for r,j in zip(tf[f],js):
                    w=r['windows'][j%len(r['windows'])];loss,joint,term=step_loss(model,r,w,paired);(loss/n).backward();family_losses.append([float(loss.detach()),float(joint.detach()),float(term.value.detach())])
                torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True);opt.step();losses.append(np.mean(family_losses,axis=0))
            logs.append(dict(method=method,epoch=ep+1,family_updates=len(seq),loss=np.mean(losses,axis=0).tolist()))
        if any(not torch.equal(v,base.state_dict()[k]) for k,v in model.base.state_dict().items()):raise ValueError('frozen base changed')
        rows+=evaluate(model.eval(),val,method)
        # Diagnostic checkpoint only: replay for matched search, never production promotion.
        ck=out/(method+".pt");torch.save(model.state_dict(),ck);checkpoints[method]=file_sha(ck)
    res=dict(scope='EXISTING_RESPONSE_ROLLOUT_DEVELOPMENT_DIAGNOSTIC_ORACLE_STATE_LOGGED_QUERY',source_sha256=sha,model_binding=binding,train_families=len(tf),validation_families=len({r['family'] for r in val}),train_pairs=len(train),validation_pairs=len(val),seed=seed,epochs=epochs,training_horizon_s=6,factual_window_s=3,schedule_digest=canonical_digest(schedule),results=aggregate(rows),logs=logs,checkpoints=checkpoints,training_allowed=False,online_allowed=False,formal_sc=False,C4='NOT_EVALUATED',notes=['same-root pair only; 6s longer than base training horizon','no true non-Ego future as input','validation previously exposed; no independent generalization or checkpoint promotion'])
    (out/'summary.json').write_text(json.dumps(res,indent=2,allow_nan=False));(out/'rows.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));return res
def load_diagnostic_response(run,fit,variant):
    run,fit=map(Path,(run,fit));report=json.loads((run/'summary.json').read_text());base,binding=load_factual_only(fit)
    if variant not in ('joint_only','joint_plus_pair') or report['scope']!='EXISTING_RESPONSE_ROLLOUT_DEVELOPMENT_DIAGNOSTIC_ORACLE_STATE_LOGGED_QUERY' or report['model_binding']!=binding or any(report[k] is not False for k in ('training_allowed','online_allowed','formal_sc')):raise ValueError('diagnostic response receipt')
    ck=run/(variant+'.pt');h=file_sha(ck)
    if report['checkpoints'][variant]!=h:raise ValueError('diagnostic response checkpoint changed')
    model=JointResponseRollout(copy.deepcopy(base));model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
    if any(not torch.equal(v,base.state_dict()[k]) for k,v in model.base.state_dict().items()):raise ValueError('embedded base mismatch')
    return base,model.eval(),dict(binding,response_variant=variant,response_sha256=h,response_receipt_sha256=file_sha(run/'summary.json'),response_scope='DECLARED_SEARCH_DIAGNOSTIC_ONLY')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--fit',type=Path);g.add_argument('--audit-only',action='store_true');p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=3);p.add_argument('--seed',type=int,default=7);a=p.parse_args();print(json.dumps(audit_inputs(a.source,a.output) if a.audit_only else run(a.source,a.fit,a.output,a.epochs,a.seed),indent=2))
