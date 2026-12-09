#!/usr/bin/env python3
"""Consume published projected labels without generating new interventions.
Official split, exact source/cache identity, observed-prefix masks. Frozen model
and optionally existing context adapter. Diagnostic only, no source promotion.
"""
import argparse,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
import torch
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha,load_indexed_cache
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.collate import collate
from rampd_core.datasets.incident_response import audit_pair
from rampd_core.datasets.projected_labels import bind_projected_widths_from_cache,export_pair
from rampd_core.learning.factual_checkpoint import load_factual_only
from rampd_core.learning.masked_losses import joint_nll
from rampd_core.learning.projected_world_context import ProjectedWorldContext
from rampd_core.learning.causal_world_bridge import CausalWorldBridge
from rampd_core.learning.supervision_objectives import causal_response_term
from rampd_core.learning.event_loss import event_clock_nll
from train_projected_context import load_model
from build_scoped_final_catalog import register

COMPARISONS=(('A','B','EGO_CONTROL_ONLY'),('CAUTIOUS_A','CAUTIOUS_B','EGO_CONTROL_ONLY'),('NO_EVENT','A','EXTERNAL_RULE_ONLY'))

def digest_body(r):return canonical_digest({k:v for k,v in r.items() if k!='digest'})

def verify_pair_row(raw,label,comparison,marks=None):
    a,b,kind=comparison;sp=raw['spec'];ids=sorted(raw['runs'][a]['frames'][0]['state']);others=[i for i in ids if i!=sp['ego_id']];H=raw['runs'][a]['requested_steps'];dt=Q(raw['runs'][a]['decision_dt'])
    if label.get('digest')!=digest_body(label) or any(label.get(k) is not False for k in ('training_allowed','online_allowed','formal_sc','real_world_training_allowed')):raise ValueError('label identity/rights')
    if (label['family_id'],label['split'],label['source_digest'],label['spec_sha256'],label['cutoff'],label['actor_ids'],label['response_actor_ids'],label['arm_names'],label['intervention'],label['dt_s'])!=(sp['family_id'],sp['split'],sp['source_digest'],raw['spec_sha256'],sp['cutoff'],ids,others,[a,b],kind,float(dt)) or dt!=Q(1,10):raise ValueError('comparison identity/clock')
    if label['external_event_invariance_mask'] is not (kind=='EGO_CONTROL_ONLY') or label['external_event_invariance_target']!=(True if kind=='EGO_CONTROL_ONLY' else None):raise ValueError('exogenous mask')
    if len(label['paired_motion_mask'])!=H or len(label['paired_position_delta_m'])!=H or len(label['arms'])!=2 or any(len(x)!=H for x in label['arms']):raise ValueError('label horizon')
    fa,fb=(raw['runs'][n]['frames'] for n in (a,b))
    if raw['runs'][b]['requested_steps']!=H or fa[0]['state']!=fb[0]['state']:raise ValueError('pair root')
    if kind=='EGO_CONTROL_ONLY' and (any(x!=y for x,y in zip(fa,fb) if Q(x['t'])<=Q('.4')) or min(Q(fa[-1]['t']),Q(fb[-1]['t']))<Q('.4') or any(x['rule_active']!=y['rule_active'] for x,y in zip(fa,fb))):raise ValueError('common prefix/external invariance')
    marks=marks if marks is not None else {x['run']:x for x in export_pair(raw)}
    for j,(n,frames) in enumerate(zip((a,b),(fa,fb))):
        mark=label['marks'][j]
        if mark!=marks[n] or mark['run_sha256']!=canonical_digest(raw['runs'][n]):raise ValueError('mark/run binding')
        for k,stored in enumerate(label['arms'][j],1):
            f=frames[k] if k<len(frames) else None
            want=None if f is None else dict(t=str(k*dt),state=[f['state'][i] for i in ids],occupancy=[i in f['occupied'] for i in ids],received=[f['public'][i]['received'] for i in ids],local_blocked=[f['public'][i].get('local_blocked') for i in ids])
            if stored!=want:raise ValueError('arm label/source disagreement')
    for k,(known,delta) in enumerate(zip(label['paired_motion_mask'],label['paired_position_delta_m']),1):
        expected=k<min(len(fa),len(fb));want=[fb[k]['state'][i][0]-fa[k]['state'][i][0] for i in others] if expected else None
        if known is not expected or delta!=want:raise ValueError('paired mask/delta disagreement')


def prepare_arm(row,raw,label,j,limit):
    """Variable available ego query; no padding with logged future or fabricated state.
    Arm validity comes from that arm, common comparison mask is separate.
    Projected progress outside the line is unrepresentable in this XY consumer.
    """
    sp=raw['spec'];name=label['arm_names'][j];ids=list(map(str,row['actor_ids']));cache=collate([row])['inputs'];hist=cache['history'][0,:,-1];line=np.asarray(sp['lane']['centerline'],float);arc=np.r_[0,np.linalg.norm(np.diff(line,axis=0),axis=1).cumsum()];yaw=row['frame']['yaw'];rot=np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]]);local=(line-np.asarray(row['frame']['origin']))@rot.T
    if not len(arc)>1 or arc[-1]<=0:raise ValueError('line geometry')
    pos=lambda s:np.stack([np.interp(s,arc,local[:,k]) for k in (0,1)],-1)
    idx={i:k for k,i in enumerate(label['actor_ids'])};ego=sp['ego_id'];arm=label['arms'][j][:limit];H=0
    for f in arm:
        if f is None or not 0<=f['state'][idx[ego]][0]<=arc[-1]+1e-7:break
        H+=1
    if H==0:return None
    if ids[0]!=ego:raise ValueError('ego cache order')
    x=dict(cache,dt=torch.arange(1,H+1,dtype=torch.float32)[None]/10);A=len(ids);offset=torch.zeros(A,2);length=torch.zeros(A);modeled=torch.zeros(A,dtype=torch.bool);valid=torch.zeros(1,A,H,dtype=torch.bool);target=torch.zeros(1,A,H,2);progress=torch.zeros(A,H);occ=torch.zeros(A,H,dtype=torch.bool)
    for v in sp['vehicles']:
        i=ids.index(v['id']);k=idx[v['id']];modeled[i]=True;length[i]=v['length'];offset[i]=hist[i,:2]-torch.tensor(pos(v['s']),dtype=torch.float32)
        for t,f in enumerate(arm[:H]):
            s=f['state'][k][0];progress[i,t]=s;occ[i,t]=f['occupancy'][k]
            if 0<=s<=arc[-1]+1e-7:
                target[0,i,t]=torch.tensor(pos(s),dtype=torch.float32)+offset[i];valid[0,i,t]=i!=0
    candidate=torch.cat((target[:,0],x['dt'][...,None]),-1)
    return dict(x=x,candidate=candidate,target=target,valid=valid,progress=progress,occ=occ,modeled=modeled,offset=offset,length=length,line=torch.tensor(local,dtype=torch.float32),name=name,ids=ids,sp=sp,cutoff=row['context']['decision_time_s'],H=H)


def context(e,K,enabled):
    return ProjectedWorldContext(scene_id=e['sp']['family_id'],actor_ids=tuple(e['ids']),world_ids=tuple('m'+str(i) for i in range(K)),cutoff=e['cutoff'],line=e['line'],offsets=e['offset'],lengths=e['length'],modeled=e['modeled'],spec=e['sp'],event=e['name']!='NO_EVENT',enabled=enabled)

def forecast(model,e,method,bridge=None):
    if method=='CV':
        cur=e['x']['history'][:,:,-1];p=cur[:,:,None,:2]+cur[:,:,None,4:6]*e['x']['dt'][:,None,:,None];return dict(xy=p[:,None],logits=p.new_zeros(1,1))
    if method=='base':return model(e['x'],e['candidate'])
    ct=context(e,model.modes,method=='context');return bridge(e['x'],e['candidate'],scene_id=ct.scene_id,actor_ids=ct.actor_ids,world_ids=ct.world_ids,cutoff=ct.cutoff,source_digest=e['sp']['source_digest'],context_step=ct)

def mean(p):return (p['xy']*p['logits'].softmax(-1)[:,:,None,None,None]).sum(1)

@torch.no_grad()
def score_pair(es,ps,label,limit):
    sums=Counter();means=[];arcs=[];known=[];obs=[]
    for e,p in zip(es,ps):
        if e is None:means.append(None);arcs.append(None);known.append(None);obs.append(None);continue
        m=e['valid'];mu=mean(p);top=p['xy'][0,p['logits'][0].argmax()];sums['xy_knots']+=int(m.sum());sums['ade_sum']+=float((mu-e['target']).norm(dim=-1)[m].sum());sums['top1_sum']+=float((top-e['target'][0]).norm(dim=-1)[m[0]].sum())
        if m.any():sums['nll_weighted_sum']+=float(joint_nll(p,e['target'],m,family='radial_laplace'))*int(m.sum())
        ct=context(e,p['xy'].shape[1],False);s=torch.stack([ct.project(mu[:,:,t,:][:,None])[0][0,0] for t in range(e['H'])],1);occ=(s+e['length'][:,None]/2>=e['sp']['closure']['start'])&(s-e['length'][:,None]/2<=e['sp']['closure']['end']);sums['occupancy_knots']+=int(m.sum());sums['occupancy_errors']+=int(((occ!=e['occ'])&m[0]).sum())
        means.append(mu);arcs.append(s);known.append(m);obs.append(e['target'])
    if all(e is not None for e in es):
        n=min(e['H'] for e in es);m=known[0][...,:n]&known[1][...,:n]&torch.tensor(label['paired_motion_mask'][:n])[None,None];ids=es[0]['ids'];ix=[ids.index(i) for i in label['response_actor_ids']];ma=m[0,ix];delta=torch.tensor([z if z is not None else [0.]*len(ix) for z in label['paired_position_delta_m'][:n]],dtype=torch.float32).T
        pred=arcs[1][ix,:n]-arcs[0][ix,:n];sums['paired_knots']+=int(ma.sum());sums['arc_delta_abs_sum']+=float((pred-delta).abs()[ma].sum());sums['zero_arc_delta_abs_sum']+=float(delta.abs()[ma].sum());term=causal_response_term(means[0][...,:n,:],means[1][...,:n,:],obs[0][...,:n,:],obs[1][...,:n,:],m,m)
        if term.value is not None:sums['xy_delta_norm_sum']+=float(term.value)*term.denominator
    sums['label_common_time_ticks']=sum(label['paired_motion_mask'][:limit]);sums['label_paired_actor_knots']=sums['label_common_time_ticks']*len(label['response_actor_ids']);sums['label_unknown_time_ticks']=len(label['paired_motion_mask'][:limit])-sums['label_common_time_ticks'];return dict(sums)

def metric(c):
    out=dict(c)
    for n,num,den in [('ADE_m','ade_sum','xy_knots'),('top1_ADE_m','top1_sum','xy_knots'),('joint_NLL','nll_weighted_sum','xy_knots'),('occupancy_error','occupancy_errors','occupancy_knots'),('arc_delta_MAE_m','arc_delta_abs_sum','paired_knots'),('zero_arc_delta_MAE_m','zero_arc_delta_abs_sum','paired_knots'),('xy_delta_MAE_m','xy_delta_norm_sum','paired_knots')]:out[n]=c.get(num,0)/c[den] if c.get(den,0) else None
    return out

@torch.no_grad()
def run(release,cache,fit,out,adapter=None):
    release,cache,out=map(Path,(release,cache,out));fit=Path(fit) if fit is not None else None;d=release/'projected_views';source=release/'projected_source'/'pairs.jsonl';labelpath=d/'pairs.jsonl';summary=json.loads((d/'summary.json').read_text());entry=register(d,'projected');catalog=json.loads((release/'catalog.json').read_text())
    if catalog['digest']!=digest_body(catalog) or entry!=next(e for e in catalog['sources'] if e['kind']=='projected') or file_sha(source)!=summary['source_sha256']:raise ValueError('published source/catalog binding')
    indexed,meta=load_indexed_cache(cache);model,binding=load_factual_only(fit) if fit is not None else (None,None);torch.set_num_threads(1)
    if meta['manifest_sha256']!=summary['manifest_sha256'] or (binding is not None and binding['cache_manifest_sha256']!=meta['manifest_sha256']):raise ValueError('cache/model/source ancestry')
    rejected={r['scenario_id']:r for r in meta['rejected']};unbound={};consumer_counts=Counter();clock_counts=Counter();clock_patterns=Counter()
    lookup={r['scenario_id']:(sp,i) for sp,ds in indexed.items() for i,r in enumerate(ds.identities())};bridge=None;methods=['CV','base'] if model is not None else [];adapter_binding=None
    if adapter is not None:
        if fit is None:raise ValueError('adapter requires model fit')
        adapter=Path(adapter);receipt=json.loads((adapter.parent/'summary.json').read_text())
        if receipt['weights_sha256']!=binding['base_binding'] or adapter.stem not in receipt['models'] or not adapter.stem.startswith('start_time_integrated_average'):raise ValueError('existing start adapter lineage/variant')
        x=collate([indexed['training'][0]])['inputs'];model,new=load_model(fit,adapter,x);bridge=CausalWorldBridge(model,new).eval();methods+=['start_only','context'];adapter_binding=dict(file_sha256=file_sha(adapter),receipt_sha256=file_sha(adapter.parent/'summary.json'),scope='START_ADAPTER_RECEIPT_BASE_MATCH; CONTEXT_WEIGHTS_INITIAL_ZERO_NO_TRAINING')
    out.mkdir(parents=True,exist_ok=False);counts=Counter();fam=defaultdict(Counter);total=defaultdict(Counter);seen=set();parent_split={}
    with source.open() as rf,labelpath.open() as lf,(out/'rows.jsonl').open('x') as log:
        for line in rf:
            raw=json.loads(line);sp=raw['spec'];sid=sp['family_id'];key=raw['spec_sha256'];split=sp['split']
            if key in seen or key!=canonical_digest(sp) or parent_split.setdefault(sid,split)!=split or not audit_pair(raw)['ok']:raise ValueError('raw pair identity/split')
            seen.add(key);bind=lookup.get(sid);row=None;marks={x['run']:x for x in export_pair(raw)}
            if bind is None:
                if sid not in rejected:raise ValueError('unbound projected family lacks cache rejection receipt')
                unbound[sid]=rejected[sid]
            # Count source marks once per actual arm, not again for each comparison.
            for mark in marks.values():
                for name,target in [('onset',mark['declared_event']['onset']),('expiry',mark['declared_event']['expiry'])]+[('receipt',t) for t in mark['message_clock_evidence'].values()]:
                    if len(target['allowed'])!=len(mark['clock_edges_s']) or bool(any(target['allowed']))!=target['known']:raise ValueError('clock support mask')
                    clock_counts[split+':'+name+':'+target['kind']]+=1
                    clock_patterns[(tuple(target['allowed']),target['known'])]+=1
            if bind:
                if bind[0]!=split:raise ValueError('cache split')
                row=indexed[split][bind[1]];bind_projected_widths_from_cache(raw,row)
            for comparison in COMPARISONS:
                l=lf.readline()
                if not l:raise ValueError('missing published comparison')
                r=json.loads(l);verify_pair_row(raw,r,comparison,marks);counts['comparisons']+=1;counts[split+':'+r['intervention']]+=1;counts['common_ticks']+=sum(r['paired_motion_mask']);counts['unknown_ticks']+=len(r['paired_motion_mask'])-sum(r['paired_motion_mask']);counts['external_invariant_pairs']+=r['external_event_invariance_mask'];status='BOUND' if row is not None else 'NO_ACCEPTED_FACTUAL_FEATURE_ROW';counts[status]+=1
                result=dict(digest=r['digest'],family_id=sid,split=split,intervention=r['intervention'],arm_names=r['arm_names'],status=status,results={})
                if row is not None:
                    es=[prepare_arm(row,raw,r,j,60) for j in (0,1)];counts['empty_query_arms']+=sum(e is None for e in es)
                    for horizon in (30,60):
                        ee=[prepare_arm(row,raw,r,j,horizon) for j in (0,1)] if horizon==30 else es
                        ck=f'{split}:{horizon/10:g}s';available=[e for e in ee if e is not None]
                        consumer_counts[ck+':arms']+=len(available)
                        for e in available:
                            m=e['valid'];consumer_counts[ck+':actor_knots']+=int(m.sum())
                            if not torch.isfinite(e['target'][m]).all() or not torch.allclose(e['candidate'][...,2],e['x']['dt']):raise ValueError('consumer tensor clock or target')
                        if len(available)==2:
                            n=min(e['H'] for e in ee);m=ee[0]['valid'][...,:n]&ee[1]['valid'][...,:n]&torch.tensor(r['paired_motion_mask'][:n])[None,None]
                            term=causal_response_term(ee[0]['target'][...,:n,:],ee[1]['target'][...,:n,:],ee[0]['target'][...,:n,:],ee[1]['target'][...,:n,:],m,m)
                            if term.denominator!=int(m.sum()) or (term.value is not None and float(term.value)!=0.):raise ValueError('pair loss mask parity')
                            consumer_counts[ck+':paired_actor_knots']+=int(m.sum())
                        for method in methods:
                            ps=[forecast(model,e,method,bridge) if e is not None else None for e in ee];c=score_pair(ee,ps,r,horizon);k=f'{horizon/10:g}s:{method}';result['results'][k]=c;group=(split,r['intervention'],r['arm_names'][0],k);total[group].update(c);fam[(group,sid)].update(c)
                log.write(json.dumps(result,allow_nan=False)+'\n')
        if lf.readline():raise ValueError('extra labels')
    if len(seen)!=summary['source_pairs'] or any(counts[k]!=v for k,v in summary['counts'].items()):raise ValueError('published roster counts')
    if file_sha(source)!=summary['source_sha256'] or file_sha(labelpath)!=summary['labels_sha256']:raise ValueError('source changed')
    # The 13-bin clock target is NOT the 3-marks-per-time categorical head.
    # Use the existing discrete clock loss and check unknown bins have zero gradient.
    patterns=list(clock_patterns);allowed=torch.tensor([p[0] for p in patterns],dtype=torch.bool);known=torch.tensor([p[1] for p in patterns],dtype=torch.bool)
    with torch.enable_grad():
        logits=torch.zeros(allowed.shape,requires_grad=True);loss=event_clock_nll(logits,allowed,known)
        if loss is not None:
            loss.backward()
            if not torch.isfinite(logits.grad).all() or torch.count_nonzero(logits.grad[~known]):raise ValueError('clock loss mask gradient')
    strata={}
    for group,c in total.items():
        ff=[metric(v) for (g,_),v in fam.items() if g==group];m=metric(c);m['families']=len(ff);m['family_macro']={k:float(np.mean([v[k] for v in ff if v[k] is not None])) if any(v[k] is not None for v in ff) else None for k in ('ADE_m','arc_delta_MAE_m','zero_arc_delta_MAE_m','occupancy_error')};strata[':'.join(group)]=m
    report=dict(scope='FROZEN_PROJECTED_DECLARED_CONSUMER_REVIEW_ONLY' if fit is not None else 'PROJECTED_SOURCE_AND_TENSOR_CONSUMABILITY_NOT_MODEL_PERFORMANCE',unbound_families=unbound,consumer_counts=dict(consumer_counts),unique_source_arm_clock_counts=dict(clock_counts),clock_loss_consumer="event_clock_nll",clock_support_patterns=len(patterns),source_sha256=summary['source_sha256'],labels_sha256=summary['labels_sha256'],model_binding=binding,adapter_binding=adapter_binding,counts=dict(counts),families=len(parent_split),strata=strata,notes=['6s direct horizon is extrapolation beyond original 3s fit','arc delta and reconstructed XY delta are distinct','cautious profile not encoded by original start adapter; separate stratum','no event/receipt prediction metric: marks are declared hypothesis inputs, not observed truth','no future non-ego teacher input'],training_allowed=False,online_allowed=False,formal_sc=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));return report

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for k in ('release','cache','output'):p.add_argument('--'+k,type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--fit',type=Path);g.add_argument('--audit-only',action='store_true');p.add_argument('--adapter',type=Path);a=p.parse_args();print(json.dumps(run(a.release,a.cache,a.fit,a.output,a.adapter),indent=2))
