#!/usr/bin/env python3
"""Stream derived labels and fit held-split proxy baselines, not raw replay."""
import argparse,json,math,sys
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import canonical_digest, GEOMETRY_ADMISSION
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.learning.rolling_resource_history import ResourceHistory


def run(source):
    from shapely.geometry import Polygon
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import average_precision_score,brier_score_loss,log_loss
    import numpy as np
    s=json.loads((source/'summary.json').read_text());counts=defaultdict(Counter);ids={};seen=set();data=defaultdict(lambda:defaultdict(list));scenes=set();births=0;resources=0
    def support(q,n):
        a=q['allowed'];known=q['known']
        if len(a)!=n or any(type(x) is not bool for x in a) or not any(a) or type(known) is not bool or known==all(a):raise ValueError('first-hit support')
        return 'ambiguous' if a[0] and any(a[1:]) else 'negative' if a[0] else 'positive'
    for name in ('geometry_signal.jsonl','raw_queue_context.jsonl','raw_speed_drop.jsonl'):
        p=source/name;kind=p.stem
        if file_sha(p)!=s['output_sha256'][name]:raise ValueError('file hash')
        for line in p.open():
            r=json.loads(line);sid=r['scenario_id'];split=r['split'];identity=(split,r['source_digest']);key=(kind,sid,r.get('actor_id'))
            if split not in ('training','validation') or ids.setdefault(sid,identity)!=identity or key in seen or r['formal_sc']:raise ValueError('row identity/split')
            seen.add(key);c=counts[kind+':'+split];c['rows']+=1
            if kind!='raw_speed_drop':
                if r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}) or r['training_allowed']:raise ValueError('row digest/authorization')
                t=r['sample_times'];n=len(t)
                if n<2 or t[0]!=r['cutoff'] or any(not math.isfinite(x) for x in t) or any(b<=a for a,b in zip(t,t[1:])):raise ValueError('clock')
            if kind=='geometry_signal':
                scenes.add(sid);births+=bool(r['future_births_unmodelled']);resources+=r['resource_id'] is not None
                if r['continuous_clearance_known']:raise ValueError('continuous clearance')
                if r['resource_id'] is not None:
                    poly=Polygon(r['resource_polygon'])
                    if not poly.is_valid or poly.area<=0:raise ValueError('polygon')
                    c['resource_scenes']+=1
                elif r['occupancy'] or r['resource_polygon'] is not None:raise ValueError('resource identity')
                aa=set();c['birth_scenes']+=bool(r['future_births_unmodelled'])
                for a in r['occupancy']:
                    b=a['sampled_contact'];aid=a['actor_id']
                    if len(b)!=n or aid in aa or any(v is not None and type(v) is not bool for v in b):raise ValueError('contact row')
                    aa.add(aid);c['known']+=sum(v is not None for v in b);c['occupied']+=sum(v is True for v in b);c['unknown']+=sum(v is None for v in b)
                    # Exact three-bit DP, no expensive first/last event enumeration.
                    opts=lambda v:(False,True) if v is None else (v,)
                    states={(v,False,False) for v in opts(b[0])}
                    for v in b[1:]:states={(z,e or (x and not z),re or (e and not x and z)) for x,e,re in states for z in opts(v)}
                    re={z for _,_,z in states};c['reentry_positive' if re=={True} else 'reentry_negative' if re=={False} else 'reentry_ambiguous']+=1
                for q in r['signal_transitions']:
                    if q['ego_observation_known'] or q['ego_observed'] is not None:raise ValueError('signal observation leak')
                    c['signal_'+support(q['first_sampled_change_support'],n)]+=1
            elif kind=='raw_queue_context':
                q=r['targets']['first_sampled_start'];out=support(q,n);c[out]+=1;c['informative']+=q['known']
                for q in r['targets']['signal_changes']:support(q['first_sampled_change'],n)
                for q in r['targets']['leader_starts']:support(q['first_sampled_start'],n)
                if out!='ambiguous':
                    L=r['leader_candidates'];x=[len(L),float(L[0]['gap_m']) if L else 0.,float(L[0]['relative_speed_mps']) if L else 0.,len(r['lane_hypotheses']),len(r['recorded_signal_hypotheses'])]
                    if not all(map(math.isfinite,x)):raise ValueError('feature')
                    data[kind][split].append((x,int(out=='positive')))
            else:
                v0,v1=r['initial_speed_mps'],r['terminal_speed_mps'];known=v1 is not None
                if not math.isfinite(v0) or v0<1 or not r['target_time']>r['cutoff'] or r['known']!=known or (known and (not math.isfinite(v1) or v1<0)) or r['speed_drop_proxy']!=(v1<=v0-1 if known else None) or r['training_allowed']!=(split=='training' and known and r['raw_source_replayed']):raise ValueError('speed target')
                c['known' if known else 'unknown']+=1
                if known:c['positive']+=r['speed_drop_proxy'];data[kind][split].append(([v0],int(r['speed_drop_proxy'])))
    if len(scenes)!=s['raw']['scenes'] or resources!=s['raw']['resource_scenes'] or set(ids)!=scenes:raise ValueError('source roster')
    def total(kind,k):return sum(c[k] for n,c in counts.items() if n.startswith(kind+':'))
    for k,field in [('known','sampled_known'),('unknown','sampled_unknown'),('occupied','sampled_occupied')]:
        if total('geometry_signal',k)!=s['raw'][field]:raise ValueError('geometry count')
    for k,field in [('known','raw_speed_known'),('positive','raw_speed_positive')]:
        if total('raw_speed_drop',k)!=s['raw'][field]:raise ValueError('speed count')
    for k,field in [('rows','actors'),('informative','start_known'),('positive','start_positive'),('negative','binary_known_no_crossing'),('ambiguous','binary_ambiguous')]:
        if total('raw_queue_context',k)!=s['raw_queue'][field]:raise ValueError('queue count')
    admission=s.get('geometry_admission')
    if admission is not None:
        if admission['policy']!=GEOMETRY_ADMISSION:raise ValueError('unknown geometry admission policy')
        accepted=admission['accepted_ids'];requested=admission['requested_ids'];rejected=admission['rejected'];bad={r['scenario_id'] for r in rejected}
        if len(set(accepted))!=len(accepted) or len(set(requested))!=len(requested) or len(bad)!=len(rejected) or set(accepted)!=scenes or scenes&bad or set(requested)!=scenes|bad:raise ValueError('geometry admission roster')
        for row in rejected:
            if row['record']['scenario_id']!=row['scenario_id'] or not row['issues'] or row['record']['split'] not in ('training','validation'):raise ValueError('geometry rejection receipt')
        for split in ('training','validation'):
            n=sum(ids[sid][0]==split for sid in scenes);b=sum(r['record']['split']==split for r in rejected)
            if (n,b,n+b)!=(admission['accepted_splits'][split],admission['rejected_splits'][split],admission['requested_splits'][split]):raise ValueError('geometry admission split counts')
    models={}
    for kind,d in data.items():
        if not d['training'] or not d['validation'] or len({v for _,v in d['training']})<2 or len({v for _,v in d['validation']})<2:continue
        x,y=zip(*d['training']);v,z=zip(*d['validation']);m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=7));m.fit(x,y);p=m.predict_proba(v)[:,1];q=np.full(len(z),np.mean(y));score=lambda p:dict(ap=float(average_precision_score(z,p)),brier=float(brier_score_loss(z,p)),nll=float(log_loss(z,p,labels=[0,1])))
        models[kind]=dict(train=len(y),validation=len(z),train_positive=int(sum(y)),validation_positive=int(sum(z)),constant=score(q),logistic=score(p),scope='OFFLINE_PROXY_ONLY_NOT_ONLINE_MODEL_SELECTION')
    result=dict(scope='DERIVED_BYTE_AND_SEMANTIC_AUDIT_NOT_RAW_REPLAY',counts={k:dict(v) for k,v in counts.items()},scenes=len(scenes),resource_scenes=resources,birth_scenes=births,models=models,source_summary_sha256=file_sha(source/'summary.json'),training_allowed=False,formal_sc=False)
    if admission is not None:result['geometry_admission']={k:v for k,v in admission.items() if k.endswith('_splits')};result['geometry_admission']['policy']=admission['policy']
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print(json.dumps(r,indent=2))
