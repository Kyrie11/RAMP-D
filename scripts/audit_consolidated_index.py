#!/usr/bin/env python3
"""Replay every reference against existing source files; never grant new rights."""
import argparse,hashlib,json,sys
from collections import Counter
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def run(index,geometry,recovery,*,fit_diagnostic=True):
    summary=json.loads((index/'summary.json').read_text());p=index/'references.jsonl'
    if sha(p)!=summary['index_sha256']:raise ValueError('index digest')
    paths=[geometry/'geometry_signal.jsonl',geometry/'raw_queue_context.jsonl',geometry/'raw_speed_drop.jsonl',recovery/'mapfree_motion.jsonl'];counts=Counter();scenes={};seen=set();ends=[0]*4;source_counts=Counter();data=[]
    if len(summary['sources'])!=4 or any(sha(f)!=s['sha256'] for f,s in zip(paths,summary['sources'])):raise ValueError('source digest')
    handles=[f.open('rb') for f in paths]
    try:
        for line in p.open():
            r=json.loads(line);i=r['source'];scope=summary['sources'][i]['scope'];f=handles[i]
            if r['offset']!=ends[i] or r['feature_scope']!=scope or r['training_allowed'] or r['online_allowed']:raise ValueError('reference order/scope/permission')
            raw=f.readline();ends[i]+=len(raw)
            if len(raw)!=r['length'] or hashlib.sha256(raw).hexdigest()!=r['sha256']:raise ValueError('row reference digest')
            d=json.loads(raw);k=['sampled_geometry','start_proxy','speed_drop_proxy',None][i] or {'start':'start_proxy','speed_drop':'speed_drop_proxy'}[d['label_type']];sid=d['scenario_id'];split=d['split']
            if (r['kind'],r['scenario_id'],r['split'])!=(k,sid,split) or scenes.setdefault(sid,split)!=split:raise ValueError('reference identity')
            identity=(d['source_digest'],d['cutoff'],d.get('actor_id',d.get('resource_id')),k)
            if identity in seen:raise ValueError('duplicate target')
            seen.add(identity);source_counts[i]+=1
            if k=='start_proxy':
                a=(d['first_sampled_start'] if i==3 else d['targets']['first_sampled_start'])['allowed']
                if not a or any(type(b) is not bool for b in a) or not any(a):raise ValueError('invalid target set')
                state='ambiguous' if a[0] and any(a[1:]) else 'negative' if a[0] else 'positive'
            elif k=='speed_drop_proxy':
                state='unknown' if not d['known'] else 'positive' if d['speed_drop_proxy'] else 'negative'
                if state!='unknown' and fit_diagnostic:data.append((split,float(d['initial_speed_mps']),int(state=='positive'),i==3))
            else:state='structured_mask_required'
            if state!=r['target_state']:raise ValueError('target state mismatch')
            counts[f'{split}:{k}:{scope}:{state}']+=1
        if any(f.read(1) for f in handles):raise ValueError('unindexed source rows')
    finally:
        for f in handles:f.close()
    if dict(counts)!=summary['counts'] or len(seen)!=summary['rows'] or len(scenes)!=summary['scenes_with_rows']:raise ValueError('summary mismatch')
    result=dict(status='PASS_REFERENCE_REPLAY',rows=len(seen),scenes=len(scenes),source_counts=dict(source_counts),counts=dict(counts),speed_drop_diagnostic=None,training_allowed=False,formal_sc=False)
    if fit_diagnostic:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score,brier_score_loss,log_loss
        tr=[z for z in data if z[0]=='training'];va=[z for z in data if z[0]=='validation'];x=lambda rows:np.asarray([[z[1]] for z in rows]);y=lambda rows:np.asarray([z[2] for z in rows])
        if tr and va and len(set(y(tr)))==2:
            model=LogisticRegression(max_iter=1000).fit(x(tr),y(tr));prior=float(y(tr).mean());pred=model.predict_proba(x(va))[:,1]
            def metrics(y,p):return dict(n=len(y),positives=int(sum(y)),ap=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),nll=float(log_loss(y,p,labels=[0,1])))
            result['speed_drop_diagnostic']=dict(train=len(tr),constant=metrics(y(va),np.full(len(va),prior)),speed_only=metrics(y(va),pred))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--recovery',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.index,a.geometry,a.recovery);a.output.write_text(json.dumps(r,indent=2));print(r)
