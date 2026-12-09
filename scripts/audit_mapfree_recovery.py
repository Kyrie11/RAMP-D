#!/usr/bin/env python3
"""Join receipts, not incompatible feature tensors. Review only, no training grant."""
import argparse, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest

def run(geometry, recovery, *, fit_diagnostic=True):
    g=json.loads((geometry/'summary.json').read_text());s=json.loads((recovery/'summary.json').read_text());p=recovery/'mapfree_motion.jsonl'
    if s['status']!='MAPFREE_REVIEW_COMPLETE' or s['source_summary_sha256']!=file_sha(geometry/'summary.json') or s['manifest_sha256']!=g['raw_source_sha256'] or s['output_sha256']!=file_sha(p):raise ValueError('recovery receipt')
    a=g['geometry_admission'];bad={r['scenario_id']:r['record'] for r in a['rejected']};good=set(a['accepted_ids']);roster=set(s['recovered_ids'])
    if roster!=set(bad) or len(roster)!=len(s['recovered_ids']) or good&roster or good|roster!=set(a['requested_ids']):raise ValueError('scene partition')
    if any(s.get(k) is not False for k in ('training_allowed','formal_sc','geometry_admitted')):raise ValueError('authorization')
    seen=set();counts=Counter();outcomes=Counter();scenes=defaultdict(set);data=defaultdict(list)
    for line in p.open():
        r=json.loads(line);sid=r['scenario_id'];split=r['split'];kind=r['label_type'];key=(r['source_digest'],r['actor_id'],r['cutoff'],kind)
        b=bad[sid]
        if r['source_digest']!=b['record_sha256'] or split!=b['split'] or key in seen or not math.isfinite(r['cutoff']) or r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}):raise ValueError('row provenance')
        if r['raw_source_replayed'] is not True or any(r[k] is not False for k in ('training_allowed','online_allowed','geometry_known','formal_sc')):raise ValueError('row permission')
        seen.add(key);counts[split+':'+kind]+=1;scenes[split+':'+kind].add(sid)
        if kind=='start':
            t=r['sample_times'];q=r['first_sampled_start'];allowed=q['allowed']
            if len(t)<2 or t[0]!=r['cutoff'] or len(t)!=len(allowed) or any(not math.isfinite(v) for v in t) or any(y<=x for x,y in zip(t,t[1:])) or any(type(v)!=bool for v in allowed) or not any(allowed) or type(q['known'])!=bool or q['known']==all(allowed):raise ValueError('start support')
            outcome='ambiguous' if allowed[0] and any(allowed[1:]) else 'negative' if allowed[0] else 'positive'
        elif kind=='speed_drop':
            v=r['initial_speed_mps'];w=r['terminal_speed_mps'];known=w is not None
            if not math.isfinite(v) or v<1 or not math.isfinite(r['target_time']) or r['target_time']<=r['cutoff'] or r['known'] is not known or (known and (not math.isfinite(w) or w<0)) or r['speed_drop_proxy']!=(w<=v-1 if known else None):raise ValueError('speed target')
            outcome='unknown' if not known else 'positive' if r['speed_drop_proxy'] else 'negative'
            if known and fit_diagnostic:data[split].append((v,int(outcome=='positive')))
        else:raise ValueError('unknown label type')
        outcomes[split+':'+kind+':'+outcome]+=1
    if dict(counts)!=s['counts']:raise ValueError('count mismatch')
    models={}
    if fit_diagnostic and all(data[x] and len({y for _,y in data[x]})==2 for x in ('training','validation')):
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score,brier_score_loss,log_loss
        import numpy as np
        x,y=zip(*data['training']);v,z=zip(*data['validation']);m=LogisticRegression(max_iter=500).fit(np.array(x)[:,None],y);q=m.predict_proba(np.array(v)[:,None])[:,1]
        def score(p):return dict(ap=float(average_precision_score(z,p)),brier=float(brier_score_loss(z,p)),nll=float(log_loss(z,p,labels=[0,1])))
        models['speed_drop']=dict(constant=score(np.full(len(z),np.mean(y))),initial_speed=score(q),scope='MAPFREE_OFFLINE_PROXY')
    return dict(status='PASS',scope='RECEIPT_AND_LABEL_SEMANTICS_NOT_INDEPENDENT_RAW_REPLAY',requested=len(good|roster),geometry_accepted=len(good),mapfree_recovered=len(roster),mapfree_rows=len(seen),counts=dict(counts),outcomes=dict(outcomes),label_scene_counts={k:len(v) for k,v in scenes.items()},models=models,source_summary_sha256=file_sha(geometry/'summary.json'),recovery_summary_sha256=file_sha(recovery/'summary.json'),training_allowed=False,formal_sc=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--geometry',type=Path,required=True);p.add_argument('--recovery',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.geometry,a.recovery);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print(r)
