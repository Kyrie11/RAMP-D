#!/usr/bin/env python3
"""Recompute known/unknown sampled resource sequences across horizons.
Full-log event spans are offline diagnostics, not public inputs or predictions.
"""
import argparse,json,sys,hashlib,math
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.resource_sequence_contract import sequence_receipt


def audit(source, horizons=(10,30,60,90)):
    p=source/'rows.jsonl';s=json.loads((source/'summary.json').read_text());h=hashlib.sha256(p.read_bytes()).hexdigest()
    if h!=s['rows_sha256'] or s['training_allowed'] is not False or s['continuous_labels']!=0:raise ValueError('sample receipt')
    if not horizons or any(type(n) is not int or n<1 for n in horizons) or len(set(horizons))!=len(horizons):raise ValueError('horizon grid')
    stats={str(n):Counter() for n in horizons};seen=set();events=[];counts=Counter()
    for line in p.open():
        r=json.loads(line);digest=r.pop('digest');key=(r['family'],r['arm'],r['actor'],r['resource'])
        if canonical_digest(r)!=digest or key in seen or r['source_sha256']!=s['source_sha256'] or r['training_allowed'] is not False or r['physical_authorization'] is not False or r['continuous_occupancy'] is not None:raise ValueError('sample row binding')
        seen.add(key);t=r['clock'];b=r['sampled_occupancy'];known=r['sampled_known']
        if len(t)!=len(b) or len(known)!=len(b) or len(b)<2 or any(type(k) is not bool or k!=(v is not None) for k,v in zip(known,b)) or any(not math.isfinite(x) for x in t) or any(abs(y-x-.1)>1e-5 for x,y in zip(t,t[1:])) or sequence_receipt(b)!=r['events']:raise ValueError('sample time/label contract')
        counts['rows']+=1;counts['samples']+=len(b);counts['known']+=sum(known);counts['reentry_positive']+=r['events']['reentry_allowed']==[True]
        # Consecutive known transitions only. Gaps break definite event-pair identity.
        last_exit=None
        for i,(a,z) in enumerate(zip(b,b[1:]),1):
            if a is None or z is None:last_exit=None
            elif a and not z:last_exit=i
            elif not a and z and last_exit is not None:
                events.append(dict(family=r['family'],arm=r['arm'],actor=r['actor'],resource=r['resource'],exit_knot=last_exit,reentry_knot=i,gap_s=t[i]-t[last_exit],min_window_intervals=i-last_exit+1));last_exit=None
        # Count all full-length windows, not only hand-selected forecast cutoffs.
        for n in horizons:
            c=stats[str(n)]
            for i in range(len(b)-n):
                q=b[i:i+n+1];c['windows']+=1
                if any(v is None for v in q):
                    a=sequence_receipt(q)['reentry_allowed'];c['unknown']+=a==[False,True];c['positive']+=a==[True];c['negative_within_horizon']+=a==[False]
                else:
                    exit_seen=False;pos=False
                    for a,z in zip(q,q[1:]):
                        if a and not z:exit_seen=True
                        elif exit_seen and not a and z:pos=True;break
                    c['positive']+=pos;c['negative_within_horizon']+=not pos
    if counts['rows']!=s['rows'] or counts['samples']!=s['sampled_labels'] or counts['reentry_positive']!=s['reentry_positive']:raise ValueError('sample summary binding')
    return dict(scope='OFFLINE_SAMPLE_HORIZON_COVERAGE_NOT_CONTINUOUS_OR_PREDICTION',rows_sha256=h,counts=dict(counts),horizons={k:dict(v) for k,v in stats.items()},event_pairs=events,training_allowed=False,physical_authorization=False,formal_sc=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(a.source);a.output.write_text(json.dumps(r,indent=2,allow_nan=False));print(json.dumps(r,indent=2))
