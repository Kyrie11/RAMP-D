#!/usr/bin/env python3
"""Offline history-conditioned labels; no forecast/model claim."""
import argparse, json, sys, hashlib
from pathlib import Path
from fractions import Fraction
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.rolling_resource_history import ResourceHistory
from rampd_core.datasets.split_manifest import canonical_digest


def run(source,horizons=(10,30,60,90,150)):
    p=source/'rows.jsonl'; s=json.loads((source/'summary.json').read_text())
    if hashlib.sha256(p.read_bytes()).hexdigest()!=s['rows_sha256'] or s['continuous_labels']!=0: raise ValueError('sample receipt')
    stats={str(h):Counter() for h in horizons}; seen=set()
    for line in p.open():
        r=json.loads(line); d=r.pop('digest'); key=(r['family']+':'+r['arm'],r['actor'],r['resource'])
        if canonical_digest(r)!=d or key in seen or r['source_sha256']!=s['source_sha256'] or r['training_allowed'] is not False: raise ValueError('row binding')
        seen.add(key); b=r['sampled_occupancy']; t=r['clock']
        if len(b)!=len(t) or len(b)<2 or any(abs(y-x-.1)>1e-5 for x,y in zip(t,t[1:])): raise ValueError('clock')
        mem=ResourceHistory.start(key,0,b[0]);
        for i in range(len(b)-1):
            if i:mem=mem.append(key,Fraction(i,10),b[i])
            for h in horizons:
                if i+h>=len(b): continue
                # Risk set: known currently clear after a known exit. No
                # conditioning on future labels or on hidden simulator state.
                if mem.states!=frozenset({(False,True)}):continue
                z=mem.future_reentry_support(b[i+1:i+h+1]);c=stats[str(h)];c['at_risk_windows']+=1
                v=z['reentry_allowed'];c['positive' if v==[True] else 'negative_within_horizon' if v==[False] else 'ambiguous']+=1
    return dict(scope='OFFLINE_HISTORY_CONDITIONED_REENTRY_NOT_MODEL_EVALUATION',rows=len(seen),horizons={k:dict(v) for k,v in stats.items()},training_allowed=False,formal_sc=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=run(a.source);a.output.write_text(json.dumps(r,indent=2));print(r)
