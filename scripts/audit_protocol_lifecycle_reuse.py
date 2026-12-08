#!/usr/bin/env python3
"""Derive version-bound command/effectivity/perception evidence without new simulation.
Controller permit is entry authorization in this declared model, NOT general law.
Perceived signal is NOT a message-delivery record or hidden human belief.
"""
import argparse,json,sys,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.joint_response_reference import IDS


def lifecycle(run):
    frames=run['frames'];versions=[];changes=[];last=None;prev={};valid=[]
    for k,f in enumerate(frames):
        if f['tick']!=k or set(f['observed'])!=set(IDS):raise ValueError('clock/observer roster')
        cmd=f['command'];v=cmd['version'];d=cmd['direction'];permit=f['permit']
        if d not in ('A','B','RED') or permit not in (None,'A','B') or permit is not None and permit!=d:raise ValueError('command/entry authorization mismatch')
        if last is None or v!=last:
            if last is not None and v!=last+1:raise ValueError('command version gap')
            if versions:versions[-1]['superseded_at_tick']=k
            versions.append(dict(version=v,command_direction=d,issued_tick=k,first_entry_authorized_tick=None,superseded_at_tick=None,entry_authorized_ticks=[],first_positive_perception_tick={i:None for i in IDS},scope='DECLARED_CONTROLLER_ENTRY_AUTHORIZATION_NOT_ACTUAL_ROAD_LAW_OR_RECEIPT'))
            last=v
        elif versions[-1]['command_direction']!=d:raise ValueError('same version different command')
        z=versions[-1]
        if permit is not None:
            z['entry_authorized_ticks'].append(k)
            if z['first_entry_authorized_tick'] is None:z['first_entry_authorized_tick']=k
        for i,val in f['observed'].items():
            if val not in (None,'A','B') or val is not None and val!=permit:raise ValueError('perception inconsistent with declared compliant mechanism')
            if val is not None and z['first_positive_perception_tick'][i] is None:z['first_positive_perception_tick'][i]=k
            if k and prev[i]!=val:changes.append(dict(actor=i,tick=k,old=prev[i],new=val,positive_version_proxy=v if val is not None else None,receipt_time=None))
        prev=f['observed'];valid.append(permit)
    return versions,changes


def run(source,receipt,out):
    p=source/'source_runs.jsonl';g=json.loads(receipt.read_text())
    if g.get('status')!='DECLARED_LABEL_REPLAY_PASS' or g.get('files',{}).get(p.name)!=file_sha(p) or g.get('formal_sc') is not False:raise ValueError('source audit binding')
    groups=collections.defaultdict(dict);stats=collections.Counter();delays=[];pd=[];out.mkdir(parents=True,exist_ok=False)
    with (out/'versions.jsonl').open('w') as f:
        for r in map(json.loads,p.open()):
            if canonical_digest({k:v for k,v in r.items() if k!='digest'})!=r['digest']:raise ValueError('source digest')
            key=(r['family'],r['ack'],r.get('initial_ack',0),tuple(r['release']),tuple(r['reaction']),r['green'],r['steps'])
            if r['wait'] in groups[key]:raise ValueError('duplicate intervention')
            groups[key][r['wait']]=r;versions,changes=lifecycle(r);stats['runs']+=1;stats['command_versions']+=len(versions);stats['perception_changes']+=len(changes)
            for z in versions:
                t=z['first_entry_authorized_tick'];stats['versions_with_entry_authorization']+=int(t is not None)
                if t is not None:
                    delays.append(t-z['issued_tick'])
                    for v in z['first_positive_perception_tick'].values():
                        if v is not None:pd.append(v-t)
            f.write(json.dumps(dict(run_digest=r['digest'],family=r['family'],split='training' if r['family']<6 else 'validation',versions=versions,perception_changes=changes,training_allowed=False),separators=(',',':'))+'\n')
    c={h:collections.Counter() for h in (8,30,60,119)}
    for pair in groups.values():
        if set(pair)!={0,8}:raise ValueError('pair roster')
        a,b=pair[0]['frames'],pair[8]['frames']
        if a[0]['state']!=b[0]['state']:raise ValueError('initial state mismatch')
        for h,t in c.items():
            t['pairs']+=1;t['command_changed']+=int(any(x['command']!=y['command'] for x,y in zip(a[1:h+1],b[1:h+1])));t['entry_authorization_changed']+=int(any(x['permit']!=y['permit'] for x,y in zip(a[1:h+1],b[1:h+1])));t['ego_perception_changed']+=int(any(x['observed']['e']!=y['observed']['e'] for x,y in zip(a[1:h+1],b[1:h+1])));t['other_perception_changed']+=int(any(any(x['observed'][i]!=y['observed'][i] for i in IDS[1:]) for x,y in zip(a[1:h+1],b[1:h+1])))
    report=dict(scope='DECLARED_CLOCK_LEDGER_REUSE_NO_NEW_EVENTS_OR_HUMAN_RECEIPT_LABELS',counts=dict(stats),issue_to_authorization_ticks=dict(collections.Counter(delays)),authorization_to_positive_perception_ticks=dict(collections.Counter(pd)),paired={str(h):dict(t) for h,t in c.items()},source_sha256=file_sha(p),audit_sha256=file_sha(receipt),versions_sha256=file_sha(out/'versions.jsonl'),training_allowed=False,formal_sc=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2));print(report);return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--audit-receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.audit_receipt,a.output)
