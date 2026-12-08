"""Four-layer completion: scoped labels from audited declared corridor paths.
No conversion of observational WOMD into intervention truth. A tick is 0.5 s.
The source is the existing exact-response protocol grid, NOT a new simulator.
"""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import json
from .factual_dataset import file_sha
from .joint_response_reference import IDS, rollout, geometry
from .shared_resource_scenario import ROSTER
from .split_manifest import canonical_digest

HORIZONS=(8,30,60,119)
PROFILES=((0,0,1,2),(0,2,0,1),(0,3,2,0))
FILES=('source_runs.jsonl','training.jsonl','validation.jsonl')
DOMAIN='DECLARED_EXACT_OBSERVATION_COMPLIANT_RESPONSE'
DT=.5


def configs(family):
    """Explicit predeclared roster; independent of held-out outcomes."""
    return [dict(family=family,ack=a,initial_ack=i,release=list(l),reaction=list(p),green=16 if family<6 else 19,steps=120)
            for a,i,l,p in product((1,3),(0,5),((0,0,0,0),(0,2,0,1)),PROFILES)]


def hypothesis_key(c):
    return (c['ack'],c.get('initial_ack',0),tuple(c['release']),tuple(c['reaction']))


def source_runs(source,receipt,*,replay=True):
    gate=json.loads(receipt.read_text())
    if (gate.get('status')!='DECLARED_LABEL_REPLAY_PASS' or gate.get('domain')!=DOMAIN or gate.get('formal_sc') is not False
        or gate.get('real_world_training_allowed') is not False or gate.get('files')!={n:file_sha(source/n) for n in FILES}):
        raise ValueError('exact protocol audit binding required')
    groups={};seen=set()
    for line in (source/FILES[0]).open():
        r=json.loads(line);f=r['family'];w=r['wait'];k=(f,w,hypothesis_key(r))
        if (k in groups or r['digest'] in seen or r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'})
            or r.get('real_world_training_allowed') is not False or r.get('formal_sc') is not False or r.get('generated_by')!='DECLARED_RESPONSE'):
            raise ValueError('source identity/scope')
        c=next((c for c in configs(f) if hypothesis_key(c)==hypothesis_key(r)),None)
        if c is None or w not in (0,8) or r['steps']!=120 or r['green']!=c['green'] or (replay and rollout(**c,wait=w)!=r):raise ValueError('source replay/config mismatch')
        groups[k]=r;seen.add(r['digest'])
    expected={(f,w,hypothesis_key(c)) for f in range(9) for w in (0,8) for c in configs(f)}
    if set(groups)!=expected:raise ValueError('incomplete declared roster')
    return groups


def split(f):return 'training' if f<6 else 'validation'


def episodes(r):
    """First move after each uninterrupted eligibility onset. Loss is survival
    NLL over the at-risk sequence. An eligibility interruption ends the risk
    episode (informative competing termination, NOT human independent censoring).
    After first move, continuation is deterministic in this declared model only.
    Features are private-hypothesis features, never public observed truth.
    """
    profile=PROFILES.index(tuple(r['reaction']))
    for j,i in enumerate(IDS[1:],1):
        onset=None;xs=[];end_reason=None;hit=False;active=False
        for f in r['frames']:
            if f['eligible'][j]:
                if not active:
                    active=True;onset=f['tick'];xs=[];hit=False
                if not hit:
                    # Exclude exact permit from actor inputs. It is only used by controller.
                    xs.append(list(f['features'][j][:9]))
                    if f['actions'][i]:hit=True
                elif not f['actions'][i]:raise ValueError('declared continuation rule violated')
            elif active:
                end_reason='ELIGIBILITY_INTERRUPTED'
                yield episode_row(r,i,j,profile,onset,xs,hit,end_reason)
                active=False
        if active:yield episode_row(r,i,j,profile,onset,xs,hit,'HORIZON_END')


def episode_row(r,i,j,profile,onset,xs,hit,end_reason):
    n=len(xs)
    if n<1:raise ValueError('empty at-risk sequence')
    row=dict(schema='rampd.response_episode.v1',family=r['family'],split=split(r['family']),run_digest=r['digest'],
             actor_id=i,actor_index=j,profile_hypothesis=profile,cutoff_tick=onset,dt_s=DT,at_risk_features=xs,
             first_move_tick=onset+n-1 if hit else None,observed_risk_steps=n,
             termination='MOVE_OBSERVED' if hit else end_reason,
             target=[0]*(n-int(hit))+([1] if hit else []),domain=DOMAIN,
             feature_scope='PRIVATE_DECLARED_WORLD_HYPOTHESIS_NOT_PUBLIC_INPUT',
             model_training_allowed=split(r['family'])=='training',real_world_training_allowed=False,formal_sc=False,online_allowed=False)
    row['digest']=canonical_digest(row);return row


def path_targets(r,h=119):
    """All targets from the SAME world, after common cutoff. Clock/state knots
    at k+1; motion applied at k. No event is fabricated from no change."""
    frames=r['frames'];out=[]
    for k in range(1,h+1):
        prev,f=frames[k-1:k+1]
        if prev['next_state']!=f['state']:raise ValueError('state handoff')
        out.append(dict(progress=[f['state'][i] for i in IDS],occupancy=[f['occupancy'][i] for i in IDS],
                        entry=[not prev['occupancy'][i] and prev['spans'][i] is not None for i in IDS],
                        exit=[prev['spans'][i] is not None and not f['occupancy'][i] for i in IDS],
                        command_change=prev['command']!=f['command'],command=f['command'],permit=f['permit'],
                        perception=[f['observed'][i] for i in IDS]))
    return out


def pair_row(a,b):
    if a['wait']!=0 or b['wait']!=8 or a['family']!=b['family'] or hypothesis_key(a)!=hypothesis_key(b) or a['frames'][0]['state']!=b['frames'][0]['state'] or a['frames'][0]['observed']!=b['frames'][0]['observed']:raise ValueError('matched intervention mismatch')
    x,y=path_targets(a),path_targets(b)
    row=dict(schema='rampd.response_pair.v1',family=a['family'],split=split(a['family']),source_run_digests=[a['digest'],b['digest']],cutoff_tick=0,dt_s=DT,actor_ids=list(IDS),intervention_wait_ticks=[0,8],horizons=list(HORIZONS),
             pair_id=canonical_digest([a['family'],hypothesis_key(a)]),arms=[x,y],
             motion_delta=[[q-p for p,q in zip(u['progress'][1:],v['progress'][1:])] for u,v in zip(x,y)],
             external_event_invariance_target=None,external_event_mask=False,
             scope='DECLARED_ACTUATED_CONTROLLER_PAIRED_RESPONSE_NOT_REAL_CAUSAL',model_training_allowed=split(a['family'])=='training',real_world_training_allowed=False,formal_sc=False,online_allowed=False)
    row['digest']=canonical_digest(row);return row


def export(source,receipt,out):
    groups=source_runs(source,receipt);out.mkdir(parents=True,exist_ok=False);counts=Counter();pairs=Counter()
    with (out/'episodes.jsonl').open('w') as ep,(out/'pairs.jsonl').open('w') as pa:
        for (f,w,k),r in groups.items():
            for e in episodes(r):
                ep.write(json.dumps(e,separators=(',',':'))+'\n');counts[f'{e["split"]}:{e["termination"]}']+=1;counts[f'{e["split"]}:risk_steps']+=len(e['target'])
            if w==0:
                q=pair_row(r,groups[f,8,k]);pa.write(json.dumps(q,separators=(',',':'))+'\n')
                for h in HORIZONS:
                    p,v=q['arms'];s=split(f);pairs[f'{s}:{h}:pairs']+=1
                    pairs[f'{s}:{h}:motion_changed']+=int(any(any(z) for z in q['motion_delta'][:h]))
                    pairs[f'{s}:{h}:command_changed']+=int(any(x['command']!=y['command'] for x,y in zip(p[:h],v[:h])))
    result=dict(status='DECLARED_RESPONSE_EPISODES_AND_PAIRS_REPLAY_PASS',source_hashes={n:file_sha(source/n) for n in FILES},audit_sha256=file_sha(receipt),files={n:file_sha(out/n) for n in ('episodes.jsonl','pairs.jsonl')},counts=dict(counts),pair_counts=dict(pairs),dt_s=DT,source_runs=len(groups),formal_sc=False,real_world_training_allowed=False,online_allowed=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2));return result


def verify_export(source,receipt,labels,groups):
    """Recompute every row from bound source, including order and masks."""
    g=json.loads((labels/'summary.json').read_text())
    if (g.get('status')!='DECLARED_RESPONSE_EPISODES_AND_PAIRS_REPLAY_PASS' or g.get('formal_sc') is not False or g.get('real_world_training_allowed') is not False or g.get('online_allowed') is not False or g.get('dt_s')!=DT or g.get('audit_sha256')!=file_sha(receipt) or g.get('source_hashes')!={n:file_sha(source/n) for n in FILES} or g.get('files')!={n:file_sha(labels/n) for n in ('episodes.jsonl','pairs.jsonl')}):raise ValueError('derived label binding')
    from itertools import zip_longest
    e=(e for r in groups.values() for e in episodes(r));p=(pair_row(r,groups[f,8,k]) for (f,w,k),r in groups.items() if w==0)
    result=[]
    for name,expected in [('episodes',e),('pairs',p)]:
        rows=[]
        with (labels/(name+'.jsonl')).open() as stream:
            for x,y in zip_longest(map(json.loads,stream),expected):
                if x is None or x!=y:raise ValueError('derived row replay mismatch '+name)
                rows.append(x)
        result.append(rows)
    return result
