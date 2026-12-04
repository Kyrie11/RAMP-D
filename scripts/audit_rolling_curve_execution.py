#!/usr/bin/env python3
"""Independent replay of every executed slab under its complete public support.
Reconstructs declared fixture identities, checks absolute clocks and branch
relations. This does not prove unvisited continuous policies or real sensors.
"""
import argparse,json,hashlib,sys
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,verify_path,box,digest
from rampd_core.rolling_curve_planner import context_identity,public_support
from probe_native_lazy_policy_search import scenarios
from replay_curved_execution import plant

def run(a):
    s=json.loads((a.source/'summary.json').read_text());paths={p.name:p for p in a.source.glob('*.jsonl')}
    if s['scope'] not in ('DECLARED_CONTINUOUS_NUMERICAL_ROLLING_NOT_GENERAL_SC','DECLARED_MULTI_RESOURCE_CONTINUOUS_ROLLING_NOT_GENERAL_SC') or set(paths)!=set(s['hashes']) or any(hashlib.sha256(paths[k].read_bytes()).hexdigest()!=v for k,v in s['hashes'].items()):raise ValueError('rolling source binding')
    if s['scope']=='DECLARED_MULTI_RESOURCE_CONTINUOUS_ROLLING_NOT_GENERAL_SC':
        from probe_continuous_resource_bridge import resource_scenarios
        fixtures=resource_scenarios(s['tasks'])
    else:fixtures=scenarios(s['tasks'])
    defs={(fam,receipt):worlds for fam,receipt,worlds in fixtures}
    rootrows=list(map(json.loads,paths['roots.jsonl'].read_text().splitlines()));roots={(r['family'],r['receipt']):r for r in rootrows}
    if len(rootrows)!=len(roots) or set(roots)!=set(defs) or any(r['status'] not in ('UNKNOWN','CERTIFIED_RESTRICTED_SUFFIX') for r in roots.values()):raise ValueError('root roster')
    if sum(r['status']=='CERTIFIED_RESTRICTED_SUFFIX' for r in roots.values())!=s['verified'] or len(roots)-s['verified']!=s['unknown']:raise ValueError('root counts')
    v2=s.get('execution_schema')=='rampd.rolling_execution.v2';seen=set();hist={};cycles=checks=inherit=full_replays=0
    for e in map(json.loads,paths['episodes.jsonl'].read_text().splitlines()):
        key=(e['family'],e['receipt']);worlds=defs[key];true=e['world'];receipt=e['receipt'];identity=(*key,true)
        if identity in seen or true not in worlds or roots[key]['status']!='CERTIFIED_RESTRICTED_SUFFIX' or len(e['trace'])!=4 or not e['accepted']:raise ValueError('episode identity')
        seen.add(identity);B=tuple(worlds);state=INITIAL;history=();point=[0.,0.,0.,2.,0.,0.];prior=None
        for k,r in enumerate(e['trace']):
            cert=r['certificate'];u=r['control'];ck=(*key,history);h=(u,cert['initial'],cert['endpoint'])
            if ck in hist and hist[ck]!=h:raise ValueError('nonanticipative execution mismatch')
            hist[ck]=h
            if r['time']!=k or tuple(r['support'])!=B or r['context']!=context_identity(worlds,receipt) or cert['initial']!=state or not box(cert['endpoint']).contains(r['endpoint']):raise ValueError('execution state/clock')
            point,_=plant(point,u,(0.,0.),cert)
            if any(abs(a-b)>1e-10 for a,b in zip(point,r['endpoint'])) or len(r['endpoint'])!=6:raise ValueError('plant replay mismatch')
            if r['authorization'] not in ('CERTIFIED_RESTRICTED_SUFFIX','INHERITED_RESTRICTED_SUFFIX'):raise ValueError('authorization')
            if v2:
                pol=r['policy'];common=max(0,receipt-k);ps=[p['path'] for p in pol.values()]
                if digest(pol)!=r['policy_digest'] or set(pol)!=set(B) or any(len(p['path'])!=4-k or len(p['certificates'])!=4-k or p['path'][0]!=u or p['certificates'][0]!=cert or p['path'][:common]!=ps[0][:common] for p in pol.values()):raise ValueError('suffix identity/nonanticipativity')
                if r['authorization']=='INHERITED_RESTRICTED_SUFFIX':
                    if pol!=prior:raise ValueError('not the exact previously certified suffix')
                else:
                    expected_replay=[]
                    for w in B:
                        p=pol[w];z=verify_path(state,p['certificates'],p['path'],w,Q(k),True,world_override=worlds[w]);full_replays+=1
                        if not z['ok']:raise ValueError('full suffix replay failed')
                        expected_replay.append(digest(z))
                    if r['replay']!=expected_replay:raise ValueError('authorization replay digest')
            for w in B:
                z=verify_path(state,[cert],[u],w,Q(k),k==3,world_override=worlds[w]);checks+=1
                if not z['ok']:raise ValueError('independent slab replay failed')
            expected='SILENCE' if k+1<receipt else true
            if r['observation']!=expected:raise ValueError('declared sensor mismatch')
            B=public_support(worlds,receipt,k+1,expected,B);history+= (expected,);state=cert['endpoint'];post=r['post']
            if v2:prior={w:dict(path=pol[w]['path'][1:],certificates=pol[w]['certificates'][1:]) for w in B}
            if tuple(post['support'])!=B or post['time']!=k+1 or post['remaining_rank']!=3-k or post['done']!=(k==3):raise ValueError('rank or posterior mismatch')
            if r['authorization']=='INHERITED_RESTRICTED_SUFFIX':
                if k==0 or r['native_path_checks']!=0:raise ValueError('inheritance record')
                inherit+=1
            cycles+=1
    expected={(*key,w) for key,r in roots.items() if r['status']=='CERTIFIED_RESTRICTED_SUFFIX' for w in defs[key]}
    if seen!=expected or len(seen)!=s['episodes'] or cycles!=s['cycles'] or inherit!=s['inherited_cycles']:raise ValueError('coverage/count')
    out=dict(scope='REPLAYED_EXECUTED_CONTINUOUS_SLABS_DECLARED_SUPPORT_ONLY',episodes=len(seen),cycles=cycles,independent_world_slab_checks=checks,public_history_cells=len(hist),inherited_cycles=inherit,source_hashes=s['hashes'],numeric_plant_replayed_cycles=cycles,full_suffix_replays=full_replays,inheritance_identity_verified=v2,formal_sc=False,online_allowed=False,training_allowed=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
