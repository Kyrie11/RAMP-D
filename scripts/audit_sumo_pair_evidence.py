#!/usr/bin/env python3
"""Audit actual A/AA/B trace bytes; derive scoped joint/causal/occupancy labels.
No simulated hidden behavior parameters, real sensor observation, or SC claims.
Resource interval is a caller-declared 1D physical geometry proxy, not permission.
"""
import argparse,json,sys,math,statistics,xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.sampled_label_contract import first_sample_support
from probe_sumo_queue_intervention import compare,command_at

IDS=('ego','B','C')

def audit(directory,*,region=(80.,90.)):
    d=Path(directory);s=json.loads((d/'summary.json').read_text());lo,hi=region
    if not all(map(math.isfinite,region)) or lo>=hi or s['scope']!='SUMO_SAMPLED_EGO_RELEASE_INTERVENTION_NOT_REAL_DRIVER_OR_OBSERVATION':raise ValueError('scope/region')
    for name,sha in s['hashes'].items():
        if Path(name).name!=name or file_sha(d/name)!=sha:raise ValueError('source hash '+name)
    for name in ('A.json','AA.json','B.json','routes.xml','net.xml'):
        if name not in s['hashes']:raise ValueError('missing source hash')
    a,aa,b=(json.loads((d/(k+'.json')).read_text()) for k in ('A','AA','B'));p=compare(a,aa,b)
    if not p['paired_replay_pass']:raise ValueError('pair mismatch')
    dt=s['step_s'];release=s['intervention'];da,db=release['A_release_tick'],release['B_release_tick']
    if not math.isfinite(dt) or dt<=0 or not 0<=da<db<len(a)-1:raise ValueError('intervention clock')
    hold=s.get('shared_hold_ticks')
    if hold is not None and (len(hold)!=2 or any(type(t) is not int for t in hold) or not db<=hold[0]<hold[1]<len(a)-1):raise ValueError('shared hold clock')
    L=float(ET.parse(d/'routes.xml').getroot().find('vType').get('length'));mg=float(ET.parse(d/'routes.xml').getroot().find('vType').get('minGap'))
    if not 0<L<20 or mg<0:raise ValueError('vehicle geometry')
    for name,r,cut in [('A',a,da),('AA',aa,da),('B',b,db)]:
        for j,x in enumerate(r):
            if x['tick']!=j or abs(x['time_s']-r[0]['time_s']-j*dt)>1e-6 or set(x['state'])!=set(IDS) or any(len(v)!=2 or not all(map(math.isfinite,v)) for v in x['state'].values()) or x['ego_command']!=(None if j==0 else command_at(j-1,cut,hold)) or not set(x['colliding'])<=set(IDS):raise ValueError('trace contract')
    # Compare complete logged state and collision status; A and AA commands equal.
    if a!=aa or any(x!=y for x,y in zip(a[:da+1],b[:da+1])):raise ValueError('non-reproducible repeat or preintervention')
    histories={}
    if any(k+'_history.json' in s['hashes'] for k in ('A','AA','B')):
        for k,r in [('A',a),('AA',aa),('B',b)]:
            n=k+'_history.json';
            if n not in s['hashes']:raise ValueError('partial history')
            h=json.loads((d/n).read_text());
            if not h or h[-1]['state']!=r[0]['state'] or h[-1]['time_s']!=r[0]['time_s'] or h[-1]['tick']!=0:raise ValueError('history anchor')
            for j,x in enumerate(h):
                if x['tick']!=j+1-len(h) or abs(x['time_s']-h[-1]['time_s']-x['tick']*dt)>1e-6 or set(x['state'])!=set(IDS) or x['ego_command']!=(None if j==0 else 0.) or any(len(v)!=2 or not all(map(math.isfinite,v)) for v in x['state'].values()):raise ValueError('history contract')
            histories[k]=h
        if not histories['A']==histories['AA']==histories['B']:raise ValueError('prehistory mismatch')
    def hit(r,i):return first_sample_support([abs(x['state'][i][0]-r[0]['state'][i][0])>=.5 for x in r[1:]])
    def hitbin(r,i):return hit(r,i)['allowed'].index(True)
    def gap(x,i,j):return x['state'][i][0]-x['state'][j][0]-L
    def occ(x,i):
        pos=x['state'][i][0];return pos+L/2>=lo and pos-L/2<=hi
    effects={}
    for i in IDS:
        ha,hb=hitbin(a,i),hitbin(b,i);delta=[y['state'][i][0]-x['state'][i][0] for x,y in zip(a,b)];dv=[y['state'][i][1]-x['state'][i][1] for x,y in zip(a,b)]
        effects[i]=dict(A_hit_bin=ha,B_hit_bin=hb,hit_delay_s=(hb-ha)*dt if ha and hb else None,hit_before_A_release=bool(ha and ha<=da),A_displacement_before_release_m=a[da]['state'][i][0]-a[0]['state'][i][0],B_minus_A_final_m=delta[-1],max_abs_position_effect_m=max(map(abs,delta)),mean_abs_speed_effect_mps=statistics.mean(map(abs,dv)),A_entry_bin=next((j for j,x in enumerate(a) if occ(x,i)),None),B_entry_bin=next((j for j,x in enumerate(b) if occ(x,i)),None))
    labels=dict(schema='rampd.sumo_pair_evidence.v1',source_hashes=s['hashes'],seed=s['seed'],dt=dt,vehicle_length_m=L,min_gap_m=mg,intervention=release,history=histories.get('A'),anchor=a[0],region=dict(interval_m=[lo,hi],scope='DECLARED_STRAIGHT_LANE_SAMPLED_FOOTPRINT_PROXY'),arms={k:dict(trajectory={i:[x['state'][i] for x in r] for i in IDS},ego_command=[x['ego_command'] for x in r],response={i:hit(r,i) for i in IDS},sampled_occupancy={i:[occ(x,i) for x in r] for i in IDS},sampled_collision=[x['colliding'] for x in r]) for k,r in [('A',a),('B',b)]},paired_position_delta={i:[y['state'][i][0]-x['state'][i][0] for x,y in zip(a,b)] for i in ('B','C')},evidence_available=dict(joint=True,event=False,occupancy=True,observation=False,viability=False,margin=False,deadline=False,causal=True),training_allowed=False,online_allowed=False,formal_sc=False)
    if hold is not None:labels['shared_hold_ticks']=hold
    labels['digest']=canonical_digest(labels)
    return dict(seed=s['seed'],initial_gaps_m=[gap(a[0],'ego','B'),gap(a[0],'B','C')],min_gap_m=mg,history_present=bool(histories),effect=effects,collision_samples={k:sum(bool(x['colliding']) for x in r) for k,r in [('A',a),('AA',aa),('B',b)]},scope='SAMPLED_SIMULATOR_PAIR_REVIEW_ONLY',formal_sc=False,training_allowed=False),labels

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,nargs='+',required=True);p.add_argument('--region',type=float,nargs=2,default=[80.,90.]);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);reports=[];rows=[]
    for d in a.source:
        r,l=audit(d,region=a.region);reports.append(r);rows.append(l)
    f=a.output/'pair_evidence.jsonl';f.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in rows));(a.output/'summary.json').write_text(json.dumps(dict(reports=reports,labels_sha256=file_sha(f),training_allowed=False,formal_sc=False),indent=2,allow_nan=False));print(reports)
