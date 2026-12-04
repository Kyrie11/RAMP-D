#!/usr/bin/env python3
"""Diverse declared controller/receipt scenarios, independently replayable.
No real-world event, sensor or causal intervention authorization."""
import argparse,json,random,sys,hashlib
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.shared_resource_controller import SharedResourceController,SignalCommand
from rampd_core.datasets.split_manifest import canonical_digest

def trace(seed):
    rng=random.Random(seed);roster={'a':'A','b':'B'};clearance=rng.choice([1,2,3]);green=rng.choice([2,4,6]);delay={a:rng.choice([1,2,4,None]) for a in roster};controller=SharedResourceController(roster,clearance_ticks=clearance,green_ticks=green);rows=[];acks=[];prior_msg={a:None for a in roster};prior_occ=None
    for j in range(40):
        # Declared evidence families: unknown occupancy, opposing occupancy,
        # missing/stale ACK and swept evidence, as well as clear intervals.
        occ={a:rng.choices([False,True,None],weights=[.89,.08,.03])[0] for a in roster}
        sweep=None if j==0 or rng.random()<.12 or prior_occ is None or any(x is None for x in prior_occ.values()) else all(x is False for x in prior_occ.values()) and all(x is False for x in occ.values())
        # Sweep True is an explicit assumption of this generated fixture, not
        # a conclusion from endpoints; arbitrary motion not represented.
        prior=controller.command;ack=prior if j>0 and rng.random()>.12 else None
        if ack is not None:acks.append((j,ack))
        inp=dict(step=j,controller=dict(version=prior.version,direction=prior.direction,confirmed=controller.confirmed,empty=controller.empty,age=controller.age,target=controller.target),occupancy=occ,prior_swept_empty=sweep,ack=None if ack is None else dict(version=ack.version,direction=ack.direction),prior_ack_history=[dict(tick=t,version=c.version,direction=c.direction) for t,c in acks if t<j],previous_messages=prior_msg,delay=delay,clearance=clearance,green=green)
        result=controller.step(j,occ,prior_swept_empty=sweep,ack=ack);msgs={}
        for a in roster:
            eligible=[c for t,c in acks if delay[a] is not None and t+delay[a]<=j];c=eligible[-1] if eligible else None;msgs[a]=None if c is None else dict(version=c.version,direction=c.direction)
        target=dict(command=result['command'],permit=result['permit'],event_mark='NONE' if result['command']==dict(version=prior.version,direction=prior.direction) else result['command']['direction'],messages=msgs,message_marks={a:'NONE' if msgs[a]==prior_msg[a] else msgs[a]['direction'] for a in roster})
        rows.append(dict(inputs=inp,targets=target));prior_msg=msgs;prior_occ=occ
    return rows

def verify(rows):
    i=rows[0]['inputs'];ctl=SharedResourceController({'a':'A','b':'B'},clearance_ticks=i['clearance'],green_ticks=i['green']);history=[];msgs={'a':None,'b':None};settings=(i['clearance'],i['green'],dict(i['delay']))
    for j,r in enumerate(rows):
        i,t=r['inputs'],r['targets'];
        if (i['clearance'],i['green'],i['delay'])!=settings:raise ValueError('protocol settings changed within family')
        prev=ctl.command;ack=SignalCommand(**i['ack']) if i['ack'] is not None else None
        if i['step']!=j or i['controller']!=dict(version=prev.version,direction=prev.direction,confirmed=ctl.confirmed,empty=ctl.empty,age=ctl.age,target=ctl.target) or i['previous_messages']!=msgs or i['prior_ack_history']!=[dict(tick=k,version=c.version,direction=c.direction) for k,c in history]:raise ValueError('history replay')
        if ack:history.append((j,ack))
        got=ctl.step(j,i['occupancy'],prior_swept_empty=i['prior_swept_empty'],ack=ack);new={}
        for a,d in i['delay'].items():
            eligible=[c for k,c in history if d is not None and k+d<=j];c=eligible[-1] if eligible else None;new[a]=None if c is None else dict(version=c.version,direction=c.direction)
        expected=dict(command=got['command'],permit=got['permit'],event_mark='NONE' if got['command']==dict(version=prev.version,direction=prev.direction) else got['command']['direction'],messages=new,message_marks={a:'NONE' if new[a]==msgs[a] else new[a]['direction'] for a in new})
        if t!=expected:raise ValueError('controller replay')
        msgs=new

def run(out,n):
    out.mkdir(parents=True,exist_ok=False);rows=[];stats={s:{'event':Counter(),'message':Counter(),'family':0} for s in ('training','validation')}
    for k in range(n):
        seed=81000+k;split='validation' if k%4==0 else 'training';rr=trace(seed);verify(rr);stats[split]['family']+=1
        for r in rr[1:]:
            r.update(family=f'protocol_grid:{seed}',split=split,scope='DECLARED_CONTROLLER_AND_RECEIPT_NOT_PERCEPTION',training_allowed=False,formal_sc=False,online_allowed=False);r['digest']=canonical_digest(r);rows.append(r);stats[split]['event'][r['targets']['event_mark']]+=1;stats[split]['message'].update(r['targets']['message_marks'].values())
    p=out/'rows.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows));s=dict(rows=len(rows),families=n,stats=stats,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),scope='DECLARED_PROTOCOL_DIVERSITY_REVIEW',training_allowed=False,formal_sc=False,online_allowed=False);(out/'summary.json').write_text(json.dumps(s,indent=2));print(s)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--families',type=int,default=48);a=p.parse_args();run(a.output,a.families)
