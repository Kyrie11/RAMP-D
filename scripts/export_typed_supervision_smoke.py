#!/usr/bin/env python3
"""Review-only typed inputs/targets from audited domains, no pooled hidden-world encoder.
Each route is disjoint and explicit. Missing supervision never becomes a zero label.
"""
import argparse,hashlib,json,math,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import canonical_digest
digest=canonical_digest
from rampd_core.shared_resource_controller import SharedResourceController,SignalCommand
from rampd_core.datasets.sampled_label_contract import first_sample_support,sampled_transitions
from rampd_core.learning.scoped_training import load_finite_smoke
from audit_carla_lidar_receipt import audit as lidar_audit

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def checked_lines(path,expected,hash_fn=canonical_digest):
    if sha(path)!=expected:raise ValueError('file binding')
    out=[]
    for r in map(json.loads,path.read_text().splitlines()):
        if hash_fn({k:v for k,v in r.items() if k!='digest'})!=r['digest']:raise ValueError('row binding')
        out.append(r)
    return out

def controller_targets(data):
    """Independently replay exact declared controller and scheduled messages.
    Inputs for a one-step mark are prior state and current conditional world
    evidence, never the realized next command or delivered message.
    """
    if data['scope']!='DECLARED_ACTUATED_CONTROLLER_COMMON_PATH_NOT_CALIBRATED_REA' or data['training_allowed'] is not False:raise ValueError('protocol source')
    ids=('ego','A','B','C');dirs={i:'A' if j%2==0 else 'B' for j,i in enumerate(ids)};delays={i:1+j%2 for j,i in enumerate(ids)};marks={'RED':1,'A':2,'B':3};out=[]
    for case in data['cases']:
        roster=case['world_ids'];ctl={w:SharedResourceController(dirs,clearance_ticks=2,green_ticks=6) for w in roster};acks={w:[] for w in roster};prior={};messages={w:{i:None for i in ids} for w in roster}
        for j,row in enumerate(case['rows']):
            if row['step']!=j or [w['world_id'] for w in row['worlds']]!=roster:raise ValueError('protocol clock/roster')
            for w in row['worlds']:
                wid=w['world_id'];c=ctl[wid];old=c.command;ack=None if j==0 else old;prior_cmd={'version':old.version,'direction':old.direction};prior_occ=prior[wid]['occupancy'] if j else None
                if not case['linear_translation_proxy'] and w['prior_swept_empty_proxy'] is not None:raise ValueError('unexpected sweep')
                before=dict(command=prior_cmd,empty_ticks=c.empty,green_age=c.age,confirmed=c.confirmed,target=c.target)
                if ack is not None:acks[wid].append((j,ack))
                got=c.step(j,w['occupancy'],prior_swept_empty=w['prior_swept_empty_proxy'],ack=ack)
                if got!=w['controller']:raise ValueError('controller replay')
                mm={}
                for aid in ids:
                    eligible=[x for tick,x in acks[wid] if tick+delays[aid]<=j];cmd=eligible[-1] if eligible else None;mm[aid]=None if cmd is None else {'version':cmd.version,'direction':cmd.direction}
                if mm!=w['public_messages']:raise ValueError('delivery replay')
                if j:
                    # Prior messages/ACK history, not future realized receipt.
                    event=marks[got['command']['direction']] if got['command']!=prior_cmd else 0
                    inp=dict(step=j,prior_controller=before,current_occupancy=w['occupancy'],prior_sweep=w['prior_swept_empty_proxy'],ack=None if ack is None else prior_cmd,prior_occupancy=prior_occ,prior_messages=messages[wid],delivery_delay=delays,prior_ack_history=[dict(tick=t,version=c.version,direction=c.direction) for t,c in acks[wid] if t<j])
                    obs={i:marks[mm[i]['direction']] if mm[i] is not None and mm[i]!=messages[wid][i] else 0 for i in ids}
                    out.append(dict(identity=[case['case'],case['linear_translation_proxy'],wid,j],inputs=inp,targets=dict(event_mark=event,declared_message_delivery=obs),scope='DECLARED_ONE_STEP_PROTOCOL_MARKS_NOT_REAL_PERCEPTION'))
                prior[wid]=w;messages[wid]=mm
    return out

def run(a):
    data=[];counts=Counter();scopes=Counter();source_hashes={}
    def emit(route,family,split,inputs,targets,scope,source):
        if not targets or split not in ('training','validation','plumbing_only'):raise ValueError('empty target/split')
        row=dict(schema='rampd.typed_review.v1',route=route,family=family,split=split,inputs=inputs,targets=targets,scope=scope,source=source,production_training_allowed=False,online_allowed=False,formal_sc=False);row['digest']=canonical_digest(row);data.append(row);counts[route]+=1;scopes[scope]+=1
    # 9 independently re-audited historical simulator pairs, disjoint seed families.
    p=a.sumo/'pair_evidence.jsonl';s=json.loads((a.sumo/'summary.json').read_text());source_hashes['sumo']=sha(p);pairs=checked_lines(p,s['labels_sha256']);seen=set();ids=('ego','B','C');joint_points=occ_points=causal_points=0
    for r in pairs:
        fam='sumo:'+str(r['seed']);split='validation' if r['seed']==27 else 'training';key=(fam,r['source_hashes']['A.json'],r['source_hashes']['B.json'])
        if key in seen or not r['history'] or r['source_hashes']['A.json']!=r['source_hashes']['AA.json']:raise ValueError('paired provenance/history')
        seen.add(key);h=r['history'];H=len(r['arms']['A']['trajectory']['ego'])-1
        if H<1 or not 0<r['vehicle_length_m']<20 or h[-1]['state']!=r['anchor']['state'] or r['dt']<=0:raise ValueError('anchor')
        origin=h[-1]['state']['ego'][0];history=[[[float(q['state'][i][0]-origin),float(q['state'][i][1])] for i in ids] for q in h];arms={};cmds={}
        for arm in ('A','B'):
            z=r['arms'][arm];cmd=z['ego_command'];
            if len(cmd)!=H+1 or cmd[0] is not None or any(c not in (0.,-1.) for c in cmd[1:]):raise ValueError('command clock')
            cmds[arm]=cmd[1:];xy=[];oc=[]
            for aid in ids:
                tr=z['trajectory'][aid];bits=z['sampled_occupancy'][aid]
                if len(tr)!=H+1 or len(bits)!=H+1 or tr[0]!=r['anchor']['state'][aid] or any(type(v)!=bool for v in bits):raise ValueError('trajectory roster')
                lo,hi=r['region']['interval_m'];half=r['vehicle_length_m']/2
                if [x[0]+half>=lo and x[0]-half<=hi for x in tr]!=bits:raise ValueError('sampled geometry replay')
                if first_sample_support([abs(x[0]-tr[0][0])>=.5 for x in tr[1:]])!=z['response'][aid]:raise ValueError('response replay')
                xy.append([[float(x[0]-origin),0.] for x in tr[1:]]);oc.append(bits[1:])
            arms[arm]=dict(xy=xy,occupancy=oc);joint_points+=3*H;occ_points+=3*H
            emit('joint_occupancy',fam,split,dict(history=history,candidate_command=cmds[arm],dt=r['dt'],relative_resource=[x-origin for x in r['region']['interval_m']],vehicle_length_m=r['vehicle_length_m'],actor_ids=ids),dict(xy=xy,xy_known=[[True]*H for _ in ids],sampled_occupancy=oc,anchor_occupied=[z['sampled_occupancy'][i][0] for i in ids],sampled_transitions=[sampled_transitions(z['sampled_occupancy'][i]) for i in ids],occupancy_known=[[True]*H for _ in ids]),'SUMO_STRAIGHT_SAMPLED_TRAJECTORY_AND_CONTACT',r['digest']+':'+arm)
        delta=[[[b[0]-a[0],0.] for a,b in zip(arms['A']['xy'][i],arms['B']['xy'][i])] for i in (1,2)]
        if any(abs(x[0]-y)>1e-9 for i,aid in enumerate(ids[1:]) for x,y in zip(delta[i],r['paired_position_delta'][aid][1:])):raise ValueError('paired delta')
        causal_points+=2*H;emit('causal_pair',fam,split,dict(history=history,commands=cmds,dt=r['dt'],actor_ids=ids),dict(delta=delta,known=[[True]*H for _ in range(2)]),'SUMO_PAIRED_OTHER_ACTOR_EFFECT_NOT_REAL_COUNTERFACTUAL',r['digest'])
    # Single declared fixture: plumbing-only, no independent calibration claim.
    source_hashes['actuated']=sha(a.actuated);protocol=controller_targets(json.loads(a.actuated.read_text()));event_count=obs_count=0
    for r in protocol:
        emit('event_observation','protocol:single_fixture','plumbing_only',r['inputs'],r['targets'],r['scope'],r['identity']);event_count+=1;obs_count+=len(r['targets']['declared_message_delivery'])
    # Finite task-level viability and restricted waiting time. Features are
    # exclusively from the declared hypothesis roster (existing adapter).
    finite,_=load_finite_smoke(a.finite);source_hashes['finite']=sha(a.finite/'evidence.jsonl')
    for i,r in enumerate(finite):
        emit('finite_task',r['family'],r['split'],dict(features=r['features']),dict(viability=r['viability'],wait_remaining=r['wait_remaining']),r['scope'],i)
    # Native paths: a failed path is not a negative task-level label.
    s=json.loads((a.curve/'summary.json').read_text());
    if s['scope']!='REPLAYED_FINITE_CONTINUOUS_TRAINING_EVIDENCE':raise ValueError('Native evidence scope')
    for name in ('candidate_world','prefix_grid'):
        p=a.curve/(name+'.jsonl');source_hashes[name]=sha(p);rr=checked_lines(p,s['hashes'][p.name],digest)
        for r in rr:
            fam='native:'+r['family'];split='training' if int(r['family'].rsplit('_',1)[1])<2 else 'validation'
            if name=='candidate_world':
                v=r['targets']['candidate_path_verdict'];emit('native_candidate',fam,split,r['inputs'],dict(candidate_viability=1 if v=='PASS' else 0 if v=='FAIL' else None,component_lower=r['targets']['certified_component_lower']),'NATIVE_CANDIDATE_WORLD_NOT_TASK_VIABILITY',r['digest'])
            else:emit('native_prefix_grid',fam,split,r['inputs']|{'receipt':r['receipt']},dict(root_viability=r['root_viability'],lower=r['lower'],upper=r['upper']),'FINITE_COMMON_CONTROL_PREFIX_GRID_NOT_GENERAL_DEFERRAL',r['digest'])
    la=lidar_audit(a.lidar);source_hashes['lidar']=la['summary_sha256']
    # Aligned raw bytes are evidence of acquisition, not labels of actors/free space.
    for r in json.loads((a.lidar/'summary.json').read_text())['rows']:
        emit('raw_lidar','carla:single_static_session','plumbing_only',dict(frame=r['frame'],time_s=r['time_s'],raw_sha256=r['measurement_sha256']),dict(raw_available=r['status']=='ALIGNED_RAW_MEASUREMENT',detection=None,visible_free_space=None),'RAW_ACQUISITION_ONLY',r['frame'])
    # Split check is per source-family. Multiple objectives may reuse it.
    famsplit={}
    for r in data:
        if famsplit.setdefault(r['family'],r['split'])!=r['split']:raise ValueError('family leakage')
    a.output.mkdir(parents=True,exist_ok=False);p=a.output/'typed.jsonl';p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in data));summary=dict(scope='TYPED_REVIEW_ONLY_NOT_PRODUCTION_TRAINING',rows=len(data),routes=dict(counts),scopes=dict(scopes),source_hashes=source_hashes,labels=dict(joint_sample_points=joint_points,occupancy_sample_points=occ_points,causal_paired_points=causal_points,event_one_step_marks=event_count,declared_message_one_step_marks=obs_count,finite_viability=len(finite),finite_wait=sum(r['wait_remaining'] is not None for r in finite),native_candidate_known=sum(r['targets']['candidate_viability'] is not None for r in data if r['route']=='native_candidate'),native_component_rows=sum(r['targets']['component_lower'] is not None for r in data if r['route']=='native_candidate'),native_prefix_bounds=sum(r['targets']['lower'] is not None for r in data if r['route']=='native_prefix_grid'),real_sensor_detection=0,general_deferral=0,full_sc_task=0),sha256=sha(p),production_training_allowed=False,online_allowed=False,formal_sc=False);(a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary);return summary
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for n in ('sumo','actuated','finite','curve','lidar','output'):p.add_argument('--'+n,type=Path,required=True)
 run(p.parse_args())
