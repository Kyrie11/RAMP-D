#!/usr/bin/env python3
"""Fresh restricted continuous candidate family, genuine Native oracle checks.
No learned physical support. Candidate selection uses nominal endpoint geometry,
not verifier results. The two independently declared obstacle families retain
all support, including unproposed worlds. Review-only planning evidence.
"""
import argparse,copy,hashlib,itertools,json,math,sys,time,statistics
from fractions import Fraction as Q
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.curved_branch_reference import INITIAL,PREFIX,WORLDS,generate,verify_path,digest
from rampd_core.planning_coverage import lazy_verified
from rampd_core.curved_tail_reference import box


def family():
    # Enumerated finite controls; no claim of global continuous optimality.
    return {f'{x:+.2f}':[(0.,x),(0.,-x),(0.,0.)] for x in (0.,.06,-.06,.08,-.08)}


def nominal_endpoint(controls):
    # Independent nominal Euler midpoint quadrature, a ranking heuristic only.
    px=py=psi=delta=0.;v=2.;dt=1/128
    for jerk,steer in [PREFIX]+controls:
        assert jerk==0
        for _ in range(128):
            mid=delta+steer*dt/2;dpsi=v/2.8*math.tan(mid)*dt;px+=v*math.cos(psi+dpsi/2)*dt;py+=v*math.sin(psi+dpsi/2)*dt;psi+=dpsi;delta+=steer*dt
    return px,py,psi


def scenarios(n):
    for i in range(n):
        # Paired variants share obstacle family; neither seed nor observation
        # order is a training/validation split. Bounds are declared, not learned.
        worlds=copy.deepcopy(WORLDS);j=i//2;receipt=1+i%2
        dy=(-.10,0.,.10,.20)[j%4];dx=(0.,.10,-.10)[j%3]
        for name,w in worlds.items():
            x,y=w['obstacle'];sgn=1 if name=='lower' else -1
            w['obstacle']=[[x[0]+dx,x[1]+dx],[y[0]+sgn*dy,y[1]+sgn*dy]]
            if j%2:w['obstacle_velocity']=[[.01,.03],[-.01,.01]]
        yield f'curve_family_{j}',receipt,worlds


def run(a):
    if not 2<=a.tasks<=32:raise ValueError('bounded task count')
    a.output.mkdir(parents=True,exist_ok=False);tails=family();t0=time.perf_counter();prefix=generate(INITIAL,[PREFIX]);end=prefix[-1]['endpoint'];certs={k:generate(end,v) for k,v in tails.items()};cert_file=a.output/'certificates.json';cert_file.write_text(json.dumps(dict(prefix=prefix,tails=certs),allow_nan=False));generation_s=time.perf_counter()-t0
    episodes=[];evidence=[];teacher=[];nominal={k:nominal_endpoint(v) for k,v in tails.items()};all_times=[]
    for fam,receipt,worlds in scenarios(a.tasks):
        ids=tuple(worlds);public_keys=ids if receipt==1 else ('SILENCE',);policies={','.join(f'{k}={v}' for k,v in zip(public_keys,seq)):dict(zip(public_keys,seq)) for seq in itertools.product(tails,repeat=len(public_keys))}
        def tail_for(w,p):return policies[p][w if receipt==1 else 'SILENCE']
        def new_oracle():
            pre={};cache={};n={'prefix_calls':0,'tail_calls':0}
            def cell(w,p):
                k=tail_for(w,p);key=w,k
                if key not in cache:
                    if w not in pre:pre[w]=verify_path(INITIAL,prefix,[PREFIX],w,world_override=worlds[w]);n['prefix_calls']+=1
                    r=verify_path(end,certs[k],tails[k],w,Q(1),True,world_override=worlds[w]);n['tail_calls']+=1;pr=pre[w]
                    verdict='PASS' if pr['ok'] and r['ok'] else 'FAIL' if pr['endpoint_collision_proved'] or r['endpoint_collision_proved'] else 'UNKNOWN'
                    slabs=pr['rows']+r['rows'];cache[key]=dict(verdict=verdict,margins=dict(road=min(s['road_lower'] for s in slabs),collision=min(s['collision_lower'] for s in slabs),friction=1-max(s['friction_upper'] for s in slabs)) if verdict=='PASS' else None,completion=4 if verdict=='PASS' else None,scope='DECLARED_FIXED_PREFIX_CONTINUOUS_TUBE_CELL',prefix_digest=digest(pr),tail_digest=digest(r))
                return cache[key]
            return cell,n,cache
        # Separate full reference uses actual Native computations, not scores.
        cell,n,cache=new_oracle();ts=time.perf_counter();table={p:{w:cell(w,p) for w in ids} for p in policies};full_time=time.perf_counter()-ts
        status='VERIFIED_FINITE_CANDIDATE_POLICY' if any(all(c['verdict']=='PASS' for c in t.values()) for t in table.values()) else 'INFEASIBLE_FINITE' if all(any(c['verdict']=='FAIL' for c in t.values()) for t in table.values()) else 'UNKNOWN'
        def proxy(w,p):
            x,y,heading=nominal[tail_for(w,p)];ob=worlds[w]['obstacle'];# nominal directional clearance at endpoint, not a swept bound
            corner=(x+3*math.cos(heading)-(1 if w=='lower' else -1)*math.sin(heading),y+3*math.sin(heading)+(1 if w=='lower' else -1)*math.cos(heading))
            return max(max(lo-c,c-hi) for c,(lo,hi) in zip(corner,ob))
        fixed=list(policies);ranked=sorted(policies,key=lambda p:(-min(proxy(w,p) for w in ids),p));variants={}
        for kind,order in [('fixed',fixed),('proxy',ranked),('reverse_proxy',list(reversed(ranked)))]:
            verify,counts,used=new_oracle();ts=time.perf_counter();r=lazy_verified(ids,order,verify);elapsed=time.perf_counter()-ts
            if r['status']!=status:raise AssertionError('lazy/full mismatch')
            if r['policy'] and not all(table[r['policy']][w]['verdict']=='PASS' for w in ids):raise AssertionError('incorrect authorization')
            variants[kind]=dict(result=r,native_checks=counts,elapsed_s=elapsed)
        # Explicit public-information execution replay only for verified policy.
        ex=[];p=variants['proxy']['result']['policy']
        if p:
            from replay_curved_execution import plant
            for w in ids:
                x=[0.,0.,0.,2.,0.,0.];x,points=plant(x,PREFIX,(0.,0.),prefix[0]);assert box(end).contains(x)
                observation=w if receipt==1 else 'SILENCE';k=policies[p][observation];knots=len(points)
                for u,z in zip(tails[k],certs[k]):
                    x,points=plant(x,u,(0.,0.),z);assert box(z['endpoint']).contains(x);knots+=len(points)
                ex.append(dict(world=w,observation_at_decision=observation,tail=k,endpoint=x,sample_knots=knots,accepted=True))
        # Aggregate only verified primitive cells. Candidate FAIL is not a
        # task-level negative unless ALL complete finite policies have a witness.
        for pid,cells in table.items():
            vs={c['verdict'] for c in cells.values()};verdict='FAIL' if 'FAIL' in vs else 'UNKNOWN' if 'UNKNOWN' in vs else 'PASS'
            teacher.append(dict(family=fam,receipt=receipt,policy_id=pid,public_policy=policies[pid],worlds=list(ids),candidate_verdict=verdict,candidate_viability=1 if verdict=='PASS' else 0 if verdict=='FAIL' else None,task_viability=1 if status=='VERIFIED_FINITE_CANDIDATE_POLICY' else 0 if status=='INFEASIBLE_FINITE' else None,margin_component_lower={k:min(c['margins'][k] for c in cells.values()) for k in ('road','collision','friction')} if verdict=='PASS' else None,completion_upper=4 if verdict=='PASS' else None,observation_clock=receipt,general_deferral=None,blocking_worlds=[w for w,c in cells.items() if c['verdict']=='FAIL'],unknown_worlds=[w for w,c in cells.items() if c['verdict']=='UNKNOWN'],certificate_sha256=hashlib.sha256(cert_file.read_bytes()).hexdigest(),scope='FIXED_PREFIX_COMPLETE_FINITE_TAIL_CLASS',training_allowed=False,formal_sc=False))
        # Same independent evidence serves candidate V/M/D and SC feedback.
        # No general deferral or global margin labels are fabricated.
        for (w,k),v in cache.items():evidence.append(dict(family=fam,receipt=receipt,world=w,tail=k,world_definition=worlds[w],certificate_sha256=hashlib.sha256(cert_file.read_bytes()).hexdigest(),**v,training_allowed=False,formal_sc=False))
        episodes.append(dict(family=fam,receipt=receipt,worlds=worlds,full_status=status,full_native_checks=n,full_elapsed_s=full_time,policies=policies,variants=variants,execution=ex,scope='DECLARED_FIXED_PREFIX_FINITE_TAILS'))
    rows=a.output/'rows.jsonl';rows.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in episodes));labels=a.output/'candidate_evidence.jsonl';labels.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in evidence));tf=a.output/'policy_evidence.jsonl';tf.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in teacher));out=dict(policy_evidence_rows=len(teacher),policy_evidence_sha256=hashlib.sha256(tf.read_bytes()).hexdigest(),scope='FRESH_NATIVE_FINITE_CURVE_SEARCH_NOT_LEARNED_REA_OR_GENERAL_SC',tasks=len(episodes),family_count=len({r['family'] for r in episodes}),native_certificate_generation_s=generation_s,status_counts={s:sum(r['full_status']==s for r in episodes) for s in ('VERIFIED_FINITE_CANDIDATE_POLICY','INFEASIBLE_FINITE','UNKNOWN')},variants={k:dict(agreement=len(episodes),mean_policy_cell_calls=statistics.mean(r['variants'][k]['result']['checks'] for r in episodes),mean_native_tail_checks=statistics.mean(r['variants'][k]['native_checks']['tail_calls'] for r in episodes),mean_elapsed_s=statistics.mean(r['variants'][k]['elapsed_s'] for r in episodes)) for k in ('fixed','proxy','reverse_proxy')},mean_full_native_tail_checks=statistics.mean(r['full_native_checks']['tail_calls'] for r in episodes),sampled_execution_episodes=sum(len(r['execution']) for r in episodes),candidate_evidence_rows=len(evidence),rows_sha256=hashlib.sha256(rows.read_bytes()).hexdigest(),labels_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),certificate_sha256=hashlib.sha256(cert_file.read_bytes()).hexdigest(),formal_sc=False,training_allowed=False,online_allowed=False,general_deferral_labels=0)
    (a.output/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out,indent=2));return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tasks',type=int,default=8);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
