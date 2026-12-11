#!/usr/bin/env python3
"""Fresh continuous path bank and complete declared finite policy table.
Deferral of branch-specific CONTROL choice only; no general decision theorem.
"""
import argparse,copy,itertools,json,sys
from pathlib import Path
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest


def common_prefix_cells(observations,paths,verdicts):
    """Exhaustive finite policy compatibility, independent of native math.
    Unknown paths may be witnesses of POSSIBILITY, never certified positives.
    Controls before time d are constrained identical across ALL declared worlds.
    """
    worlds=tuple(observations);paths=tuple(tuple(tuple(u) for u in p) for p in paths);cells=[]
    if not worlds or not paths:raise ValueError("empty finite table")
    H=len(paths[0])
    if not H or len(set(paths))!=len(paths) or any(len(u)!=2 for p in paths for u in p):raise ValueError("path identity")
    if not worlds or not paths or any(len(p)!=H for p in paths) or any(len(v)!=H for v in observations.values()) or set(verdicts)!={(w,i) for w in worlds for i in range(len(paths))} or not set(verdicts.values())<={'PASS','FAIL','UNKNOWN'}:raise ValueError('finite table')
    if len(worlds)>4 or len(paths)>16:raise ValueError('bounded exact enumeration')
    allowed=[i for i in range(len(paths))];candidates=[]
    for seq in itertools.product(allowed,repeat=len(worlds)):
        statuses=[verdicts[w,i] for w,i in zip(worlds,seq)]
        if 'FAIL' in statuses:continue
        ps=[paths[i] for i in seq];ok=True
        for k in range(H):
            hist={}
            for w,p in zip(worlds,ps):
                key=tuple(observations[w][:k]);u=p[k]
                if hist.setdefault(key,u)!=u:ok=False;break
            if not ok:break
        if not ok:continue
        d=next((k for k in range(H) if any(p[k]!=ps[0][k] for p in ps)),H)
        candidates.append((d,'PASS' if all(v=='PASS' for v in statuses) else 'UNKNOWN',seq))
    for d in range(H+1):
        possible=[x for x in candidates if x[0]>=d];verified=next((x for x in possible if x[1]=='PASS'),None)
        cells.append(dict(time_s=d,verdict='PASS' if verified else 'UNKNOWN' if possible else 'FAIL',witness=None if verified is None else dict(zip(worlds,verified[2]))))
    return cells


def roster():
    from probe_multistage_velocity_planner import task_and_bank
    # Vary independent jerk trajectories and resource windows, not only tube
    # constraints. The split and all candidates are declared before proof.
    for j,(amp,open1,close2) in enumerate(((.35,'1','6'),(.55,'5/4','11/2'),(.75,'3/2','6'),(.85,'7/4','5'),(.45,'9/8','21/4'),(.65,'11/8','23/4'))):
        task,_=task_and_bank();task['goal'][0]=[8.0,12.3];task['goal'][3]=[1.7,2.3]
        for w,z in task['worlds'].items():
            z['resource_windows'][0]['open']=open1;z['resource_windows'][1]['close']=close2 if int(w)>=2 else '6'
            # A complete declared obstacle at a safe lateral clearance in
            # some cases; laterally moving in others, not a real trajectory.
            y=2.0+.12*j
            z['obstacles']=[dict(obstacle=[[8.8,9.4],[y,y+.8]],motion_segments=[dict(start='0',end='6',velocity=[[0.,0.],[.15 if int(w)<2 else .3,.15 if int(w)<2 else .3]])])]
        def p(x):return tuple((float(v),0.) for v in x)
        paths=[p(x) for x in ([0]*6,[-amp,amp,0,amp,-amp,0],[-amp,amp,amp,-amp,0,0],[-amp,amp,0,0,amp,-amp],[0,-amp,amp,amp,-amp,0],[0,0,-amp,amp,amp,-amp],[-amp,amp,0,0,0,0],[amp,-amp,-amp,amp,0,0])]
        # Two curved alternatives with zero terminal steering; the actual
        # Native verifier, not the control names, determines feasibility.
        paths += [((0.,0.),(0.,0.),(0.,sign*.04),(0.,-sign*.08),(0.,sign*.04),(0.,0.)) for sign in (-1,1)]
        yield dict(family=f'prefix_v6_{j}',split='training' if j<4 else 'validation',task=task,paths=paths)


def run(out):
    from rampd_core.curved_branch_reference import INITIAL,generate
    from rampd_core.multistage_resource_planner import verify_candidate,check_public,validate_task
    from rampd_core.certificate import replay_certificate
    out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/'certificates').mkdir();counts=Counter();rows=out/'rows.jsonl';specs=list(roster());(out/'roster.json').write_text(json.dumps(specs,indent=2));refs={};verified_certs={}
    def checked_replay(c):
        key=canonical_digest(c)
        if key not in verified_certs:verified_certs[key]=replay_certificate(c).ok
        return verified_certs[key]
    with rows.open('x') as f:
        for item in specs:
            task=item['task'];paths=item['paths'];validate_task(task);worlds=tuple(task['worlds']);table={};evidence=[];certs={}
            for i,p in enumerate(paths):
                k=canonical_digest(dict(initial=INITIAL,path=p,max_step_s=.0078125))
                if k not in refs:
                    try:
                        z=generate(INITIAL,p,max_step_s=.0078125)
                    except ValueError as e:
                        if not str(e).startswith('Native UNKNOWN:'):raise
                        refs[k]=dict(status='UNKNOWN',reason=str(e))
                    else:
                        fn=out/'certificates'/(k+'.json');fn.write_text(json.dumps(z,allow_nan=False));refs[k]=dict(status='GENERATED',file=str(fn.relative_to(out)),sha256=file_sha(fn))
                ref=refs[k];certs[i]=ref
                z=json.loads((out/ref['file']).read_text()) if ref['status']=='GENERATED' else None
                for w in worlds:
                    result=verify_candidate(task,INITIAL,p,z,w,replay=checked_replay) if z is not None else None
                    status='UNKNOWN' if result is None else result['status'];table[w,i]=status;counts[item['split']+':cells:'+status]+=1
                    evidence.append(dict(world=w,path_index=i,certificate=ref,status=status,margin_components=result['margin_components'] if status=='PASS' else None,constraint_evidence=None if result is None else result['constraint_evidence'],possible_resource_intervals=None if result is None else result['possible_resource_intervals'],proof_digest=None if result is None else canonical_digest(result)))
            cells=common_prefix_cells({w:task['worlds'][w]['observations'] for w in worlds},paths,table)
            # Independently check each witness against the original public
            # control verifier, and against complete path-cell verdicts.
            for c in cells:
                if c['witness'] is not None:
                    pol={w:paths[i] for w,i in c['witness'].items()};check_public(task,worlds,pol,0)
                    assert all(table[w,i]=='PASS' for w,i in c['witness'].items()) and len({p[:c['time_s']] for p in pol.values()})==1
                counts[item['split']+':prefix_cells:'+c['verdict']]+=1
            good=[c['time_s'] for c in cells if c['verdict']=='PASS'];possible=[c['time_s'] for c in cells if c['verdict']!='FAIL']
            row=dict(**item,initial=INITIAL,evidence=evidence,common_control_prefix_cells=cells,restricted_bank_viability=1 if good else -1 if possible else 0,declared_task_viability_positive=1 if good else None,common_control_prefix_lower_s=max(good) if good else None,common_control_prefix_upper_in_bank_s=max(possible) if possible else None,general_deferral=None,scope='COMPLETE_FINITE_BANK_CONTINUOUS_TUBES_NOT_GENERAL_IRREVERSIBLE_DECISION_DEFERRAL',training_allowed=False,online_allowed=False,formal_sc=False);row['digest']=canonical_digest(row);f.write(json.dumps(row,allow_nan=False)+'\n');counts[item['split']+':families']+=1;counts[item['split']+':positive_families']+=bool(good)
    result=dict(scope='NATIVE_FULL_FINITE_BANK_PROOFS_REUSED_FOR_VIABILITY_MARGIN_AND_CONTROL_PREFIX',families=len(specs),counts=dict(counts),certificates=refs,files={p.name:file_sha(p) for p in (rows,out/'roster.json')},general_deferral_labels=0,training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.output),indent=2))
