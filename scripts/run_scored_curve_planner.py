#!/usr/bin/env python3
"""Actual candidate scores -> finite coverage/refinement -> full replay -> execution.
Restricted curve task only; no general candidate generation or fallback proof.
"""
import argparse,json,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parents[1]/'python')]
import torch
from train_curve_task_heads import TaskHeads
from rampd_core.planning_coverage import curved_rows,minimum_cover,select_verified
from rampd_core.datasets.factual_dataset import file_sha
from replay_curved_execution import run as execute

def run(certpath,task_dir,out):
    out.mkdir(parents=True,exist_ok=False);certs=json.loads(certpath.read_text());t=json.loads((task_dir/'summary.json').read_text());assert t['certificate_sha256']==file_sha(certpath) and t['label_sha256']==file_sha(task_dir/'labels.jsonl') and t['scope']=='SCOPED_CURVED_FIXED_CANDIDATE_TASK_SCORES_NOT_GENERAL_SC'
    model=TaskHeads();model.load_state_dict(torch.load(task_dir/'weights.pt',weights_only=True,map_location='cpu'));model.eval();reports={}
    for receipt in (1,2):
        rows,policies,proof=curved_rows(certs,receipt,copies=4);keys=list(policies);xs=[]
        for p in policies.values():
            a,b=(p['upper'],p['lower']) if receipt==1 else (p['SILENCE'],p['SILENCE']);xs.append([1.13/2,receipt/4,4/5,float(a=='upper'),float(b=='upper'),.25/4,.375/4,1/4,3/4])
        with torch.no_grad():v,m,d=model(torch.tensor(xs));scores=v.tolist()
        priority=sorted(keys,key=lambda p:-scores[keys.index(p)]);world_order=['upper',*[w for w in rows if w.startswith('upper_copy')],'lower'];cover=minimum_cover(rows,world_order);result=select_verified(rows,world_order,priority)
        if receipt==1:
            if result['status']!='VERIFIED_FINITE_CANDIDATE_POLICY' or policies[result['policy']]!={'upper':'upper','lower':'lower'} or proof['status']!='VERIFIED_RESTRICTED_CURVED_CONDITIONAL_POLICY':raise ValueError('no full independently verified policy')
            ex=execute(certs,out/'execution');assert all(e['accepted'] for e in ex['episodes']);completed=len(ex['episodes'])
        else:
            if result['policy'] is not None:raise ValueError('late information control must not be authorized')
            completed=0
        reports[str(receipt)]=dict(scores=dict(zip(keys,scores)),priority=priority,coverage=cover['selected'],full_support=cover['full_support'],selection=result,executed_episodes=completed,native_status=proof['status'])
    result=dict(scope='SCORED_FINITE_CURVED_POLICY_SEARCH_AND_EXECUTION_NOT_GENERAL_ONLINE_PLANNER',certificate_sha256=file_sha(certpath),weights_sha256=file_sha(task_dir/'weights.pt'),reports=reports,formal_sc=False,real_simulator=False,full_joint_training_allowed=False);(out/'summary.json').write_text(json.dumps(result,indent=2));print(result);return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--certificates',type=Path,required=True);p.add_argument('--task-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.certificates,a.task_dir,a.output)
