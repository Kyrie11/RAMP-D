#!/usr/bin/env python3
"""Reuse the existing exact rational rest-WAIT/GO continuous teacher.
Latest GO-start only: fixed 8s maneuver and hard deadline, not irreversible
branch-specific D_defer. No claimed negative if proof search fails.
"""
import argparse,json,sys
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.continuous_corridor_reference import CorridorWorld,solve,verify
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha

def run(out):
    out=Path(out);rows=[];counts=Counter()
    configs=[('5/2','11/2',3,6,0,2,16),('2','4',3,5,1,2,15),('3','6',4,7,0,3,18),('3','5',4,6,1,2,12),('5/2','9/2',3,6,0,1,14),('7/2','13/2',4,8,1,3,19)]
    for j,(a,b,c,d,e,f,deadline) in enumerate(configs):
        worlds=[CorridorWorld('early',a,c,e),CorridorWorld('late',b,d,f)];policy=solve(worlds,deadline);upper=Q(deadline)-8
        # Necessary upper bound for this exact duration, independent of the
        # verifier's ability to certify the path. Test the endpoint itself.
        at_bound={w.name:verify(w,upper,deadline,substep=Q(1,8)) for w in worlds};attained=all(v['ok'] for v in at_bound.values())
        lower=upper if attained else None
        if lower is None and policy['status']=='VERIFIED_RESTRICTED_CONTINUOUS_POLICY':lower=min(Q(v['arrival'])-8 for v in policy['replay'].values())
        split='training' if j<4 else 'validation';row=dict(family='restricted_corridor_v7_'+str(j),split=split,worlds=[{k:str(v) for k,v in w.__dict__.items()} for w in worlds],deadline_s=str(deadline),maneuver_duration_s='8',latest_common_go_start_lower_s=None if lower is None else str(lower),latest_common_go_start_upper_s=str(upper),upper_attained_by_common_go=attained,at_upper=at_bound,policy=policy,viability_positive=True if attained or policy['status']=='VERIFIED_RESTRICTED_CONTINUOUS_POLICY' else None,general_deferral=None,scope='EXACT_RATIONAL_RESTRICTED_REST_WAIT_FIXED_GO_NOT_NATIVE_OR_IRREVERSIBLE_BRANCH_DEFERRAL',training_allowed=False,online_allowed=False,formal_sc=False)
        # If the contingent strategy uses different start times, its minimum
        # is not a common scheduled GO witness. Keep the lower bound only for
        # a verified common GO time. The contingent policy remains positive.
        if not attained:
            row['latest_common_go_start_lower_s']=None
            if policy['status']=='VERIFIED_RESTRICTED_CONTINUOUS_POLICY':
                starts={Q(v['arrival'])-8 for v in policy['replay'].values()}
                if len(starts)==1 and all(verify(w,next(iter(starts)),deadline,substep=Q(1,8))['ok'] for w in worlds):row['latest_common_go_start_lower_s']=str(next(iter(starts)))
        row['digest']=canonical_digest(row);rows.append(row);counts[split+':families']+=1;counts[split+':positive']+=row['viability_positive'] is True;counts[split+':exact_latest_common_go_start']+=attained
    out.mkdir(parents=True,exist_ok=False);p=out/'rows.jsonl';p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows));s=dict(scope='RESTRICTED_CONTINUOUS_GO_START_BOUNDS',counts=dict(counts),rows=len(rows),general_deferral_labels=0,files={p.name:file_sha(p)},training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(s,indent=2));return s
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(json.dumps(run(a.output),indent=2))
