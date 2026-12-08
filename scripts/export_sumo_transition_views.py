#!/usr/bin/env python3
"""Materialize observable paired motion transitions, not a legal eligibility label.
Use raw replay-bound receipts for new runs; historical receipts remain review-only.
"""
import argparse,json,sys,math
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from audit_sumo_transition_pilot import load
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.response_episode_views import risk_windows


def pair_view(r,report,arms,split):
    dt=r['dt'];L=r['vehicle_length_m'];mg=report['min_gap_m'];a,b=arms.values();H=len(a)-1
    if not math.isfinite(mg) or mg<0 or H<1:raise ValueError('gap/time contract')
    result={};counts=Counter()
    for name,z in arms.items():
        if np.max(np.abs(np.diff(z[:,:,0],axis=0)-dt*z[1:,:,1]))>1e-7:raise ValueError('not semiimplicit logged transition')
        gap=z[:-1,:-1,0]-z[:-1,1:,0]-L;v=z[:-1,1:,1];vn=z[1:,1:,1];low=v<.3;cross=vn>=.3
        occ=np.array([r['arms'][name]['sampled_occupancy'][i] for i in ('ego','B','C')],bool).T
        entry=~occ[:-1]&occ[1:];exit=occ[:-1]&~occ[1:]
        windows={i:risk_windows([k*dt for k in range(H+1)],low[:,j].tolist(),cross[:,j].tolist(),previous_condition=None) for j,i in enumerate(('B','C'))}
        # A low-speed episode is an observed motion-phase interval, NOT a rule
        # qualification or reaction delay. Do not infer pre-anchor onset.
        for w in windows.values():
            for e in w:counts[e['termination']]+=1
        counts.update(intervals=2*H,up=int((low&cross).sum()),down=int((~low&~cross).sum()),entry=int(entry[:,1:].sum()),exit=int(exit[:,1:].sum()))
        result[name]=dict(state_center_m_speed_mps=z.tolist(),gap_m=gap.tolist(),speed_delta_mps=(vn-v).tolist(),sampled_acceleration_mps2=((vn-v)/dt).tolist(),low_speed_phase_windows=windows,occupancy=occ.tolist(),sampled_entry=entry.tolist(),sampled_exit=exit.tolist())
    return dict(schema='rampd.sumo_transition_views.v1',split=split,seed=r['seed'],source_pair_digest=r['digest'],source_hashes=r['source_hashes'],dt_s=dt,actor_ids=['ego','B','C'],vehicle_length_m=L,min_gap_m=mg,min_gap_bound_in_pair=r.get('min_gap_m')==mg,intervention=r['intervention'],history=r['history'],region=r['region'],arms=result,paired_non_ego_position_delta_m=(b[:,1:,0]-a[:,1:,0]).tolist(),paired_non_ego_speed_delta_mps=(b[:,1:,1]-a[:,1:,1]).tolist(),scope='DECLARED_STRAIGHT_LANE_OBSERVED_MOTION_PHASE_NOT_ELIGIBILITY',available=['joint','occupancy','causal'],unavailable=['event','observation','viability','margin','deadline','legal_eligibility','awareness'],training_allowed=False,online_allowed=False,formal_sc=False),dict(counts)


def run(train,dev,out):
    tr,va=load(train),load(dev);ts={r['seed'] for r,_,_ in tr};vs={r['seed'] for r,_,_ in va}
    if not tr or not va or ts&vs or len({r['digest'] for r,_,_ in tr+va})!=len(tr+va):raise ValueError('split overlap or empty split')
    rows=[];counts={};
    for split,source in [('training',tr),('validation',va)]:
        c=Counter()
        for r,p,a in source:
            z,n=pair_view(r,p,a,split);rows.append(z);c.update(n)
        counts[split]=dict(c)
    out.mkdir(parents=True,exist_ok=False);f=out/'pairs.jsonl';f.write_text(''.join(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n' for r in rows));report=dict(scope='OBSERVABLE_TRANSITION_VIEWS_REVIEW_ONLY',pairs=len(rows),train_seeds=sorted(ts),dev_seeds=sorted(vs),counts=counts,source_receipt_hashes={s:file_sha(Path(d)/'pair_evidence.jsonl') for s,d in [('training',train),('validation',dev)]},source_summary_hashes={s:file_sha(Path(d)/'summary.json') for s,d in [('training',train),('validation',dev)]},labels_sha256=file_sha(f),eligibility_labels=0,training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--dev',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.train,a.dev,a.output))
