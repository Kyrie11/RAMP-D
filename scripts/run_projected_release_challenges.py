#!/usr/bin/env python3
"""Small model-conditional late/early release challenge on bound projected specs.
Do not treat old real futures as intervention labels or certify road legality.
"""
import argparse,json,sys,copy
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.incident_response import paired,audit_pair
from rampd_core.datasets.sampled_label_contract import first_sample_support
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.resource_evidence import sample_occupied
from rampd_core.learning.supervision_objectives import exogenous_invariance_term
import torch

def run(source,out):
    out.mkdir(parents=True,exist_ok=False);stats=Counter();rows=[];cases=[]
    for l in source.open():
        p=json.loads(l)
        if not audit_pair(p)['ok']:raise ValueError('parent trace audit')
        sp=p['spec'];L=sp['lane']['centerline_length_m'];low=[v for v in sp['vehicles'] if v['id']!=sp['ego_id'] and v['v']<.3 and v['s']+v['length']/2+8.3<L]
        if not low:continue
        actor=min(low,key=lambda v:(v['s'],v['id']));aid=actor['id']
        for off in ('1.2','4.5'):
            spec=copy.deepcopy(sp);start=actor['s']+actor['length']/2+.3;spec['closure'].update(start=start,end=start+8,generation='0',issue='0',publication='0',planned_on='.2',planned_off=off,effective_on='.2',effective_off=off);spec['closure_lane_ids']=[x['lane_id'] for x in spec['lane'].get('route_segments',[dict(lane_id=spec['lane']['lane_id'],start_m=0,end_m=L)]) if x['end_m']>=start and x['start_m']<=start+8]
            spec['receipts']={v['id']:('0' if v['id']==aid else None) for v in spec['vehicles']};spec['all_current_receipts']={i:spec['receipts'].get(i) for i in spec.get('all_current_receipts',spec['receipts'])};spec.pop('recipient_model',None);spec.update(recipient_policy='fixed_challenge',clock_profile='release_'+off,observation_model=dict(physical_on='.2',physical_off=off,range_m=25),reaction_delay_s='.3',parent_spec_sha256=p['spec_sha256'],challenge_target=aid)
            q=paired(spec,steps=45);ar=audit_pair(q)
            if not ar['ok']:raise ValueError(ar['errors'])
            stats['runs']+=len(q['runs']);stats['pairs']+=1
            for n in ('A','B','NO_EVENT'):
                r=q['runs'][n];frames=r['frames'];vals=[None]*30
                for k,f in enumerate(frames[1:31]):vals[k]=f['state'][aid][0]-actor['s']>=.5
                label=first_sample_support(vals);kind='START_OBSERVED' if any(v is True for v in vals) else 'COMPLETE_NO_START' if all(v is False for v in vals) else 'RIGHT_CENSORED_OR_UNKNOWN';stats[kind]+=1;stats['violation_rows']+=len(r['violations'])
                rows.append(dict(parent_family=spec['family_id'],parent_spec_sha256=p['spec_sha256'],spec_sha256=q['spec_sha256'],run=n,actor=aid,off=off,kind=kind,first_sampled_progress_support=label,source_scope='PROJECTED_LONGITUDINAL_MODEL_ONLY',formal_sc=False))
            for f,g in zip(q['runs']['A']['frames'],q['runs']['B']['frames']):
                if f['rule_active']!=g['rule_active'] or any(f['public'][i]['received']!=g['public'][i]['received'] for i in f['public']):raise ValueError('exogenous paired clock')
                stats['exogenous_frame_pairs']+=1;stats['endogenous_local_view_differences']+=sum(f['public'][i].get('local_blocked')!=g['public'][i].get('local_blocked') for i in f['public'])
            cases.append(q)
    if not cases:raise ValueError('no initially low-speed challenge candidates')
    # For the declared exact external effectivity schedule, independently
    # construct first-change marks under both interventions on a 0.1s grid.
    H=45;labels=[]
    for q in cases:
        c=q['spec']['closure'];on=Q(c['effective_on']);off=Q(c['effective_off']);mark=next((j for j in range(1,H+1) if on<=Q(j,10)<off),0);labels.append(mark)
    lp=torch.full((len(labels),H+1),-torch.inf);lp[torch.arange(len(labels)),torch.tensor(labels)]=0;lp.requires_grad_();term=exogenous_invariance_term(lp,lp.clone(),torch.ones(len(labels),dtype=torch.bool));term.value.backward();assert term.value.item()==0 and torch.isfinite(lp.grad).all()
    report=dict(stats,source_sha256=file_sha(source),families=len({q['spec']['family_id'] for q in cases}),exogenous_invariance_denominator=term.denominator,exogenous_invariance_loss=float(term.value.detach()),scope='DECLARED_MODEL_CLOCK_AND_PROGRESS_CHALLENGE_ONLY',real_world_training_allowed=False,formal_sc=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2));(out/'source_pairs.jsonl').write_text(''.join(json.dumps(q,allow_nan=False)+'\n' for q in cases));(out/'labels.jsonl').write_text(''.join(json.dumps(q,allow_nan=False)+'\n' for q in rows));print(report)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    # Compare the same initial actor under short / long closure and no event.
    first=cases[0]['spec']['family_id'];selected=[q for q in cases if q['spec']['family_id']==first];fig,ax=plt.subplots(figsize=(8,4));
    for q in selected:
        aid=q['spec']['challenge_target'];r=q['runs']['A'];t=[float(Q(f['t'])) for f in r['frames']];s=[f['state'][aid][0]-r['frames'][0]['state'][aid][0] for f in r['frames']];ax.plot(t,s,label='Closure until '+q['spec']['closure']['effective_off']+' s');
    q=selected[0];r=q['runs']['NO_EVENT'];aid=q['spec']['challenge_target'];ax.plot([float(Q(f['t'])) for f in r['frames']],[f['state'][aid][0]-r['frames'][0]['state'][aid][0] for f in r['frames']],ls='--',label='No event');ax.axhline(.5,color='gray',ls=':',label='0.5 m sampled progress threshold');ax.set(xlabel='Time (s)',ylabel='Projected progress (m)',title='Declared release response on one source-initialized route');ax.legend();fig.tight_layout();fig.savefig(out/'release_response.png',dpi=150);plt.close(fig)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.source,a.output)
