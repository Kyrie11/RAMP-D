#!/usr/bin/env python3
"""Fixed administrative truncations of existing heldout episodes; not new samples.
The event time is not used to select the truncation horizon. Natural censoring
or nonresponse are NOT established by this experiment.
"""
import argparse,json,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.conditional_rea_response import ConditionalREAResponse,features
from rampd_core.learning.response_hazard import support_nll


def run(labels,fit,out):
    s=json.loads((labels/'summary.json').read_text());f=json.loads((fit/'summary.json').read_text());p=labels/'episodes.jsonl'
    if s['files']['episodes.jsonl']!=file_sha(p) or f['source_label_summary_sha256']!=file_sha(labels/'summary.json') or f['weights_sha256']!=file_sha(fit/'weights.pt'):raise ValueError('censor view source binding')
    ck=torch.load(fit/'weights.pt',map_location='cpu',weights_only=True);m=ConditionalREAResponse();m.load_state_dict(ck['state']);m.eval();table=ck['empirical'];stats={}
    for H in (1,2,4,8):
        count=events=censored=competing=0;loss={k:0. for k in ('neural','profile_age')}
        for line in p.open():
            e=json.loads(line);d=e.pop('digest')
            if canonical_digest(e)!=d:raise ValueError('episode identity')
            if e['split']!='validation':continue
            n=min(H,e['observed_risk_steps']);hit=e['first_move_tick'] is not None and e['observed_risk_steps']<=H
            # A risk episode interrupted before H ends early, with no invented future labels.
            if hit:events+=1
            elif e['termination']=='ELIGIBILITY_INTERRUPTED' and e['observed_risk_steps']<=H:competing+=1
            else:censored+=1
            x=features(e['at_risk_features'][:n],e['actor_index'],e['profile_hypothesis']);y=torch.zeros(1,n+1,dtype=torch.bool);y[0,n if hit else 0]=True
            with torch.no_grad():
                logits=m(x)[None];age=(x[:,0]*10).round().long();q=table[e['profile_hypothesis']+1,e['actor_index'],age];emp=torch.logit(q)[None]
                for k,z in [('neural',logits),('profile_age',emp)]:loss[k]+=float(support_nll(z,y)[0])
            count+=1
        stats[str(H)]=dict(episodes=count,observed_event=events,administrative_or_end_censored=censored,eligibility_interrupted=competing,episode_mean_NLL={k:v/count for k,v in loss.items()})
    result=dict(scope='ADMINISTRATIVE_VIEWS_OF_EXISTING_VALIDATION_NOT_NEW_DATA_OR_NATURAL_CENSORING',stats=stats,source_sha256=file_sha(p),weights_sha256=f['weights_sha256'],training_allowed=False,formal_sc=False)
    with out.open('x') as h:json.dump(result,h,indent=2,allow_nan=False)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--labels',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);print(run(a.labels,a.fit,a.output))
