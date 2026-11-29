#!/usr/bin/env python3
"""Finite exact hypothesis filter evaluation; no learned or real-world claim."""
import argparse,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.protocol_belief import PrefixBelief,declared_hypotheses
from rampd_core.datasets.public_protocol_reference import public_frame
from rampd_core.datasets.shared_resource_scenario import ROSTER,audit
from rampd_core.datasets.shared_resource_labels import SIGNAL

def run(output):
    totals={k:0 for k in ('windows','ambiguous_event','ambiguous_awareness','support_sum','singleton','discordant','discordant_correct','event_nll','obs_nll','aware_brier','discordant_brier','ego_brier')};runs=0;examples=[]
    for seed in (0,4,8):
      for wait in (0,12):
        ensemble=declared_hypotheses(seed,ego_wait_ticks=wait)
        assert all(audit(r)['ok'] for r in ensemble);runs+=len(ensemble)
        for actual,r in enumerate(ensemble):
          belief=PrefixBelief(ensemble);f=r['frames'];H=8
          for k in range(len(f)-H):
            belief.update(public_frame(f[k]));p=belief.predict(H);assert actual in p['support'];totals['windows']+=1;totals['support_sum']+=len(p['support']);totals['singleton']+=len(p['support'])==1
            sig=f[k]['public']['e']['signal'];e=next((j for j in range(1,H+1) if f[k+j]['controller']['command']!=f[k+j-1]['controller']['command']),0);o=next((j for j in range(1,H+1) if f[k+j]['public']['e']['signal']!=sig),0)
            index=lambda t,s:0 if t==0 else 1+3*(t-1)+SIGNAL[s]
            for key,head,t,mark in [('event_nll','event',e,f[k+e]['controller']['command']['direction']),('obs_nll','observation',o,f[k+o]['public']['e']['signal'])]:totals[key]-=math.log(p[head][index(t,mark)])
            amb=sum(v>0 for v in p['event'])>1;totals['ambiguous_event']+=amb;totals['ambiguous_awareness']+=any(0<v<1 for v in p['awareness'][1:])
            if amb and len(examples)<5:examples.append(dict(seed=seed,wait=wait,k=k,support=len(p['support']),event=p['event']))
            for a,i in enumerate(ROSTER):
              if i=='e':continue
              y=int(f[k]['public'][i]['signal']==ROSTER[i]);prior=int(sig==ROSTER[i]);q=p['awareness'][a];totals['aware_brier']+=(q-y)**2;totals['ego_brier']+=(prior-y)**2
              if y!=prior:totals['discordant']+=1;totals['discordant_correct']+=(q>=.5)==bool(y);totals['discordant_brier']+=(q-y)**2
    n=totals['windows'];d=totals['discordant'];report=dict(scope='EXACT_DECLARED_MATCHED_HYPOTHESIS_REFERENCE_NOT_LEARNED_OR_REAL',runs=runs,families=3,declared_support=16,full_support_coverage=1.,**totals,mean_support=totals['support_sum']/n,mean_event_NLL=totals['event_nll']/n,mean_observation_NLL=totals['obs_nll']/n,mean_awareness_Brier=totals['aware_brier']/(3*n),ego_proxy_Brier=totals['ego_brier']/(3*n),discordance_accuracy=totals['discordant_correct']/d if d else None,mean_discordance_Brier=totals['discordant_brier']/d if d else None,examples=examples,formal_sc=False)
    output.mkdir(parents=True,exist_ok=False);(output/'summary.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='examples'})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output)
