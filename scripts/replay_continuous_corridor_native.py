#!/usr/bin/env python3
"""Optional Native ODE enclosure replay of emitted exact reference controls.
This is only the ODE subgate, NOT full resource/SC certificate. No fallback.
"""
import argparse,json,sys
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))

def run(source,out):
    from rampd_core.model import StateBounds,ControlBounds,BicycleParameters
    from rampd_core.reachability import integrate,PicardOptions,TubeStatus
    from rampd_core.certificate import to_dict,replay_certificate
    from rampd_core.continuous_corridor_reference import state
    raw=json.loads(source.read_text());rows=[];out.mkdir(parents=True,exist_ok=False)
    for name,r in raw['full_support']['replay'].items():
        initial=StateBounds.point([0]*6);clock=Q(0);start=Q(r['controls'][0]['start']);ok=True
        for i,c in enumerate(r['wait_controls']+r['controls']):
            t,d=Q(c['start']),Q(c['duration']);assert t==clock
            control=ControlBounds.point(float(Q(c['jerk'])),float(Q(c['steering_rate'])))
            tube=integrate(initial,control,BicycleParameters(2.8,.4),float(d),PicardOptions(max_step_s=.03125));check=tube.status is TubeStatus.VALIDATED
            if check:
                obj=to_dict(tube);check=replay_certificate(obj).ok; (out/f'{name}_{i}.json').write_text(json.dumps(obj))
            if check:
                for seg in tube.segments:
                    # Exact polynomial samples are only a cross-check, native
                    # replay proves enclosure. Never reset the endpoint box.
                    t1=t+seg.end_time;exact=state(max(Q(0),t1-start));check &= seg.witness.endpoint.contains([float(x) for x in exact])
                initial=tube.endpoint
            rows.append(dict(world=name,segment=i,validated=bool(check),reason=tube.reason));clock+=d
            if not check:ok=False;break
        rows.append(dict(world=name,terminal_enclosure_replayed=ok))
    report=dict(scope='NATIVE_ODE_SUBGATE_ONLY_NOT_FULL_SAFE_TUBE',rows=rows,formal_sc=False);(out/'summary.json').write_text(json.dumps(report,indent=2));return all(r.get('validated',r.get('terminal_enclosure_replayed')) for r in rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();sys.exit(0 if run(a.source,a.output) else 2)
