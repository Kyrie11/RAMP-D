#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
from fractions import Fraction as Q
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.continuous_corridor_reference import CorridorWorld,solve,verify

def run(out):
    out.mkdir(parents=True,exist_ok=False)
    worlds=[CorridorWorld('early','5/2',3,0),CorridorWorld('late','11/2',6,2)]
    report={'scope':'RESTRICTED_CONTINUOUS_REFERENCE_NOT_NATIVE','nominal_immediate':{w.name:verify(w,0)['reason'] for w in worlds},'early_only':solve(worlds[:1]),'full_support':solve(worlds),'tight_deadline':solve(worlds,10)}
    (out/'summary.json').write_text(json.dumps(report,indent=2));print({k:v.get('status',v) if isinstance(v,dict) else v for k,v in report.items()})
    try:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4));ax.axhspan(6,10,alpha=.18,label='resource (x)')
        for w,r in report['full_support']['replay'].items():
            rows=r['knots'];t=[float(Q(z[0])) for z in rows];x=[float(Q(z[1])) for z in rows];ax.plot([0,t[0],*t],[0,0,*x],label=w+' rear axle');ax.plot(t,[float(Q(z[1])+3) for z in rows],ls=':',label=w+' front')
        ax.set(xlabel='Time (s)',ylabel='Longitudinal position (m)',title='Exact restricted continuous policy: full support');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'trajectory.png',dpi=150);plt.close(fig)
    except ImportError:pass
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
