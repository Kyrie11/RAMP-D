#!/usr/bin/env python3
"""Headless A/AA/B ego-release intervention; actual simulator traces only.
No hidden follower behavior parameters are exported as learner inputs.
Straight road, sampled positions, no sensor/continuous safety claim.
"""
import argparse,json,sys,subprocess,shutil,math,hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.sampled_label_contract import first_sample_support


def compare(a,aa,b,tol=1e-5):
    if len(a)!=len(aa) or len(a)!=len(b) or not a:raise ValueError('pair clock')
    ids=('ego','B','C')
    def diff(x,y):
        if x['tick']!=y['tick'] or set(x['state'])!=set(ids) or set(y['state'])!=set(ids):raise ValueError('pair roster/clock')
        return max(abs(x['state'][i][j]-y['state'][i][j]) for i in ids for j in range(2))
    init=diff(a[0],b[0]);aa_error=max(diff(x,y) for x,y in zip(a,aa));
    def hit(r,i):
        return first_sample_support([abs(x['state'][i][0]-r[0]['state'][i][0])>=.5 for x in r[1:]])
    return dict(initial_pair_max_abs_error=init,repeat_max_abs_error=aa_error,paired_replay_pass=init<=tol and aa_error<=tol,first_sampled_hit={k:{i:hit(r,i) for i in ids} for k,r in [('A',a),('AA',aa),('B',b)]},formal_sc=False,training_allowed=False)


def command_at(tick,release,shared_hold=None):
    """Requested command over [tick,tick+1); not measured acceleration."""
    return 0. if tick<release or (shared_hold is not None and shared_hold[0]<=tick<shared_hold[1]) else -1.


def run(out,seed,steps,delay,extra,sumo,netconvert,*,net_gap=5.5,settle_steps=0,shared_hold=None):
    if steps<2 or delay<0 or extra<1 or delay+extra>=steps or not math.isfinite(net_gap) or net_gap<2.5 or settle_steps<0:raise ValueError('tick/gap parameters')
    if shared_hold is not None and (len(shared_hold)!=2 or not delay+extra<=shared_hold[0]<shared_hold[1]<steps):raise ValueError('common stop pulse must follow both release ticks and end before horizon')
    import traci
    for p in (sumo,netconvert):
        if not shutil.which(p):raise RuntimeError('missing simulator binary '+p)
    out.mkdir(parents=True,exist_ok=False);out=out.resolve()
    nodes=ET.Element('nodes');ET.SubElement(nodes,'node',id='start',x='0',y='0');ET.SubElement(nodes,'node',id='end',x='1000',y='0')
    edges=ET.Element('edges');ET.SubElement(edges,'edge',id='road',**{'from':'start','to':'end','numLanes':'1','speed':'8'})
    for n,x in [('nodes',nodes),('edges',edges)]:ET.ElementTree(x).write(out/(n+'.xml'))
    p=subprocess.run([netconvert,'--node-files',str(out/'nodes.xml'),'--edge-files',str(out/'edges.xml'),'-o',str(out/'net.xml')],capture_output=True,text=True);(out/'netconvert.log').write_text(p.stdout+p.stderr);p.check_returncode()
    route=ET.Element('routes');ET.SubElement(route,'vType',id='passenger',length='4.5',minGap='2.5',maxSpeed='8');ET.SubElement(route,'route',id='r',edges='road')
    for i,x in [('ego',60),('B',60-(4.5+net_gap)),('C',60-2*(4.5+net_gap))]:ET.SubElement(route,'vehicle',id=i,type='passenger',route='r',depart='0',departPos=str(x),departSpeed='0')
    ET.ElementTree(route).write(out/'routes.xml')
    def trial(name,d):
        traci.start([sumo,'-n',str(out/'net.xml'),'-r',str(out/'routes.xml'),'--step-length','0.1','--seed',str(seed),'--no-step-log','true','--collision.action','warn','--log',str(out/(name+'.log'))],label=name)
        c=traci.getConnection(name)
        try:
            c.simulationStep();ids={'ego','B','C'}
            if set(c.vehicle.getIDList())!=ids:raise RuntimeError('incomplete initial roster')
            def sample(tick,command):
                if set(c.vehicle.getIDList())!=ids:raise RuntimeError('unexplained roster change')
                # Straight lane; lane position is the front-bumper coordinate.
                state={i:[c.vehicle.getLanePosition(i)-c.vehicle.getLength(i)/2,c.vehicle.getSpeed(i)] for i in sorted(ids)}
                if not all(math.isfinite(v) for s in state.values() for v in s):raise ValueError('nonfinite trace')
                return dict(tick=tick,time_s=c.simulation.getTime(),state=state,ego_command=command,colliding=list(c.simulation.getCollidingVehiclesIDList()))
            pre=[sample(-settle_steps,None)]
            for t in range(settle_steps):
                c.vehicle.setSpeed('ego',0.);c.simulationStep();pre.append(sample(t+1-settle_steps,0.))
            (out/(name+'_history.json')).write_text(json.dumps(pre,indent=2,allow_nan=False))
            trace=[sample(0,None)]
            for t in range(steps):
                cmd=command_at(t,d,shared_hold);c.vehicle.setSpeed('ego',cmd);c.simulationStep();trace.append(sample(t+1,cmd))
            (out/(name+'.json')).write_text(json.dumps(trace,indent=2,allow_nan=False));return trace
        finally:c.close()
    a=trial('A',delay);aa=trial('AA',delay);b=trial('B',delay+extra);r=compare(a,aa,b)
    if shared_hold is not None:r['shared_hold_ticks']=shared_hold
    r.update(scope='SUMO_SAMPLED_EGO_RELEASE_INTERVENTION_NOT_REAL_DRIVER_OR_OBSERVATION',seed=seed,step_s=.1,intervention=dict(A_release_tick=delay,B_release_tick=delay+extra),net_gap_m=net_gap,settle_steps=settle_steps,simulator_version=subprocess.check_output([sumo,'--version'],text=True).splitlines()[0],hashes={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('net.xml','routes.xml','A.json','AA.json','B.json','A_history.json','AA_history.json','B_history.json')});(out/'summary.json').write_text(json.dumps(r,indent=2,allow_nan=False));return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=7);p.add_argument('--steps',type=int,default=80);p.add_argument('--delay',type=int,default=10);p.add_argument('--extra',type=int,default=10);p.add_argument('--net-gap',type=float,default=5.5);p.add_argument('--settle-steps',type=int,default=0);p.add_argument('--shared-hold',nargs=2,type=int,metavar=('BEGIN','END'));p.add_argument('--sumo',default='sumo');p.add_argument('--netconvert',default='netconvert');a=p.parse_args();r=run(a.output,a.seed,a.steps,a.delay,a.extra,a.sumo,a.netconvert,net_gap=a.net_gap,settle_steps=a.settle_steps,shared_hold=a.shared_hold);print(r);raise SystemExit(0 if r['paired_replay_pass'] else 4)
