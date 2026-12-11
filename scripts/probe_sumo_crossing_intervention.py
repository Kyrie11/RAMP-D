#!/usr/bin/env python3
"""New bounded SUMO perpendicular crossing pair. Simulator-required capture;
no inferred awareness, legal eligibility, or continuous safety labels.
TraCI position is front bumper; navigational angle 0=north,90=east.
"""
import argparse,json,math,shutil,subprocess,sys
import xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
IDS=('ego','cross','follow')
DT=.1

VARIANTS={"perpendicular":("east_out","north_out"),"turn":("north_out","east_out"),"merge":("east_out","east_out"),"turn_conflict":("east_out","west_out")}

def network(out,netconvert,distance,variant="perpendicular", *, angle_deg=90., cross_distance=None, follow_spacing=12., cross_max_speed=8.):
    if variant not in VARIANTS:raise ValueError("junction variant")
    ego_out,cross_out=VARIANTS[variant]
    cross_distance=distance if cross_distance is None else cross_distance
    if not all(math.isfinite(x) for x in (angle_deg,cross_distance,follow_spacing,cross_max_speed)) or not 55<=angle_deg<=125 or not 12<=cross_distance<=45 or not 9<=follow_spacing<=22 or not 5<=cross_max_speed<=8:raise ValueError('junction coverage configuration')
    # Keep the original geometry byte-for-byte for the legacy perpendicular axes.
    angle=math.radians(angle_deg);nx,ny=(0,200) if angle_deg==90 else (200*math.cos(angle),200*math.sin(angle))
    south=(0,-200) if angle_deg==90 else (-nx,-ny)
    ns=ET.Element('nodes')
    for i,x,y in [('west',-200,0),('east',200,0),('south',*south),('north',nx,ny),('j',0,0)]:ET.SubElement(ns,'node',id=i,x=str(x),y=str(y),type='priority')
    es=ET.Element('edges')
    for i,a,b,prio in [('west_in','west','j',3),('east_out','j','east',3),('south_in','south','j',1),('north_out','j','north',1)]:ET.SubElement(es,'edge',id=i,**{'from':a,'to':b,'numLanes':'1','speed':'8','priority':str(prio)})
    if variant=='turn_conflict':ET.SubElement(es,'edge',id='west_out',**{'from':'j','to':'west','numLanes':'1','speed':'8','priority':'1'})
    cs=ET.Element('connections')
    for a,b in [('west_in',ego_out),('south_in',cross_out)]:ET.SubElement(cs,'connection',**{'from':a,'to':b,'fromLane':'0','toLane':'0'})
    for name,z in [('nodes',ns),('edges',es),('connections',cs)]:ET.ElementTree(z).write(out/(name+'.xml'))
    p=subprocess.run([netconvert,'--node-files',str(out/'nodes.xml'),'--edge-files',str(out/'edges.xml'),'--connection-files',str(out/'connections.xml'),'--no-turnarounds','true','-o',str(out/'net.xml')],capture_output=True,text=True);(out/'netconvert.log').write_text(p.stdout+p.stderr);p.check_returncode()
    n=ET.parse(out/'net.xml').getroot();lengths={e.attrib['id']:float(e.find('lane').attrib['length']) for e in n.findall('edge') if e.attrib['id'] in ('west_in','south_in')}
    r=ET.Element('routes');ET.SubElement(r,'vType',id='car',length='4.5',width='1.8',minGap='2.5',maxSpeed='8',accel='2.6',decel='4.5',sigma='0',speedDev='0',speedFactor='1');
    if cross_max_speed!=8.:ET.SubElement(r,'vType',id='cross_car',length='4.5',width='1.8',minGap='2.5',maxSpeed=str(cross_max_speed),accel='2.6',decel='4.5',sigma='0',speedDev='0',speedFactor='1')
    ET.SubElement(r,'route',id='ew',edges='west_in '+ego_out);ET.SubElement(r,'route',id='sn',edges='south_in '+cross_out)
    for vid,route,pos in [('ego','ew',lengths['west_in']-distance),('cross','sn',lengths['south_in']-cross_distance),('follow','sn',lengths['south_in']-cross_distance-follow_spacing)]:ET.SubElement(r,'vehicle',id=vid,type='cross_car' if vid!='ego' and cross_max_speed!=8. else 'car',route=route,depart='0',departPos=str(pos),departSpeed='0')
    ET.ElementTree(r).write(out/'routes.xml')

def capture(out,seed,distance,steps,delay,extra,sumo='sumo',netconvert='netconvert',variant='perpendicular', *, angle_deg=90.,cross_distance=None,follow_spacing=12.,cross_max_speed=8.):
    if not (12<=distance<=45 and 0<=delay<delay+extra<steps and 50<=steps<=300):raise ValueError('crossing pilot bounds')
    if not shutil.which(sumo) or not shutil.which(netconvert):raise RuntimeError('SUMO/netconvert required')
    import traci
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);network(out,netconvert,distance,variant,angle_deg=angle_deg,cross_distance=cross_distance,follow_spacing=follow_spacing,cross_max_speed=cross_max_speed)
    def trial(name,release):
        traci.start([sumo,'-n',str(out/'net.xml'),'-r',str(out/'routes.xml'),'--step-length','0.1','--seed',str(seed),'--time-to-teleport','-1','--collision.action','warn','--collision.check-junctions','true','--no-step-log','true','--log',str(out/(name+'.log'))],label=name);c=traci.getConnection(name)
        try:
            c.simulationStep()
            def frame(tick,cmd):
                if set(c.vehicle.getIDList())!=set(IDS):raise ValueError('unexplained actor roster change')
                states={}
                for i in IDS:
                    states[i]=dict(front_xy=list(c.vehicle.getPosition(i)),angle_deg=c.vehicle.getAngle(i),speed_mps=c.vehicle.getSpeed(i),length_m=c.vehicle.getLength(i),width_m=c.vehicle.getWidth(i),road_id=c.vehicle.getRoadID(i),lane_id=c.vehicle.getLaneID(i))
                return dict(tick=tick,time_s=c.simulation.getTime(),state=states,ego_command_previous_interval=cmd,colliding=list(c.simulation.getCollidingVehiclesIDList()),teleported=c.simulation.getStartingTeleportNumber())
            frames=[frame(0,None)]
            for k in range(steps):
                cmd=0. if k<release else -1.;c.vehicle.setSpeed('ego',cmd);c.simulationStep();frames.append(frame(k+1,cmd))
            (out/(name+'.json')).write_text(json.dumps(frames,allow_nan=False))
        finally:c.close()
    for name,t in [('A',delay),('AA',delay),('B',delay+extra)]:trial(name,t)
    files=('nodes.xml','edges.xml','connections.xml','net.xml','routes.xml','A.json','AA.json','B.json')
    s=dict(scope='SUMO_PERPENDICULAR_CROSSING_RAW_REVIEW',seed=seed,distance_m=distance,steps=steps,dt_s=DT,release_ticks=[delay,delay+extra],simulator_version=subprocess.check_output([sumo,'--version'],text=True).splitlines()[0],hashes={n:file_sha(out/n) for n in files},training_allowed=False,formal_sc=False,online_allowed=False)
    if angle_deg!=90. or cross_distance is not None or follow_spacing!=12. or cross_max_speed!=8.:
        s['coverage_configuration']=dict(angle_deg=angle_deg,cross_distance_m=distance if cross_distance is None else cross_distance,follow_spacing_m=follow_spacing,cross_max_speed_mps=cross_max_speed)
    if variant!='perpendicular':s.update(scope='SUMO_JUNCTION_VARIANT_RAW_REVIEW',mechanism=variant)
    (out/'summary.json').write_text(json.dumps(s,indent=2));from export_sumo_crossing_views import replay;replay(out);return s
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--distance',type=float,default=22);p.add_argument('--steps',type=int,default=200);p.add_argument('--delay',type=int,default=0);p.add_argument('--extra',type=int,default=30);p.add_argument('--sumo',default='sumo');p.add_argument('--netconvert',default='netconvert');p.add_argument('--variant',choices=tuple(VARIANTS),default='perpendicular');p.add_argument('--angle-deg',type=float,default=90.);p.add_argument('--cross-distance',type=float);p.add_argument('--follow-spacing',type=float,default=12.);p.add_argument('--cross-max-speed',type=float,default=8.);a=p.parse_args();print(capture(a.output,a.seed,a.distance,a.steps,a.delay,a.extra,a.sumo,a.netconvert,a.variant,angle_deg=a.angle_deg,cross_distance=a.cross_distance,follow_spacing=a.follow_spacing,cross_max_speed=a.cross_max_speed))
