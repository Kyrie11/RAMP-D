#!/usr/bin/env python3
"""Independent file/clock/geometry/pair replay for a new simulator mechanism.
The junction polygon is a sampled conflict resource proxy, not a legal rule.
All labels review-only until real simulator evidence and coverage are accepted.
"""
import argparse,json,math,sys,xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
import numpy as np
from shapely.geometry import Polygon
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from probe_sumo_crossing_intervention import IDS,DT,VARIANTS


def footprint(s):
    p=np.array(s['front_xy'],float);a=float(s['angle_deg']);L=float(s['length_m']);W=float(s['width_m']);v=float(s['speed_mps'])
    if p.shape!=(2,) or not np.isfinite(p).all() or not all(math.isfinite(z) for z in (a,L,W,v)) or not (0<L<30 and 0<W<10 and 0<=v<=20 and 0<=a<=360):raise ValueError('invalid vehicle state')
    u=np.array([math.sin(math.radians(a)),math.cos(math.radians(a))]);n=np.array([-u[1],u[0]])*W/2;rear=p-u*L;center=p-u*L/2
    poly=Polygon([p+n,p-n,rear-n,rear+n]);return center,poly


def replay(source, *, retain_footprints=False):
    d=Path(source);s=json.loads((d/'summary.json').read_text());files={'nodes.xml','edges.xml','connections.xml','net.xml','routes.xml','A.json','AA.json','B.json'}
    if s['scope'] not in ('SUMO_PERPENDICULAR_CROSSING_RAW_REVIEW','SUMO_JUNCTION_VARIANT_RAW_REVIEW') or set(s['hashes'])!=files or any(file_sha(d/n)!=h for n,h in s['hashes'].items()) or s['dt_s']!=DT or s['training_allowed'] is not False or s['online_allowed'] is not False or s['formal_sc'] is not False:raise ValueError('crossing source binding')
    variant=s.get('mechanism','perpendicular')
    if variant not in VARIANTS or (variant=='perpendicular')!=(s['scope']=='SUMO_PERPENDICULAR_CROSSING_RAW_REVIEW'):raise ValueError('junction variant scope')
    routes=ET.parse(d/'routes.xml').getroot();rr={x.attrib['id']:x.attrib['edges'] for x in routes.findall('route')};ego_out,cross_out=VARIANTS[variant]
    if rr!={'ew':'west_in '+ego_out,'sn':'south_in '+cross_out}:raise ValueError('junction variant route identity')
    node=next(x for x in ET.parse(d/'net.xml').getroot().findall('junction') if x.attrib['id']=='j');coords=[[float(y) for y in x.split(',')] for x in node.attrib['shape'].split()];resource=Polygon(coords)
    if not resource.is_valid or resource.area<=0:raise ValueError('invalid sampled junction polygon')
    raw={k:json.loads((d/(k+'.json')).read_text()) for k in ('A','AA','B')};a0,b0=s['release_ticks'];H=s['steps'];out={}
    if not (0<=a0<b0<H) or len({len(v) for v in raw.values()})!=1 or len(raw['A'])!=H+1:raise ValueError('crossing roster/time')
    def same(f,g):
        if f['tick']!=g['tick'] or abs(f['time_s']-g['time_s'])>1e-8 or f['ego_command_previous_interval']!=g['ego_command_previous_interval']:return False
        for i in IDS:
            a,b=f['state'][i],g['state'][i]
            if any(a[k]!=b[k] for k in ('road_id','lane_id')) or not np.allclose(a['front_xy']+[a[k] for k in ('angle_deg','speed_mps','length_m','width_m')],b['front_xy']+[b[k] for k in ('angle_deg','speed_mps','length_m','width_m')],atol=1e-7,rtol=0):return False
        return True
    for name,frames in raw.items():
        centers=[];speed=[];occ=[];heading=[];collision=[];footprints=[];t0=frames[0]['time_s'];release=b0 if name=='B' else a0
        for k,f in enumerate(frames):
            if f['tick']!=k or abs(f['time_s']-t0-k*DT)>1e-7 or set(f['state'])!=set(IDS) or f['ego_command_previous_interval']!=(None if k==0 else 0. if k-1<release else -1.) or f['teleported'] or f['colliding']:raise ValueError('crossing frame/command/quality')
            polys=[];ps=[]
            for i in IDS:
                p,poly=footprint(f['state'][i]);ps.append(p.tolist());polys.append(poly)
            footprints.append([dict(f['state'][i]) for i in IDS]);centers.append(ps);speed.append([f['state'][i]['speed_mps'] for i in IDS]);heading.append([f['state'][i]['angle_deg'] for i in IDS]);occ.append([poly.intersects(resource) for poly in polys]);collision.append(any(x.intersects(y) for j,x in enumerate(polys) for y in polys[j+1:]))
        if any(collision):raise ValueError('sampled rectangle overlap; separate collision mechanism not admitted here')
        o=np.array(occ,bool);p=np.array(centers);v=np.array(speed)
        out[name]=dict(footprint_inputs=footprints,actual_times_s=[f['time_s'] for f in frames],ego_command_previous_interval=[f['ego_command_previous_interval'] for f in frames],center_xy_m=centers,speed_mps=speed,heading_deg=heading,occupancy=o.tolist(),sampled_entry=(~o[:-1]&o[1:]).tolist(),sampled_exit=(o[:-1]&~o[1:]).tolist(),position_delta_m=np.diff(p,axis=0).tolist(),speed_delta_mps=np.diff(v,axis=0).tolist())
    if not all(same(x,y) for x,y in zip(raw['A'],raw['AA'])) or not all(same(x,y) for x,y in zip(raw['A'][:a0+1],raw['B'][:a0+1])):raise ValueError('A/AA or paired common prefix mismatch')
    if not retain_footprints:
        for arm in out.values():
            for k in ('footprint_inputs','actual_times_s','ego_command_previous_interval'):arm.pop(k)
    a,b=out['A'],out['B'];delta=np.array(b['center_xy_m'])[:,1:]-np.array(a['center_xy_m'])[:,1:];row=dict(schema='rampd.sumo_crossing_views.v2' if retain_footprints else 'rampd.sumo_crossing_views.v1',seed=s['seed'],source_hashes=s['hashes'],source_summary_sha256=file_sha(d/'summary.json'),actor_ids=list(IDS),resource_polygon_xy=coords,dt_s=DT,intervention_release_ticks=s['release_ticks'],arms={'A':a,'B':b},paired_non_ego_position_delta_m=delta.tolist(),scope='SAMPLED_2D_JUNCTION_RESOURCE_NOT_CONTINUOUS_OR_LEGAL_ELIGIBILITY',training_allowed=False,online_allowed=False,formal_sc=False)
    if 'coverage_configuration' in s:
        cfg=s['coverage_configuration'];angle=float(cfg['angle_deg']);distance=float(cfg['cross_distance_m']);spacing=float(cfg['follow_spacing_m']);speed=float(cfg['cross_max_speed_mps']);
        if not (55<=angle<=125 and 12<=distance<=45 and 9<=spacing<=22 and 5<=speed<=8):raise ValueError('coverage configuration bounds')
        nodes={x.attrib['id']:(float(x.attrib['x']),float(x.attrib['y'])) for x in ET.parse(d/'nodes.xml').getroot().findall('node')};dx=nodes['north'][0]-nodes['j'][0];dy=nodes['north'][1]-nodes['j'][1]
        if abs(math.degrees(math.atan2(dy,dx))-angle)>1e-7:raise ValueError('declared junction angle not bound to network')
        vehicles={x.attrib['id']:x.attrib for x in routes.findall('vehicle')};types={x.attrib['id']:x.attrib for x in routes.findall('vType')}
        lanes={x.attrib['id']:float(x.find('lane').attrib['length']) for x in ET.parse(d/'net.xml').getroot().findall('edge') if x.attrib['id'] in ('west_in','south_in')}
        if abs(lanes['south_in']-float(vehicles['cross']['departPos'])-distance)>1e-7 or abs(float(vehicles['cross']['departPos'])-float(vehicles['follow']['departPos'])-spacing)>1e-7 or any(float(types[vehicles[i]['type']]['maxSpeed'])!=speed for i in ('cross','follow')):raise ValueError('coverage configuration route mismatch')
        row['coverage_configuration']=cfg;row['topology_family']=canonical_digest(dict(variant=variant,angle_deg=angle))
    if variant!='perpendicular':row['mechanism']=variant
    return row


def run(train,dev,out,*,retain_footprints=False):
    result=[];c=Counter();seeds={};seen=set();families={};topologies={}
    for split,src in [('training',train),('validation',dev)]:
        if not src:raise ValueError('both split rosters required')
        for d in src:
            r=replay(d,retain_footprints=retain_footprints);s=r['seed'];identity=canonical_digest(r['source_hashes'])
            family=(r['source_hashes']['net.xml'],r['source_hashes']['routes.xml'])
            if identity in seen or seeds.setdefault(s,split)!=split or families.setdefault(family,split)!=split:raise ValueError('duplicate or family split overlap')
            if 'topology_family' in r and topologies.setdefault(r['topology_family'],split)!=split:raise ValueError('expanded junction topology split overlap')
            seen.add(identity);r['split']=split;r['digest']=canonical_digest(r);result.append(r);c[split+':pairs']+=1;c[split+':effect_pairs']+=bool(np.max(np.abs(r['paired_non_ego_position_delta_m']))>1e-6)
            for a in r['arms'].values():
                o=np.array(a['occupancy']);c[split+':intervals']+=2*(len(o)-1);c[split+':entry']+=int((~o[:-1,1:]&o[1:,1:]).sum());c[split+':exit']+=int((o[:-1,1:]&~o[1:,1:]).sum())
    out.mkdir(parents=True,exist_ok=False);p=out/'pairs.jsonl';p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in result));s=dict(scope='SUMO_CROSSING_PAIR_REVIEW_ONLY',pairs=len(result),counts=dict(c),labels_sha256=file_sha(p),source_roster={k:[str(Path(x).resolve()) for x in v] for k,v in [('training',train),('validation',dev)]},training_allowed=False,online_allowed=False,formal_sc=False)
    if retain_footprints:s['retain_footprints']=True
    (out/'summary.json').write_text(json.dumps(s,indent=2));return s
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,nargs='+',required=True);p.add_argument('--dev',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--retain-footprints',action='store_true');a=p.parse_args();print(run(a.train,a.dev,a.output,retain_footprints=a.retain_footprints))
