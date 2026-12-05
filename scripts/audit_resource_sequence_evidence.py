#!/usr/bin/env python3
"""Replay actual CARLA sampled geometry and SUMO first-event distributions.
Do not infer a joint path from marginal CDFs; no continuous-clearance claim."""
import argparse,hashlib,json,sys,math,itertools
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.learning.resource_sequence_contract import sequence_receipt,compare_release
from shapely.geometry import Polygon,MultiPoint

def run(carla,sumo,out):
    out.mkdir(parents=True,exist_ok=False);p=carla/'state_logs.json';s=json.loads((carla/'summary.json').read_text());d=json.loads(p.read_text())
    if hashlib.sha256(p.read_bytes()).hexdigest()!=s['sha256'] or d['cleanup_errors'] or d['status']!='CAPTURED_STATE_LOGS' or d['scope']!='CARLA_PHYSICS_ORACLE_STATE_NOT_PUBLIC_PERCEPTION':raise ValueError('CARLA source')
    P={r:Polygon(x) for r,x in d['resource_polygons'].items()};rows=[];episodes=[];mismatch=0;comparisons=0
    if any(not p.is_valid or p.area<=0 for p in P.values()):raise ValueError('resource polygon')
    for ep in d['episodes']:
        fs=ep['frames'];rr=ep['offline_records'];bits=defaultdict(list);v=[];commands=[];times=[];gaps=[]
        if len(fs)!=len(rr) or not fs:raise ValueError('frame roster')
        for k,(f,r) in enumerate(zip(fs,rr)):
            tm=f['time_s'];times.append(tm)
            if tm!=r['time_s'] or k and (r['frame']!=rr[k-1]['frame']+1 or abs(tm-times[k-1]-.1)>1e-5):raise ValueError('clock')
            obs={a['id']:a for a in f['actors']};geo={g['id']:g for g in r['offline_geometry']}
            if len(obs)!=len(f['actors']) or len(geo)!=len(r['offline_geometry']) or set(obs)!=set(geo) or set(obs)!={'ego','target'}:raise ValueError('identity')
            v.append(math.hypot(*obs['target']['state'][3:5]));commands.append(r['applied_target_command'])
            for i,a in obs.items():
                hull=MultiPoint(geo[i]['projected_vertices']).convex_hull;x,y,h,_,_,L,W=a['state'];c,si=math.cos(h),math.sin(h);proxy=Polygon([(x+c*l-si*w,y+si*l+c*w) for l,w in ((-L/2,-W/2),(L/2,-W/2),(L/2,W/2),(-L/2,W/2))])
                for rid,poly in P.items():
                    hit=hull.intersects(poly);bits[i,rid].append(bool(hit));mismatch+=hit!=proxy.intersects(poly);comparisons+=1
                    if i=='target' and not hit:gaps.append(hull.distance(poly))
        overlap=sum(sum(bits['target',r][k] for r in P)>1 for k in range(len(fs)));stopped=[k for k,x in enumerate(v) if x<.1 and any(bits['target',r][k] for r in P)]
        episodes.append(dict(arm=ep['arm'],frames=len(fs),max_speed_mps=max(v),stopped_while_occupied_samples=len(stopped),first_stop_while_occupied=stopped[0] if stopped else None,last_stop_while_occupied=stopped[-1] if stopped else None,simultaneous_resource_samples=overlap,min_noncontact_distance_m=min(gaps) if gaps else None))
        for (actor,rid),b in bits.items():
            z=sequence_receipt(b);trans=[k for k in range(1,len(b)) if b[k]!=b[k-1]];row=dict(arm=ep['arm'],actor=actor,resource=rid,sampled_contact=b,sample_times_s=[x-times[0] for x in times],transitions=trans,**z);rows.append(row)
    # On SUMO receipts only marginal event CDFs are saved. Median first exit
    # is valid to classify timing; never construct joint re-entry from marginals.
    model=defaultdict(Counter);errors=defaultdict(list);seen=set()
    for line in (sumo/'rows.jsonl').read_text().splitlines():
        r=json.loads(line);key=tuple(r[k] for k in ('model','pair','arm','anchor','key'))
        if key in seen:raise ValueError('duplicate SUMO row')
        seen.add(key);b=r['sampled_contact_truth'];z=sequence_receipt(b);truth=z['first_exit_allowed'][0];cdf=r['release_cdf'];H=len(b)-1
        if len(cdf)!=H or r['release_truth']!=truth or any(not math.isfinite(q) or not 0<=q<=1+1e-8 for q in cdf) or any(a>b+1e-8 for a,b in zip(cdf,cdf[1:])):raise ValueError('event identity')
        pred=next((j for j,q in enumerate(cdf,1) if q>=.5),0);m=r['model'];tag='NONE' if not pred and not truth else 'MISSED' if not pred else 'UNOBSERVED_WITHIN_H' if not truth else 'EARLY' if pred<truth else 'LATE' if pred>truth else 'MATCHED';model[m][tag]+=1
        model[m]['true_reentry']+=int(z['reentry_allowed'][0]);
        if pred and truth:errors[m].append(abs(pred-truth)*.1)
    (out/'carla_sequence_rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));summary=dict(scope='SAMPLED_SEQUENCE_REVIEW_NOT_CONTINUOUS_CLEARANCE',carla_episodes=episodes,carla_contacts=comparisons,proxy_mismatch=mismatch,carla_rows=len(rows),sumo_counts={k:dict(v,matched_exit_MAE_s=sum(errors[k])/len(errors[k]) if errors[k] else None) for k,v in model.items()},prediction_reentry_identifiable_from_saved_marginals=False,training_allowed=False,formal_sc=False,online_allowed=False);(out/'summary.json').write_text(json.dumps(summary,indent=2));print(summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--carla',type=Path,required=True);p.add_argument('--sumo',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.carla,a.sumo,a.output)
