#!/usr/bin/env python3
"""Explicit MAP-defined test goal, not a driver-intent label. Replays raw source."""
import argparse,json,sys
from pathlib import Path
from itertools import islice
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import stream_records
from rampd_core.datasets.public_map_context import temporal_lane_hypotheses
from rampd_core.datasets.incident_scenarios import enumerate_route_hypotheses,rank_task_routes

def run(records,out,limit):
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 out.mkdir(parents=True,exist_ok=False);rows=[]
 for r in islice(records,limit):
  s=r['scene'];m=s['manifest'];ego=next(t for t in s['tracks'] if t['is_sdc']);side=temporal_lane_hypotheses(r);a=next(v for v in side['actors'] if v['actor_id']==str(ego['track_id']));lanes={str(p['feature_id']):p for p in s['map_context']['primitives'] if p['kind']=='lane'};paths=[];unexplored=0
  for c in a['lane_hypotheses']:
   p=lanes[c['lane_id']];h=enumerate_route_hypotheses(r,dict(lane_id=c['lane_id'],centerline=[[v['x'],v['y']] for v in p['vertices']]),max_lanes=8,max_paths=8);paths.extend(h['paths']);unexplored+=h['unexplored_prefixes']
  if not paths:continue
  goal=max(paths,key=lambda x:x['centerline_length_m'])['centerline'][-1];q=rank_task_routes(r,paths,goal_xy=goal,max_keep=4);row=dict(scene=m['scenario_id'],paths=len(paths),goal=goal,goal_hit=q['proposals'][0]['goal_geometry_hit'],omitted=q['omitted_ranked_paths'],unexplored=unexplored,scope='MAP_SELECTED_TEST_GOAL_NOT_DRIVER_INTENT');rows.append(row)
  fig,ax=plt.subplots(figsize=(7,5));st=ego['states'][m['current_time_index']];ex,ey=st['x'],st['y']
  for p in lanes.values():ax.plot([v['x']-ex for v in p['vertices']],[v['y']-ey for v in p['vertices']],color='#b4b8bc',lw=.6)
  for j,p in enumerate(q['proposals']):
   line=p['path']['centerline'];ax.plot([x-ex for x,y in line],[y-ey for x,y in line],lw=2 if j==0 else 1,alpha=.9 if j==0 else .6,label='rank '+str(j+1))
  ax.scatter([0],[0],marker='s',color='black',label='current Ego');ax.scatter([goal[0]-ex],[goal[1]-ey],marker='*',s=100,color='#b7791f',label='declared map test goal');ax.set_aspect('equal');ax.set(xlabel='World x offset (m)',ylabel='World y offset (m)',title='Source topology / explicit goal ranking');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/(m['scenario_id']+'.png'),dpi=130);plt.close(fig)
 (out/'summary.json').write_text(json.dumps(dict(rows=rows,formal_sc=False),indent=2));print(len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--manifest',type=Path);g.add_argument('--inventory',type=Path);p.add_argument('--limit',type=int,default=5);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=stream_records(json.loads(a.manifest.read_text())) if a.manifest else json.loads(a.inventory.read_text())['records'];run(r,a.output,a.limit)
