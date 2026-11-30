#!/usr/bin/env python3
"""Visual QA of current/historical map hypotheses on standardized inventory only."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.public_map_context import temporal_lane_hypotheses

def run(inventory,out,manifest=None,limit=5,split=None):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from itertools import islice
    from rampd_core.datasets.split_manifest import stream_records
    if type(limit) is not int or limit<1:raise ValueError('limit')
    if inventory:
        records=(r for r in json.loads(inventory.read_text())['records'] if split is None or r['scene']['manifest']['split']==split)
    else:
        m=json.loads(manifest.read_text());ids=[r['scenario_id'] for r in m['records'] if split is None or r['split']==split][:limit]
        if not ids:raise ValueError('no selected manifest scenes')
        records=stream_records(m,selected_ids=ids)
    out.mkdir(parents=True,exist_ok=False);rows=[]
    for r in islice(records,limit):
        scene=r['scene'];side=temporal_lane_hypotheses(r);track={str(t['track_id']):t for t in scene['tracks']};k=scene['manifest']['current_time_index'];lanes={str(p['feature_id']):p for p in scene['map_context']['primitives'] if p['kind']=='lane'}
        actors=[a for a in side['actors'] if a['category']=='vehicle' and len(a['lane_hypotheses'])>1];
        if not actors:continue
        a=next((a for a in actors if track[a['actor_id']]['is_sdc']),actors[0]);t=track[a['actor_id']];s=t['states'][k];x,y=s['x'],s['y'];fig,ax=plt.subplots(figsize=(6,6));
        for p in lanes.values():
            pts=p['vertices'];ax.plot([q['x'] for q in pts],[q['y'] for q in pts],color='#b0b0b0',lw=.6)
        for i,c in enumerate(a['lane_hypotheses']):
            pts=lanes[c['lane_id']]['vertices'];ax.plot([q['x'] for q in pts],[q['y'] for q in pts],lw=2,label=f"{i+1}: lane {c['lane_id']} (cost {c['history_consistency_cost']:.2f})" if c['history_consistency_cost'] is not None else f"{i+1}: lane {c['lane_id']}")
        hist=[v for v in t['states'][max(0,k-10):k+1] if v['valid']];ax.plot([v['x'] for v in hist],[v['y'] for v in hist],'k.-',label='logged past/current');ax.scatter([x],[y],c='k',s=45);ax.set(xlim=(x-35,x+35),ylim=(y-35,y+35),aspect='equal',title=side['scenario_id']+' actor '+a['actor_id'],xlabel='world x (m)',ylabel='world y (m)');ax.legend(fontsize=7,loc='best');fig.tight_layout();name=side['scenario_id']+'.png';fig.savefig(out/name,dpi=150);plt.close(fig);rows.append(dict(scenario_id=side['scenario_id'],actor_id=a['actor_id'],candidate_ids=[q['lane_id'] for q in a['lane_hypotheses']],plot=name))
    (out/'summary.json').write_text(json.dumps(dict(scope='HISTORICAL_STANDARDIZED_MAP_QA_NOT_GROUND_TRUTH' if inventory else 'MANIFEST_BOUND_STANDARDIZED_MAP_QA_NOT_GROUND_TRUTH',rows=rows),indent=2));print(rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--inventory',type=Path);g.add_argument('--manifest',type=Path);p.add_argument('--limit',type=int,default=5);p.add_argument('--split',choices=['training','validation']);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.inventory,a.output,a.manifest,a.limit,a.split)
