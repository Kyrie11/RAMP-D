#!/usr/bin/env python3
"""Small deterministic raw replay + stratified visual evidence; NEVER full export."""
import argparse,hashlib,json,sys,math
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import stream_records,validate_manifest,canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.response_evidence import replay_cutoffs,support_outcome
from rampd_core.datasets.response_path import rows_v3,good
from rampd_core.datasets.response_clock import window_clock,POLICY
from rampd_core.datasets.derived_supervision import raw_geometry_labels
from rampd_core.datasets.sampled_label_contract import enrich_geometry
from rampd_core.datasets.occupancy_review import sampled_count_bounds

def write_sample(row,record,path):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    scene=record['scene'];m=scene['manifest'];k=m['current_time_index'];H=len(row['sample_times'])-1
    tracks={str(t['track_id']):t for t in scene['tracks']};actor=tracks[row['actor_id']];a=actor['states'][k];ox,oy=a['x'],a['y'];fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5))
    lanes=set(row['inputs']['lane_hypotheses'])
    for p in scene['map_context']['primitives']:
        if p['kind'] not in ('lane','crosswalk'):continue
        xy=[(v['x']-ox,v['y']-oy) for v in p['vertices']];
        if not xy or min(math.hypot(x,y) for x,y in xy)>70:continue
        if p['kind']=='crosswalk':ax.add_patch(Polygon(xy,closed=True,alpha=.15,color='orange'))
        else:ax.plot(*zip(*xy),color='gray' if str(p['feature_id']) not in lanes else 'green',lw=.6)
    ids=[row['actor_id']]+[q['actor_id'] for q in row['inputs']['leader_candidates'][:2]]
    for j,i in enumerate(ids):
        s=tracks[i]['states'];label=('follower ' if j==0 else 'leader candidate ')+i;color=['#1f77b4','#d62728','#9467bd'][j]
        for l,r,style in [(max(0,k-30),k+1,'-'),(k,k+H+1,'--')]:
            ax.plot([z['x']-ox if good(z,('x','y')) else float('nan') for z in s[l:r]],[z['y']-oy if good(z,('x','y')) else float('nan') for z in s[l:r]],style,color=color,label=label if l==max(0,k-30) else None)
        for tick in sorted({k,k+H//2,k+H}):
            z=s[tick]
            if not good(z,('x','y','heading','length','width')) or min(z['length'],z['width'])<=0:continue
            c,si=math.cos(z['heading']),math.sin(z['heading']);L,W=z['length']/2,z['width']/2;ax.add_patch(Polygon([(z['x']-ox+c*x-si*y,z['y']-oy+si*x+c*y) for x,y in ((-L,-W),(L,-W),(L,W),(-L,W))],fill=False,edgecolor=color,alpha=1 if tick==k else .5))
    ax.set(xlim=(-25,45),ylim=(-30,30),xlabel='world x offset (m)',ylabel='world y offset (m)',title='Logged history (solid) and future (dashed)');ax.set_aspect('equal');ax.legend(fontsize=7)
    times=[t-row['cutoff'] for t in row['sample_times']];d=[math.hypot(z['x']-ox,z['y']-oy) if good(z,('x','y')) else float('nan') for z in actor['states'][k:k+H+1]];bx.plot(times,d,label='follower displacement');bx.axhline(.5,color='black',ls=':',label='sample hit threshold')
    for q in row['offline_reference']['leader_paths'][:2]:bx.plot(times,[s['opening_m'] if s is not None and s['opening_m'] is not None else float('nan') for s in q['samples']],label='frozen-anchor gap change '+q['actor_id'])
    for i,allowed in enumerate(row['offline_reference']['targets']['first_sampled_start']['allowed'][1:],1):
        if allowed:bx.axvline(times[i],color='gray',alpha=.15)
    bx.set(xlabel='time since anchor (s)',ylabel='meters',title='Offline factual evidence, not permission');bx.legend(fontsize=7,loc='upper left');
    if row['offline_reference']['signal_paths']:
        sx=bx.twinx();sig=row['offline_reference']['signal_paths'][0];sx.step(times,[float(v) if v is not None else float('nan') for v in sig['samples']],where='post',color='green',alpha=.45);sx.set(yticks=[0,1],yticklabels=['STOP','GO'],ylim=(-.1,1.1),ylabel='recorded signal '+sig['lane_id']);
    fig.tight_layout();fig.savefig(path,dpi=125);plt.close(fig)

def run(manifest,out,n,stride):
    m=json.loads(manifest.read_text());validate_manifest(m)
    if not 1<=n<=150 or stride<1:raise ValueError('bounded audit only: 1..150 per split')
    chosen={r['scenario_id'] for s in ('training','validation') for r in sorted((r for r in m['records'] if r['split']==s),key=lambda r:hashlib.sha256(('response-v3:'+r['scenario_id']).encode()).hexdigest())[:n]}
    out.mkdir(parents=True,exist_ok=False);(out/'samples').mkdir();counts=Counter();scenes=Counter();seen=set();samples={};scene_rows=Counter();births=Counter();occupancy=Counter()
    with (out/'response_v3.jsonl').open('x') as f,(out/'geometry_review.jsonl').open('x') as g,(out/'clock_review.jsonl').open('x') as cf:
        for record in stream_records(m,selected_ids=chosen):
            sid=record['scene']['manifest']['scenario_id'];split=record['scene']['manifest']['split'];seen.add(sid);scenes[split]+=1
            for replay in replay_cutoffs(record,stride=stride):
                counts[split+'/anchors']+=1
                rm=replay['scene']['manifest'];clock=window_clock(rm['timestamps'],rm['current_time_index'])
                cf.write(json.dumps(dict(scenario_id=sid,split=split,source_digest=rm['source_digest'],sample_times=rm['timestamps'][rm['current_time_index']:rm['current_time_index']+31],**clock),allow_nan=False)+'\n')
                if not clock['accepted']:
                    counts[split+'/clock_rejected/'+clock['reason']]+=1;continue
                counts[split+'/clock_accepted']+=1
                counts[split+'/history_clock_truncated']+=int(clock['history_clock_truncated'])
                try:geo=raw_geometry_labels(replay)
                except ValueError as e:
                    # Do not silently drop invalid ego/geometry at a rolling anchor.
                    counts[split+'/geometry_rejected']+=1;g.write(json.dumps(dict(scenario_id=sid,cutoff=replay['scene']['manifest']['current_time_index'],split=split,source_digest=rm['source_digest'],error=str(e)))+'\n');geo=None
                if geo is not None:
                    births[split]+=len(geo['future_births_unmodelled']);occupancy[split+'/resource_anchors']+=int(geo['resource_id'] is not None)
                if geo is not None:
                    rich=enrich_geometry(geo);bounds=sampled_count_bounds({a['actor_id']:a['sampled_contact'] for a in geo['occupancy']}) if geo['occupancy'] else None;g.write(json.dumps(dict(raw=geo,derived=rich,count_bounds=bounds),allow_nan=False)+'\n')
                    for a in geo['occupancy']:
                        for v in a['sampled_contact']:occupancy[split+'/'+str(v)]+=1
                for r in rows_v3(replay):
                    f.write(json.dumps(r,allow_nan=False)+'\n');scene_rows[sid]+=1;ref=r['offline_reference'];y=support_outcome(ref['targets']['first_sampled_start']);age=r['inputs']['history']['stationary_age_lower_s'] or 0.;lead=bool(r['inputs']['leader_candidates']);sig=any(any(v is not None for v in p['samples']) for p in ref['signal_paths']);counts[f'{split}/outcome/{y}']+=1
                    for threshold in (.8,2.,3.):
                        if age>=threshold:counts[f'{split}/age>={threshold}/{y}']+=1
                    if lead:counts[f'{split}/leader/{y}']+=1
                    if sig:counts[f'{split}/signal/{y}']+=1
                    rev=any(any(a is True and b is False for a,b in zip(v,v[1:])) for v in [[x['opening_proxy'] if x is not None else None for x in p['samples']] for p in ref['leader_paths']]+[p['samples'] for p in ref['signal_paths']]);counts[f'{split}/reversal']+=int(rev)
                    # At most one per stratum per split, deterministic stream order.
                    strata=[f'outcome_{y}',f'long_wait_{y}' if age>=2 else '',f'leader_{y}' if lead else '',f'signal_{y}' if sig else '', 'reversal' if rev else '']
                    for st in strata:
                        name=split+'_'+st
                        if not st or name in samples:continue
                        samples[name]=r['digest'];(out/'samples'/f'{name}.json').write_text(json.dumps(r,indent=2,allow_nan=False));write_sample(r,replay,out/'samples'/f'{name}.png')
    if seen!=chosen:raise ValueError('incomplete manifest replay')
    if any(counts[s+'/clock_accepted']==0 for s in ('training','validation')):raise ValueError('no accepted clock anchors in one split; retain clock_review.jsonl')
    s=dict(scope='BOUNDED_REVIEW_NOT_TRAINING_AUTHORIZATION',clock_policy=POLICY,clock_sha256=file_sha(out/'clock_review.jsonl'),manifest_sha256=file_sha(manifest),scenes=dict(scenes),scene_ids=sorted(seen),rows_per_scene=dict(scene_rows),counts=dict(counts),future_birth_counts=dict(births),sampled_occupancy=dict(occupancy),tightening_applied=False,samples=samples,output_sha256=file_sha(out/'response_v3.jsonl'),geometry_sha256=file_sha(out/'geometry_review.jsonl'),training_allowed=False,formal_sc=False);(out/'summary.json').write_text(json.dumps(s,indent=2,allow_nan=False));return s
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--scenes-per-split',type=int,default=20);p.add_argument('--stride',type=int,default=10);a=p.parse_args();print(run(a.manifest,a.output,a.scenes_per_split,a.stride))
