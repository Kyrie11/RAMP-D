#!/usr/bin/env python3
"""Raw-bound sampled crosswalk contact review of existing factual checkpoints.
The raw crosswalk is a geometric evaluation region, not a traffic permission.
No future labels select a world, resource or inference actor roster."""
import argparse,copy,hashlib,json,math,sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
import numpy as np
from shapely.geometry import Polygon,Point
from rampd_core.datasets.factual_dataset import cache_metadata
from rampd_core.datasets.split_manifest import stream_records,canonical_digest
from rampd_core.datasets.feature_contract import build_features
from rampd_core.datasets.collate import collate
from rampd_core.datasets.derived_supervision import raw_geometry_labels
from rampd_core.learning.persistent_actor_modes import PersistentActorModes
from rampd_core.learning.joint_response_rollout import JointResponseRollout
from rampd_core.learning.sampled_joint_worlds import sample_joint_assignments
from rampd_core.learning.task_world_selection import sampled_resource_events,resource_event_mass
from rampd_core.learning.resource_partial_labels import transition_support,cdf_brier_bounds
from probe_persistent_actor_modes import setup
from audit_persistent_world_expansion import bind


def score_events(events,weights,truth,*,mass=None):
    """For complete raw sampled traces only. Bin0 = no observed transition."""
    a=resource_event_mass(events,weights,0.) if mass is None else mass;out=[]
    for key,ref in truth.items():
        q=a[key];H=len(ref)-1;ent=next((j for j,(x,y) in enumerate(zip(ref,ref[1:]),1) if not x and y),0);ext=next((j for j,(x,y) in enumerate(zip(ref,ref[1:]),1) if x and not y),0)
        row=dict(key=key,initial_truth=ref[0],enter_truth=ent,release_truth=ext,occupied_end_truth=ref[-1],sampled_contact_truth=ref,
                 occupancy_prob=[z[0] for z in q['sampled_occupied']],enter_cdf=[z[0] for z in q['entered_by']],release_cdf=[z[0] for z in q['released_by']]);out.append(row)
    return out


def aggregate(rows):
    if not rows:return dict(rows=0)
    out=dict(rows=len(rows),initial_brier=float(np.mean([(r['occupancy_prob'][0]-r['initial_truth'])**2 for r in rows])),occupancy_brier=float(np.mean([np.mean((np.array(r['occupancy_prob'][1:])-np.array(r['sampled_contact_truth'][1:]))**2) for r in rows])))
    for name in ('enter','release'):
        p=np.array([r[name+'_cdf'] for r in rows]);y=np.array([r[name+'_truth'] for r in rows]);H=p.shape[1];truth=(y[:,None]>0)&(y[:,None]<=np.arange(1,H+1));pred=p[:,-1]>=.5;real=y>0
        out[name]=dict(positive=int(real.sum()),brier=float(np.mean((p[:,-1]-real)**2)),cdf_brier=float(np.mean((p-truth)**2)),false_positive=int((pred&~real).sum()),false_negative=int((~pred&real).sum()))
    return out


@torch.no_grad()
def run(a):
    if a.limit<1 or a.draws<1 or not 0<a.actor_radius<=100:raise ValueError('review budget')
    torch.set_num_threads(1);a.fixture=False
    sets,base,family,binding,cache_sha,gate=setup(a);m0=json.loads((a.persistent_run/'summary.json').read_text());model=PersistentActorModes(copy.deepcopy(base),local_modes=m0['local_modes'],motion_basis=m0.get('motion_basis','legacy_additive'));_,e,h=bind(model,a.persistent_run,a.kind,a.seed,binding,cache_sha);adapter=JointResponseRollout(copy.deepcopy(base));_,_,h2=bind(adapter,a.feedback_run,a.feedback_kind,a.seed,binding,cache_sha)
    base.eval();manifest,summary,_=cache_metadata(a.cache);cohort={r['scenario_id']:r for r in sets['validation'][:a.limit]};allrows={k:[] for k in ('base','sample_pre','sample_post','logged_xy_pose_proxy')};counts=Counter();scene_rows=[];seen=set();partial=[]
    for raw in stream_records(manifest,selected_ids=set(cohort)):
        sid=raw['scene']['manifest']['scenario_id'];r=cohort[sid];seen.add(sid);again=build_features(raw,**summary['settings']);expected={k:v for k,v in r.items() if k!='training_allowed'}
        if canonical_digest(again)!=canonical_digest(expected):raise ValueError('raw/cache feature replay mismatch '+sid)
        b=collate([r]);x,c=b['inputs'],b['candidate'];H=c.shape[1];g=raw_geometry_labels(raw,horizon=H)
        if g['source_digest']!=r['source_digest'] or g['cutoff']!=r['context']['decision_time_s'] or len(g['sample_times'])!=H+1 or not np.allclose(np.array(g['sample_times'][1:])-g['cutoff'],r['targets']['actual_dt'],atol=1e-8,rtol=0):raise ValueError('raw geometry/clock binding')
        counts['all_scene_dropped_actor_roster']+=r['stats']['actors_dropped'];counts['all_scene_future_births_unmodelled']+=r['stats']['future_births_unmodelled']
        if g['resource_id'] is None:counts['no_crosswalk']+=1;continue
        origin=r['frame']['origin'];yaw=r['frame']['yaw'];cs,ss=math.cos(yaw),math.sin(yaw);poly=[(cs*(p[0]-origin[0])+ss*(p[1]-origin[1]),-ss*(p[0]-origin[0])+cs*(p[1]-origin[1])) for p in g['resource_polygon']];region=Polygon(poly);rid=str(g['resource_id']);polys={rid:poly}
        actors=[i for i in range(1,len(r['actor_ids'])) if region.distance(Point(*r['inputs']['history'][i][-1][:2]))<=a.actor_radius];counts['query_actors']+=len(actors);counts['dropped_actor_roster']+=r['stats']['actors_dropped'];counts['future_births_unmodelled']+=r['stats']['future_births_unmodelled']
        if not actors:counts['no_query_actors']+=1;continue
        # All inference precedes offline complete-case selection.
        basepred=base(x,c);p=model(x,c,feature_groups=e['groups']);prop,sample=sample_joint_assignments(p,draws=a.draws,seed=a.sample_seed+int(hashlib.sha256(sid.encode()).hexdigest()[:8],16));rr=adapter.refine_worlds(x,c,prop)
        if rr['assignments']!=sample['assignments']:raise ValueError('draw identity/order')
        pre=torch.stack([z['xy'] for z in prop['worlds']])[None];preds={'base':(basepred['xy'],basepred['logits'][0].double().softmax(-1).tolist()),'sample_pre':(pre,sample['empirical_weights']),'sample_post':(rr['xy'],sample['empirical_weights'])}
        events={k:(sampled_resource_events(xy,x,polys,actors,heading_policy=a.heading_policy),w) for k,(xy,w) in preds.items()};truth={};rawbits={q['actor_id']:q['sampled_contact'] for q in g['occupancy']};eligible=[]
        for i in actors:
            v=rawbits.get(str(r['actor_ids'][i]));key=f'resource:{rid}:{i}'
            if v is None or len(v)!=H+1 or any(t is None for t in v) or not bool(b['valid'][0,i].all()):counts['incomplete_truth']+=1;continue
            truth[key]=v;eligible.append(i)
        # Preserve individually known contact samples even when the whole
        # window is ambiguous. First transition uses all admissible completions.
        masses={k:resource_event_mass(ev,w,0.) for k,(ev,w) in events.items()}
        for k,mass in masses.items():
            for i in actors:
                key=f'resource:{rid}:{i}';bits=rawbits.get(str(r['actor_ids'][i]),[None]*(H+1));q=mass[key]
                if len(bits)!=H+1:raise ValueError('partial geometry roster')
                z=dict(model=k,scene=sid,source_digest=r['source_digest'],actor_id=str(r['actor_ids'][i]),resource_id=rid,sampled_contact_truth=bits,known_future=sum(b is not None for b in bits[1:]),occupancy_prob=[x[0] for x in q['sampled_occupied']])
                for name,field in [('enter','entered_by'),('release','released_by')]:
                    allowed=transition_support(bits,name);cdf=[x[0] for x in q[field]];z[name+'_allowed']=allowed;z[name+'_cdf']=cdf;z[name+'_cdf_brier_bounds']=cdf_brier_bounds(cdf,allowed)
                partial.append(z)
        counts['complete_truth']+=len(eligible);counts['resource_scenes']+=1
        if not truth:continue
        # Isolate pose-proxy error: actual logged xy, same heading policy.
        events['logged_xy_pose_proxy']=(sampled_resource_events(b['target'][:,None],x,polys,eligible,heading_policy=a.heading_policy),[1.])
        for k,(v,w) in events.items():
            scored=score_events(v,w,truth,mass=masses.get(k))
            for z in scored:z.update(scene=sid,source_digest=r['source_digest'],resource_id=rid)
            allrows[k].extend(scored)
    if seen!=set(cohort):raise ValueError('raw scene roster incomplete')
    a.output.mkdir(parents=True,exist_ok=False);pp=a.output/'partial_actor_rows.jsonl';pp.write_text(''.join(json.dumps(z,allow_nan=False)+'\n' for z in partial));p=a.output/'actor_rows.jsonl';p.write_text(''.join(json.dumps(dict(model=k,**z),allow_nan=False)+'\n' for k,rr in allrows.items() for z in rr));report=dict(scope='FACTUAL_SAMPLED_CROSSWALK_CONTACT_REUSED_DEV_NOT_PERMISSION_OR_CAUSAL',counts=dict(counts),models={k:aggregate(rr) for k,rr in allrows.items()},scenes=len(seen),draws=a.draws,heading_policy=a.heading_policy,checkpoints=dict(base=binding,persistent=h,feedback=h2),actor_rows_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),partial_actor_rows_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),partial_rows=len(partial),training_allowed=False,online_allowed=False,formal_sc=False);(a.output/'summary.json').write_text(json.dumps(report,indent=2));print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('cache','original-cache','run','persistent-run','feedback-run','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--limit',type=int,default=10);p.add_argument('--draws',type=int,default=32);p.add_argument('--sample-seed',type=int,default=11);p.add_argument('--seed',type=int,default=7);p.add_argument('--kind',default='local_response');p.add_argument('--feedback-kind',default='geometry_joint_response');p.add_argument('--actor-radius',type=float,default=30.);p.add_argument('--heading-policy',choices=('anchor','velocity_proxy'),default='velocity_proxy');run(p.parse_args())
