#!/usr/bin/env python3
"""Semantic cross-view checks on transported evidence; never grant training rights."""
import argparse,json,math,sys
from collections import Counter,defaultdict
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.rule_overlay import clock_bin_target
from audit_scoped_release import rows,demand

def projected_stats(d,roster=None):
    d=Path(d);s=json.loads((d/'summary.json').read_text());c=Counter();stats=Counter();groups=defaultdict(dict);families={};identities={};unique_marks={}
    expected={('A','B'):'EGO_CONTROL_ONLY',('CAUTIOUS_A','CAUTIOUS_B'):'EGO_CONTROL_ONLY',('NO_EVENT','A'):'EXTERNAL_RULE_ONLY'}
    for r in rows(d/'pairs.jsonl'):
        demand(r['schema']=='rampd.projected_paired_supervision.v1' and r['scope']=='PROJECTED_DECLARED_MECHANISM_REVIEW_ONLY' and r['digest']==canonical_digest({k:v for k,v in r.items() if k!='digest'}) and all(r[k] is False for k in ('training_allowed','online_allowed','formal_sc','real_world_training_allowed')),'projected row scope/digest')
        f=r['family_id'];split=r['split'];sha=r['spec_sha256'];names=tuple(r['arm_names']);ids=r['actor_ids'];resp=r['response_actor_ids'];H=len(r['paired_motion_mask']);dt=Q(str(r['dt_s']));
        demand(split in ('training','validation') and families.setdefault(f,(split,r['source_digest']))==(split,r['source_digest']) and identities.setdefault(sha,(f,split,r['source_digest'],r['cutoff'],ids,resp,H,dt))==(f,split,r['source_digest'],r['cutoff'],ids,resp,H,dt),'projected family/spec identity')
        if roster is not None:demand(roster.get(f)==(split,r['source_digest']),'projected/raw roster mismatch')
        demand(names in expected and r['intervention']==expected[names] and names not in groups[sha] and len(set(ids))==len(ids) and len(set(resp))==len(resp) and set(resp)<set(ids) and len(set(ids)-set(resp))==1 and dt>0 and H>0,'projected pair roster')
        groups[sha][names]=True;external=expected[names]=='EGO_CONTROL_ONLY';demand(r['external_event_invariance_mask'] is external and r['external_event_invariance_target'] is (True if external else None),'projected invariance permission')
        demand(len(r['arms'])==len(r['marks'])==2 and all(len(a)==H for a in r['arms']) and len(r['paired_position_delta_m'])==H,'projected horizon')
        for name,a,m in zip(names,r['arms'],r['marks']):
            demand(m['run']==name and all(m[k]==r[k] for k in ('family_id','split','source_digest','spec_sha256')) and m['domain']=='DECLARED_PROJECTED_MODEL_EVALUATION_ONLY' and m['physical_execution'] is None and m['continuous_occupancy'] is None and m['training_allowed'] is False and m['formal_sc'] is False and all(x is False for x in m['heads'].values()),'projected mark identity/scope')
            n=sum(x is not None for x in a);end=Q(m['observed_end_s'])
            # A terminal violation at tick H retains the last observation but is not a normal HORIZON stop.
            # The portable v1 mark lacks stop_reason: exact source replay checks that distinction.
            ctx=f'family={f} spec={sha} arm={name} H={H} n={n} end={end} complete={m["complete"]}'
            demand(0<=n<=H and end==n*dt and type(m['complete']) is bool and (not m['complete'] or n==H) and all(x is not None for x in a[:n]) and all(x is None for x in a[n:]),'projected censor suffix: '+ctx)
            occ=m['sampled_occupancy'];demand(len(occ)==n+1 and all(Q(x['t'])==k*dt and len(set(x['ids']))==len(x['ids']) and set(x['ids'])<=set(ids) for k,x in enumerate(occ)),'projected sampled occupancy marks')
            edges=m['clock_edges_s'];demand(Q(edges[0])==0 and all(Q(b)>Q(a) for a,b in zip(edges,edges[1:])),'projected clock bins')
            def clock(x):
                A=x['allowed'];demand(len(A)==len(edges) and all(type(b) is bool for b in A) and x['known']==any(A) and (x['kind']!='EXACT' or sum(A)==1) and (x['kind']!='UNKNOWN' or not any(A)),'projected mark mask')
            event=m['declared_event'];demand(event['exists'] is (name!='NO_EVENT'),'projected event presence');clock(event['onset']);clock(event['expiry']);demand(event['onset']['known']==event['expiry']['known']==event['exists'],'projected event clock presence')
            for k,x in enumerate(a[:n],1):
                demand(Q(x['t'])==k*dt and len(x['state'])==len(ids) and all(len(z)==3 and all(math.isfinite(v) for v in z) and z[1]>=0 and z[2]>0 for z in x['state']) and all(len(x[z])==len(ids) and all(type(v) is bool or (z=='local_blocked' and v is None) for v in x[z]) for z in ('occupancy','received','local_blocked')),'projected state/mask')
                demand(x['occupancy']==[i in occ[k]['ids'] for i in ids],'projected occupancy join')
            demand(all(set(m[k])==set(ids) for k in ('message_clock_evidence','declared_delivery_status','declared_delivery_target','local_detection_evidence')),'projected receiver roster')
            for i,mc in m['message_clock_evidence'].items():
                demand(i in ids,'projected receiver identity');clock(mc);status=m['declared_delivery_status'][i];target=m['declared_delivery_target'][i];demand(status in ('NO_EVENT','DECLARED_DELIVERY','DECLARED_NO_DELIVERY') and target==({'NO_EVENT':None,'DECLARED_DELIVERY':True,'DECLARED_NO_DELIVERY':False}[status]) and (status=='NO_EVENT')==(not event['exists']),'projected delivery semantics')
                if status!='DECLARED_DELIVERY':demand(mc['kind']=='UNKNOWN','projected absent receipt cannot be exact')
                if mc['kind']=='RIGHT_CENSORED':demand(mc==clock_bin_target(edges,kind='RIGHT_CENSORED',value=str(end)),'projected censor mark')
                ii=ids.index(i);rr=[k for k,x in enumerate(a[:n],1) if x['received'][ii]]
                if rr:
                    demand(status=='DECLARED_DELIVERY' and mc['kind']=='EXACT' and rr==list(range(rr[0],n+1)),'projected receipt sequence')
                    # First sampled receipt can lag true clock by up to one sample. Check its allowed bin intersects this interval (or initial state).
                    lo=(rr[0]-1)*dt;hi=rr[0]*dt;bins=[(Q(l),Q(h)) for l,h in zip(edges,edges[1:])]+[(Q(edges[-1]),None)]
                    demand(any(b and l<=hi and (h is None or h>lo) for b,(l,h) in zip(mc['allowed'],bins)),'projected receipt clock consistency')
                loc=m['local_detection_evidence'][i];hits=[k for k,x in enumerate(a[:n],1) if x['local_blocked'][ii]]
                if loc is not None:demand(Q(loc)==0 or bool(hits) and Q(loc)==hits[0]*dt,'projected first local cue')
                else:demand(not hits,'projected missing local cue')
            key=(sha,name);signature=canonical_digest(dict(arm=a,mark=m));fresh=key not in unique_marks;demand(unique_marks.setdefault(key,signature)==signature,'projected repeated arm differs')
            if fresh:
                stats[split+':unique_arms']+=1;stats['complete_arms']+=m['complete'];stats['censored_arms']+=not m['complete'];stats['full_sample_grid_arms']+=n==H;stats['truncated_sample_grid_arms']+=n<H;stats['terminal_noncompletion_at_horizon']+=n==H and not m['complete'];stats['event_present']+=m['declared_event']['exists'];stats['event_absent']+=not m['declared_event']['exists'];stats['sampled_ticks']+=n
                for v in m['declared_delivery_status'].values():stats['delivery:'+v]+=1
                for v in m['message_clock_evidence'].values():stats['receipt_clock:'+v['kind']]+=1
                for v in m['local_detection_evidence'].values():stats['local_cue_observed']+=v is not None
        a,b=r['arms'];m=r['paired_motion_mask'];demand(all(type(z) is bool for z in m),'projected mask type');
        for k,(x,y,known,delta) in enumerate(zip(a,b,m,r['paired_position_delta_m']),1):
            demand(known==(x is not None and y is not None),'projected pair mask')
            if known:
                want=[y['state'][ids.index(i)][0]-x['state'][ids.index(i)][0] for i in resp];demand(isinstance(delta,list) and len(delta)==len(want) and np.allclose(delta,want,rtol=0,atol=1e-10),'projected paired longitudinal effect')
                if external and k*dt<=Q('.4'):demand(x==y,'projected common prefix')
            else:demand(delta is None,'projected unknown delta must be null')
        if external:demand(r['marks'][0]['declared_event']==r['marks'][1]['declared_event'] and r['marks'][0]['declared_delivery_status']==r['marks'][1]['declared_delivery_status'],'projected external schedule differs')
        c[split+':'+r['intervention']]+=1;c['common_ticks']+=sum(m);c['unknown_ticks']+=H-sum(m);c['external_invariant_pairs']+=external
    for sha,g in groups.items():demand(set(g)==set(expected),'projected incomplete pair family')
    demand(len(groups)==s['source_pairs'] and dict(c)==s['counts'],'projected summary counts')
    return dict(counts=dict(c),coverage=dict(stats),families_by_split=dict(Counter(x[0] for x in families.values())),source_replay=False,scope='PORTABLE_PROJECTED_SEMANTICS_NOT_RAW_REPLAY')


def cross_factual_raw(root):
    root=Path(root);factual={r['scenario_id']:r for split in ('training','validation') for r in rows(root/'factual_views'/(split+'.jsonl'))};roster={};c=Counter();differences=[];max_clock=0.;max_speed=0.
    for r in rows(root/'raw_motion_evidence'/'rows.jsonl'):
        sid=r['scenario_id'];demand(sid not in roster,'raw scene duplicate');roster[sid]=(r['split'],r['source_digest']);f=factual.get(sid);demand(r['cache_admitted']==(f is not None),'raw/factual admission mismatch');c['raw_scenes']+=1
        if f is None:continue
        demand(roster[sid]==(f['split'],f['source_digest']),'raw/factual identity');t=np.array(r['actual_times_s']);dt=np.array(f['actual_dt']);demand(len(t)==len(dt)+1,'raw/factual horizon');max_clock=max(max_clock,float(np.max(np.abs(t[1:]-t[0]-dt))));demand(abs(t[0]-f['decision_time_s'])<1e-8 and np.allclose(t[1:]-t[0],dt,atol=1e-8,rtol=0),'raw/factual clock')
        by={a['actor_id']:a for a in r['actors']}
        for a in f['actors']:
            q=by.get(str(a['actor_id']));demand(q is not None,'cached actor absent from raw evidence');c['joined_actors']+=1
            for k in ('first_sampled_displacement','terminal_recorded_speed_change','last_window_path_speed'):
                x=a[k];y=q['targets'][k]
                if x is None:continue
                c[k+':compared']+=1
                if y is None:c[k+':raw_missing']+=1;differences.append((sid,a['actor_id'],k,'raw_missing'));continue
                if k=='first_sampled_displacement':
                    if x['allowed']!=y['allowed']:c[k+':disagreement']+=1;differences.append((sid,a['actor_id'],k,'allowed'))
                else:
                    keys=('initial_mps','terminal_mps','delta_mps') if k=='terminal_recorded_speed_change' else ('initial_mps','mean_path_mps','mean_chord_mps','duration_s');err=max(abs(x[z]-y[z]) for z in keys);max_speed=max(max_speed,err)
                    if x['drop_ge_1mps']!=y['drop_ge_1mps']:c[k+':disagreement']+=1;differences.append((sid,a['actor_id'],k,'drop'))
                    if err>1e-3:c[k+':numeric_gt_1mmps']+=1
    demand(set(factual)<=set(roster),'missing raw scene');return dict(counts=dict(c),max_clock_difference_s=max_clock,max_numeric_speed_field_difference=max_speed,disagreements=differences,scope='JOINED_OBSERVED_RAW_AND_CACHE_VIEWS_NO_NEW_TRAINING_RIGHTS'),roster

def run(root,out):
    x,roster=cross_factual_raw(root);p=projected_stats(Path(root)/'projected_views',roster);z=dict(raw_factual=x,projected=p,full_joint_training_allowed=False,formal_sc=False);Path(out).write_text(json.dumps(z,indent=2));return z
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.root,a.output))
