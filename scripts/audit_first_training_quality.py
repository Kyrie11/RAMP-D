#!/usr/bin/env python3
"""Reuse actual server evidence. Separate prefix targets and paired scene statistics.
No new authorization, no future truth in online input.
"""
import argparse,json,sys,collections
from pathlib import Path
from itertools import product
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.factual_dataset import file_sha
import numpy as np

def prefix_rows(rows):
    groups=collections.defaultdict(list)
    for r in rows:
        if r['scope']!='FIXED_CURVED_PREFIX_AND_TWO_TAIL_CANDIDATES' or r['formal_sc'] or r['general_deferral'] is not None or r['viability'] not in (-1,0,1):raise ValueError('scope')
        groups[r['family'],r['receipt'],r['deadline'],r['split']].append(r)
    family={};out=[]
    for (f,t,d,split),rs in sorted(groups.items()):
        if family.setdefault(f,split)!=split:raise ValueError('family overlap')
        expected=set(product(('upper','lower'),repeat=2)) if t==1 else {('upper','upper'),('lower','lower')}
        if len(rs)!=len(expected) or {tuple(r['choices']) for r in rs}!=expected:raise ValueError('finite roster incomplete')
        x=[v for i,v in enumerate(rs[0]['inputs']) if i not in (3,4)]
        if any([v for i,v in enumerate(r['inputs']) if i not in (3,4)]!=x for r in rs):raise ValueError('prefix mismatch')
        v=[r['viability'] for r in rs];target=1 if 1 in v else 0 if all(z==0 for z in v) else -1
        out.append(dict(family=f,split=split,receipt=t,deadline=d,inputs=x,viability=target,policy_bindings=[r['binding'] for r in rs],candidate_counts={str(k):v.count(k) for k in (-1,0,1)},scope='EXISTS_CERTIFIED_IN_COMPLETE_FIXED_TWO_TAIL_FINITE_CLASS',general_deferral=None,formal_sc=False,online_allowed=False))
    return out

def run(source,out):
    read=lambda p:json.loads((source/p).read_text());out.mkdir(parents=True,exist_ok=False)
    a=read('base_checkpoint_audit.json');b=read('factual_7_audit.json');old={r['scenario_id']:r for r in a['scenes']};new={r['scenario_id']:r for r in b['scenes']};v=np.asarray([r['cv_ADE_m']-r['top1_ADE_m'] for r in new.values()]);rng=np.random.default_rng(7);bs=rng.choice(v,(5000,len(v)),replace=True).mean(1)
    f={}
    for name in ('factual_7','factual_17','factual_27','factual_baseline_7'):
        r=read(name+'/training_report.json');h=file_sha(source/name/'weights.pt');
        if h!=r['weights_sha256']:raise ValueError('weight identity')
        f[name]=dict(weights_sha256=h,manifest=r['cache_manifest_sha256'],validation=r['checkpoint_validation'],training=r['checkpoint_training'],best_epoch=r['best_epoch'])
    methods={};paths=None
    for n in ('cheap','cv','base','persistent_pre','feedback','sc_work'):
        r=read('hard_'+n+'/summary.json');p=read('hard_'+n+'/root_policy.json');cur={w:x['path'] for w,x in p.items()};m=r['managed'];tim=collections.Counter()
        for s in m['stages']:tim.update(s['timing'])
        if paths is None:paths=cur
        methods[n]=dict(task_digest=r['task_digest'],same_paths_as_cheap=cur==paths,checks=m['checks'],integrations=m['integrations'],elapsed_s=m['elapsed_s'],candidate_verify_s=tim['candidate_verify_s'],final_verify_s=tim['final_verify_s'],proposal_s=tim['proposal_s'],integration_s=tim['integration_s'],selector_s=tim['selector_s'],completed=sum(e['completed'] for e in r['episodes']),suffix_checks=sum(s['checks'] for e in r['episodes'] for s in e['trace'][1:]),suffix_integrations=sum(s['integrations'] for e in r['episodes'] for s in e['trace'][1:]))
    lab=source/'scoped/task/labels.jsonl';t=read('scoped/task/summary.json')
    if file_sha(lab)!=t['label_sha256']:raise ValueError('task label identity')
    rows=prefix_rows(list(map(json.loads,lab.open())));dest=out/'prefix_labels.jsonl';dest.write_text(''.join(json.dumps(r)+'\n' for r in rows));counts=collections.Counter(f"{r['split']}:{r['viability']}" for r in rows)
    result=dict(scope='SERVER_REANALYSIS_NO_NEW_SAFETY_OR_TRAINING_AUTHORITY',factual=f,scene_comparison=dict(old_scenes=len(old),new_scenes=len(new),overlap=len(old.keys()&new.keys()),new_seed7_wins=int((v>0).sum()),ties=int((v==0).sum()),mean_scene_improvement_m=float(v.mean()),scene_bootstrap_95_m=np.quantile(bs,[.025,.975]).tolist(),note='scene-level paired CV comparison; not geographic independence'),hard=methods,prefix=dict(rows=len(rows),counts=dict(counts),source_sha256=file_sha(lab),labels_sha256=file_sha(dest)),formal_sc=False,physical_authorization=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.output))
