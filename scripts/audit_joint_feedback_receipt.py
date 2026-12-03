#!/usr/bin/env python3
"""Review a Phase7BF report's matched V3 paths and frozen base checkpoint tensors.
Does not authenticate original cache bytes absent from the report archive."""
import argparse,json,sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch,numpy as np
from rampd_core.datasets.factual_dataset import file_sha


def audit(root):
    j=json.loads((root/'joint_feedback/summary.json').read_text());b=json.loads((root/'joint_v3_base/summary.json').read_text());a=json.loads((root/'joint_v3_adapter/summary.json').read_text())
    for k in ('base_sha256','v3_checkpoint_sha256','v3_label_sha256','checkpoint_training_source'):
        if a[k]!=b[k]:raise ValueError('pair source identity')
    if b['base_sha256']!=j['base_binding']:raise ValueError('base identity')
    x=list(map(json.loads,(root/'joint_v3_base/rows.jsonl').open()));y=list(map(json.loads,(root/'joint_v3_adapter/rows.jsonl').open()));key=lambda r:(r['scene'],r['actor'],r['source_label_digest'])
    if not x or list(map(key,x))!=list(map(key,y)) or len({key(r) for r in x})!=len(x) or len(x)!=b['counts']['matched'] or len(x)!=a['counts']['matched']:raise ValueError('matched roster')
    p=np.asarray([r['mode_weights'] for r in x]);q=np.asarray([r['mode_weights'] for r in y]);v=np.asarray([r['path_bins'] for r in x]);w=np.asarray([r['path_bins'] for r in y]);g=np.asarray([r['mixed_conditional_mass'] for r in x]);h=np.asarray([r['mixed_conditional_mass'] for r in y]);scene={}
    for r in x:
        if r['scene'] in scene and scene[r['scene']]!=r['mode_weights']:raise ValueError('scene-level prior changed across actors')
        scene[r['scene']]=r['mode_weights']
    sp=np.array(list(scene.values()));ent=-(sp*np.log(np.maximum(sp,1e-300))).sum(1)
    for z in (p,q,g,h):
        if not np.isfinite(z).all() or (z<0).any() or not np.allclose(z.sum(1),1,atol=2e-6):raise ValueError('probability')
    if not np.array_equal(p,q):raise ValueError('base scene prior changed')
    state=None;count=0
    for r in j['results']:
        ck=root/'joint_feedback'/f"{r['kind']}_{r['seed']}.pt"
        if file_sha(ck)!=r['checkpoint_sha256']:raise ValueError('adapter hash')
        if r['checkpoint_sha256']==a['adapter_sha256']:count+=1
        z={k:t for k,t in torch.load(ck,map_location='cpu',weights_only=True).items() if k.startswith('base.')}
        if not z or state is not None and (set(z)!=set(state) or any(not torch.equal(z[k],state[k]) for k in z)):raise ValueError('base parameters differ')
        state=z
    if count!=1:raise ValueError('evaluated adapter not uniquely bound')
    metrics=('ADE','joint_minADE','start_ADE','NLL','AP','Brier');means={k:{m:statistics.mean(r[m] for r in j['results'] if r['kind']==k) for m in metrics} for k in sorted({r['kind'] for r in j['results']})}
    return dict(scope='UPLOADED_REPORT_PAIR_AUDIT_NOT_RAW_CACHE_REPLAY',base_binding=j['base_binding'],base_parameters_exact_across_adapters=len(state),counts=j['counts'],means=means,matched=len(x),scenes=len(scene),modes=p.shape[1],effective_scene_modes=float(np.exp(ent).mean()),max_scene_weight_mean=float(sp.max(1).mean()),max_scene_weight_over_99=int((sp.max(1)>.99).sum()),all_modes_no_hit=int((v==0).all(1).sum()),one_unique_bin=int(sum(len(set(t))==1 for t in v)),changed_actor_bins=int((v!=w).any(1).sum()),changed_mode_bins=int((v!=w).sum()),changed_hit_event=int(((v>0)!=(w>0)).any(1).sum()),conditional_hit_mean_abs_change=float(np.abs(g[:,0]-h[:,0]).mean()),base_paired_brier=b['paired_brier_delta_gru_vs_atoms'],adapter_paired_brier=a['paired_brier_delta_gru_vs_atoms'],original_cache_bytes_present=False,formal_sc=False,training_allowed=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=audit(a.source)
    with a.output.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
    print(r)
