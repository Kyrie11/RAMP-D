#!/usr/bin/env python3
"""Generate an explicitly scoped synthetic finite-grid dataset, not WOMD or SC.
Every label independently verified; old inspected families excluded by seed AND
normalized world-content identity. Atomic output; no generic training grants."""
import argparse,json,sys,hashlib,os,shutil,tempfile
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.conditional_resource_teacher import solve_resource_game
from rampd_core.learning.resource_label_contract import independent_grid,option_diagnostics
from probe_conditional_resource_teacher import task


def read_history(sources):
    ids=set();content=set();files=[]
    for source in sources:
        p=source/'rows.jsonl';s=json.loads((source/'summary.json').read_text());sha=hashlib.sha256(p.read_bytes()).hexdigest()
        if sha!=s['sha256']:raise ValueError('history file hash')
        for line in p.open():
            r=json.loads(line);i=r['inputs'];
            if r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}):raise ValueError('history row hash')
            ids.add(r['family']);content.add(canonical_digest(i))
        files.append(sha)
    if not ids:raise ValueError('explicit historical roster required')
    return ids,content,files


def validate_target(r):
    W=r['inputs']['worlds'];H=r['inputs']['horizon'];actual=solve_resource_game(W,H)
    if canonical_digest(actual)!=canonical_digest(r['targets']):raise ValueError('teacher mismatch')
    vals=independent_grid(W,H)
    if vals!=[g['worst_completion'] for g in actual['grid']]:raise ValueError('independent deadline/completion oracle disagreement')
    if r['diagnostics']!=option_diagnostics(W,H):raise ValueError('option diagnostics mismatch')
    return actual


def export(out,sources,seed,train,val):
    if not 1<=train<=10000 or not 1<=val<=3000 or seed<0:raise ValueError('explicit bounded synthetic roster')
    ids,content,hashes=read_history(sources);out=out.resolve()
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix=out.name+'.partial-',dir=out.parent));stats=Counter();hist=Counter()
    try:
        p=tmp/'rows.jsonl'
        with p.open('x') as f:
            for k in range(train+val):
                i=seed+k;fam=f'resource_grid:{i}';W,H=task(i);inp=dict(worlds=W,horizon=H);fp=canonical_digest(inp)
                if fam in ids or fp in content:raise ValueError('historically used or duplicate task: '+fam)
                ids.add(fam);content.add(fp);split='training' if k<train else 'validation';target=solve_resource_game(W,H)
                r=dict(schema='rampd.exact_resource_pretraining.v1',family=fam,split=split,inputs=inp,targets=target,diagnostics=option_diagnostics(W,H),scoped_pretraining_allowed=split=='training',training_allowed=False,formal_sc=False,online_allowed=False)
                validate_target(r);r['digest']=canonical_digest(r);f.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');stats[split+'_viable_'+str(target['viability'])]+=1
                if target['deferral_grid'] is not None:hist[split+'/'+str(target['deferral_grid'])]+=1
        s=dict(scope='EXACT_SYNTHETIC_GRID_V_D_AND_SEARCH_PRETRAINING_ONLY',families=train+val,training_families=train,validation_families=val,seed_start=seed,grid_queries=(train+val)*13,counts=dict(stats),deferral_histogram=dict(hist),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),historical_source_sha256=hashes,history_completeness_not_verified=True,allowed_targets=['finite_task_viability','finite_latest_commit_grid','finite_completion_grid'],training_allowed=False,formal_sc=False,online_allowed=False,general_continuous_deferral_labels=0)
        if any(stats[split+'_viable_'+v]==0 for split in ('training','validation') for v in ('0','1')):raise ValueError('both classes required in each split; no promotion')
        (tmp/'summary.json').write_text(json.dumps(s,indent=2));os.rename(tmp,out);print(s);return s
    except Exception:
        # Keep partial evidence for inspection, never publish the final name.
        print('Unpublished partial directory:',tmp,file=sys.stderr);raise


def load_scoped(root):
    s=json.loads((root/'summary.json').read_text());p=root/'rows.jsonl'
    if s['scope']!='EXACT_SYNTHETIC_GRID_V_D_AND_SEARCH_PRETRAINING_ONLY' or hashlib.sha256(p.read_bytes()).hexdigest()!=s['sha256']:raise ValueError('scope or bytes')
    seen=set();content=set();rows=[];stats=Counter();hist=Counter()
    ntr,nva=s['training_families'],s['validation_families'];seed=s['seed_start']
    for line in p.open():
        r=json.loads(line);sp=r['split'];fp=canonical_digest(r['inputs'])
        if r['schema']!='rampd.exact_resource_pretraining.v1' or sp not in ('training','validation') or r['scoped_pretraining_allowed'] is not (sp=='training') or any(r[k] is not False for k in ('training_allowed','formal_sc','online_allowed')) or r['family'] in seen or fp in content or r['digest']!=canonical_digest({k:v for k,v in r.items() if k!='digest'}):raise ValueError('typed target identity/permission')
        k=len(rows);W,H=task(seed+k)
        if k>=ntr+nva or r['family']!=f'resource_grid:{seed+k}' or sp!=('training' if k<ntr else 'validation') or canonical_digest(dict(worlds=W,horizon=H))!=fp:raise ValueError('declared seed roster mismatch')
        seen.add(r['family']);content.add(fp);t=validate_target(r);stats[sp+'_viable_'+str(t['viability'])]+=1
        if t['deferral_grid'] is not None:hist[sp+'/'+str(t['deferral_grid'])]+=1
        rows.append(r)
    if len(rows)!=ntr+nva or len(rows)!=s['families'] or dict(stats)!=s['counts'] or dict(hist)!=s['deferral_histogram']:raise ValueError('dataset roster or summary')
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--historical-source',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed-start',type=int,required=True);p.add_argument('--training-families',type=int,default=128);p.add_argument('--validation-families',type=int,default=32);a=p.parse_args();export(a.output,a.historical_source,a.seed_start,a.training_families,a.validation_families)
