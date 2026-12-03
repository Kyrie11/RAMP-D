"""Explicitly scoped diagnostic training adapters. No authorization promotion.
Only features available in the declared finite support / candidate query are
used; raw evidence rows and realized labels are never encoder inputs.
"""
from fractions import Fraction as Q
from pathlib import Path
import json,hashlib,math
from collections import Counter
import torch
from ..datasets.split_manifest import canonical_digest


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def finite_features(source):
    """Known *hypothesis roster* of the finite game, not realized world.
    Route clocks here are declared support parameters, NOT WOMD oracle inputs.
    """
    t=Q(source['time']);task=source['source']['task'];worlds=source['source']['worlds'];indices=source['support']
    if not indices or len(set(indices))!=len(indices) or any(type(i)!=int or not 0<=i<len(worlds) for i in indices):raise ValueError('finite roster')
    B=[worlds[i] for i in indices];T=Q(task['deadline']);n=len(B)
    if t<0 or T<t:raise ValueError('finite clock')
    f=[float(t)/12,float(T-t)/12,n/4,float(source['observation']==['SILENCE'])]
    for name in ('A','B','COMMON'):
        rs=[r for w in B for r in w['routes'] if r['name']==name]
        if len(rs)>n:raise ValueError('duplicate route')
        f.extend([float(name in task['allowed_routes']),len(rs)/n])
        for key in ('open','close','traversal','tail'):
            vals=[float(Q(r[key])-(t if key in ('open','close') else 0))/12 for r in rs]
            f.extend([min(vals,default=0.),max(vals,default=0.)])
    return f


def load_finite_smoke(root):
    root=Path(root);s=json.loads((root/'summary.json').read_text());p=root/'evidence.jsonl'
    if s['scope']!='HETEROGENEOUS_SMOKE_REVIEW_NOT_PRODUCTION_OR_TRAINING' or sha(p)!=s['output_sha256'] or s['training_allowed'] is not False:raise ValueError('scope/hash')
    rows=[];counts=Counter();family_split={};seen=set();total=0;observed_targets=Counter()
    for line in p.read_text().splitlines():
        r=json.loads(line);d=r.pop('digest');total+=1
        if canonical_digest(r)!=d or r['schema']!='rampd.scoped_smoke.v1' or any(r[k] is not False for k in ('formal_sc','training_allowed','online_allowed')):raise ValueError('review record identity')
        if (r['source_sha256'],r['source_row']) in seen:raise ValueError('duplicate source row')
        seen.add((r['source_sha256'],r['source_row']));observed_targets.update(r['targets'].keys())
        if r['scope']!='DECLARED_ROLLING_SAFE_WAIT_CELL':
            counts.update('masked:'+k for k in r['targets']);continue
        x=r['source'];identity=x.pop('digest');valid=canonical_digest(x)==identity;x['digest']=identity
        if not valid or r['family']!='finite:'+x['family'] or x['split'] not in ('training','validation'):raise ValueError('finite identity')
        split=x['split'];fam=r['family']
        if family_split.setdefault(fam,split)!=split:raise ValueError('family split leakage')
        y=r['targets'];v=y['finite_task_viability']['value'];wait=y.get('finite_forced_wait_grid_point',{}).get('value');raw=x['targets']
        if type(v)!=int or v not in (0,1) or v!=raw['task_viability'] or wait!=raw['latest_forced_wait_grid_point'] or (wait is not None and (not v or Q(wait)<Q(x['time']) or Q(wait)>Q(x['source']['task']['deadline']))):raise ValueError('finite label mismatch')
        if y['finite_task_viability']['objective']!='viability' or wait is not None and y['finite_forced_wait_grid_point']['objective']!='deadline':raise ValueError('target route')
        rows.append(dict(family=fam,split=split,features=finite_features(x),viability=v,wait_remaining=None if wait is None else float(Q(wait)-Q(x['time'])),scope='DECLARED_FINITE_WAIT_NOT_GENERAL_DEFERRAL'))
        counts['finite_viability']+=1;counts['finite_wait']+=wait is not None;counts['masked:finite_critical_roles']+=1
    if total!=s['rows'] or dict(observed_targets)!=s['target_counts']:raise ValueError('summary counts')
    return rows,dict(counts)


def finite_batch(rows,split):
    a=[r for r in rows if r['split']==split]
    if not a:raise ValueError('empty split')
    return dict(x=torch.tensor([r['features'] for r in a],dtype=torch.float32),v=torch.tensor([r['viability'] for r in a],dtype=torch.float32),wait=torch.tensor([0. if r['wait_remaining'] is None else r['wait_remaining'] for r in a],dtype=torch.float32),wait_mask=torch.tensor([r['wait_remaining'] is not None for r in a],dtype=torch.bool),families=[r['family'] for r in a])
