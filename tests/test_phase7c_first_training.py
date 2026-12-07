import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.learning.sc_work_pilot import features,fit,WorkRanker
from rampd_core.learning.finite_discovery_audit import exclusion_targets
import pytest


def test_work_teacher_masks_and_ranker_never_authorizes():
    t={'horizon':2,'worlds':{'a':{'observations':['A','SILENCE']},'b':{'observations':['B','SILENCE']}}};ws=('a','b');p=((0.,0.),(0.,0.));q=((0.,0.),(.1,0.));bank=(p,q);rem=tuple((w,x) for w in ws for x in bank);cheap=lambda w,p:0.
    v={('a',p):'PASS',('a',q):'FAIL',('b',p):'UNKNOWN',('b',q):'PASS'}
    targets=exclusion_targets(t,ws,bank,v,[]);rows=[]
    for z in targets:
        c=z['world'],z['path'];d=z['optimistic_before'];rows.append(dict(x=features(t,ws,c,rem,(),cheap),y=[z['discovery_progress'],z['physical_fail_witness_retired']/d,z['unknown_retired']/d]))
    m=fit(rows);r=WorkRanker(t,ws,cheap,m);assert r(rem,()) in rem;assert len(r.work)==1
    assert not m['formal_sc'] and not m['production_training_allowed'];bad=dict(m,formal_sc=True)
    with pytest.raises(ValueError,match='scope'):WorkRanker(t,ws,cheap,bad)
    # The unobserved verdict table never appears in the online feature call.
    assert features(t,ws,rem[0],rem,(),cheap)==rows[0]['x']


def test_review_reuse_exact_identity(tmp_path):
    import json
    from rampd_core.datasets.split_manifest import SCHEMA,geometry_coverage
    from rampd_core.datasets.factual_dataset import file_sha
    from rampd_core.datasets.review_reuse import reviewed_coverage
    row=lambda s,i:dict(split=s,scenario_id=s+str(i),record_sha256=f'{i+(1 if s=="training" else 100):064x}',shard=s+'/shard.tfrecord',record_index=i)
    a,b=row('training',0),row('validation',0);m=dict(schema=SCHEMA,scope='BOUNDED_OFFICIAL_DIRECTORY_PILOT',root=str(tmp_path),records=[a,b]);p=tmp_path/'old.json';p.write_text(json.dumps(m));src=tmp_path/'review';src.mkdir();files={}
    for n in ('geometry_signal.jsonl','raw_speed_drop.jsonl','raw_queue_context.jsonl'):
        f=src/n;f.write_text('');files[n]=file_sha(f)
    s=dict(raw_source_sha256=file_sha(p),raw_all_requested_records_accounted=True,geometry_admission=geometry_coverage(m,[a['scenario_id'],b['scenario_id']],[a['scenario_id'],b['scenario_id']],[]),output_sha256=files);(src/'summary.json').write_text(json.dumps(s));new=m|{'records':[a,b,row('training',1)]}
    covered,receipt=reviewed_coverage(new,p,src);assert covered=={a['scenario_id'],b['scenario_id']} and receipt['excluded_count']==2
    with pytest.raises(ValueError,match='changed'):reviewed_coverage(new|{'records':[a|{'record_index':9},b,row('training',1)]},p,src)
    (src/'geometry_signal.jsonl').write_text('bad')
    with pytest.raises(ValueError,match='byte binding'):reviewed_coverage(new,p,src)
