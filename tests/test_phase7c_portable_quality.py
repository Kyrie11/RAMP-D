import sys,json,copy
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import prepare,file_sha
from export_raw_motion_evidence import actor_targets,run,audit
from audit_portable_scoped import ray_stats

def test_raw_motion_actual_time_and_partial():
    t=[0,.1,.21,.32,.43,.54,.65]
    a=[[0,0,0,0],None,[.7,0,1,0],[.8,0,1,0],None,None,None]
    q=actor_targets(a,t)['first_sampled_displacement'];assert q['allowed']==[False,True,True,False,False,False,False]
    b=[[0,0,2,0]]+[[i,0,1,0] for i in range(6)];r=actor_targets(b,t);assert r['terminal_recorded_speed_change']['drop_ge_1mps'] and r['last_window_path_speed']['mean_path_mps']==pytest.approx(5/.55)

def test_raw_full_roster_replay(tmp_path):
    from test_common_factual_feature_contract import fixture_source,BASE
    reader,decode,m=fixture_source(tmp_path);cache=tmp_path/'cache';prepare(m,cache,**BASE,reader=reader,decoder=decode,strict_geometry=True);out=tmp_path/'raw';z=run(cache,out,reader=reader,decoder=decode);assert z['rows']==2 and audit(out,cache=cache)['scenes']==2
    p=out/'rows.jsonl';rr=list(map(json.loads,p.open()));rr[0]['actors'][0]['targets']['terminal_recorded_speed_change']={'bad':True};rr[0]['digest']=canonical_digest({k:v for k,v in rr[0].items() if k!='digest'});p.write_text(''.join(json.dumps(r)+'\n' for r in rr));s=json.loads((out/'summary.json').read_text());s['rows_sha256']=file_sha(p);(out/'summary.json').write_text(json.dumps(s));
    with pytest.raises(ValueError,match='raw target mismatch'):audit(out)

def test_ray_zero_is_unknown_not_false(tmp_path):
    def make(a,n):
        r=dict(arm=a,step=0,time_s=0,family='f',target_hit_count=n,target_positive_hit=True if n else None,raw_sha256='same' if n else 'other',scope='SAMPLED_SEMANTIC_RETURN_COUNT_ONLY',detection=None,occlusion=None,free_space=None,training_allowed=False,online_allowed=False,formal_sc=False);r['digest']=canonical_digest(r);return r
    rows=[make('A',4),make('AA',4),make('B',0)];p=tmp_path/'rows.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows));assert ray_stats(tmp_path)['families']==1
    rows[2]['target_positive_hit']=False;rows[2]['digest']=canonical_digest({k:v for k,v in rows[2].items() if k!='digest'});p.write_text(''.join(json.dumps(r)+'\n' for r in rows));
    with pytest.raises(ValueError,match='ray return'):ray_stats(tmp_path)
