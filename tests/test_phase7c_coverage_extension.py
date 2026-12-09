import json
from fractions import Fraction as Q
import pytest
from report_model_independent_release import sample_file
from produce_sumo_coverage_roster import plan
from export_native_constraint_sensitivity import transform
from rampd_core.learning.supervision_source_policy import receipt, compare_available_receipts
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.common_supervision_access import common_delivered_lidar_input


def test_deterministic_bounded_strata(tmp_path):
    p=tmp_path/'rows.jsonl';p.write_text(''.join(json.dumps(dict(split=s,mechanism=m,k=i))+'\n' for s in ('training','validation') for m in ('turn','merge') for i in range(10)))
    a,b=sample_file(p,'mechanisms',2,7,100000);assert len(a)==8 and b['rows']==40 and a==sample_file(p,'mechanisms',2,7,100000)[0]
    assert sample_file(p,'mechanisms',2,7,1)[1]['budget_skipped']==8


def test_roster_geometry_holdout():
    r=plan();assert len(r)==30 and len({x['seed'] for x in r})==30
    a={x['angle_deg'] for x in r if x['split']=='training'};b={x['angle_deg'] for x in r if x['split']=='validation'};assert a.isdisjoint(b)
    assert len([x for x in r if x['split']=='training'])==18


def test_constraint_transfer_exact():
    a=transform({'road':{'value':.75,'unit':'m'},'friction_slack':{'value':.75,'unit':'1'}},{'road':'-1'},'1/5')
    assert Q(a['road']['lower_exact'])==Q(-1,4)
    assert Q(a['friction_slack']['lower_exact'])==1-Q(1,4)*(Q.from_float(.4)/Q(1,5))**2


def test_source_permission_receipt():
    c={'sources':[dict(kind='factual',permission='EXISTING_FACTUAL_CACHE_RIGHTS_ONLY',online_allowed=False,summary_sha256='x',files={}),dict(kind='projected',permission='REVIEW_ONLY',online_allowed=False,summary_sha256='y',files={})]};c['digest']=canonical_digest(c)
    a=receipt(c,['factual']);assert compare_available_receipts(a,a)
    with pytest.raises(ValueError):receipt(c,['projected'])
    with pytest.raises(ValueError):common_delivered_lidar_input({'measured_timestamp_s':1},b'',packet_receipt_s=2,observed_by_s=1.5,episode_origin_s=0)


def test_preparation_exact_full_roster(tmp_path):
    from export_preparation_deferral_views import run
    s=run(tmp_path/'out');assert s['rows']==720
