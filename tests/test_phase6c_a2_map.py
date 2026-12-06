"""Contract regressions for WOMD/AV2 static geometry, dynamic labels and leak guards."""
import json
import math
from pathlib import Path
from dataclasses import replace

import pytest

from rampd_core import (MapVertex, MapContractError, MapPrimitive, MapContext,
                        from_womd_scenario, from_av2_map_json,
                        parse_womd_scenario_proto, parse_av2_rows,
                        build_scene_forecast_sample, localize_scene)


class Obj:
    def __init__(self, **values):
        self.__dict__.update(values)

    def SerializeToString(self, *args, **kwargs):
        return json.dumps(self.__dict__, sort_keys=True,
                          default=lambda x: x.__dict__).encode()


def _womd():
    times = (0.0, .1, .2, .3)
    states = [Obj(valid=True, center_x=float(i), center_y=0., heading=0.,
                  velocity_x=1., velocity_y=0.) for i in range(4)]
    return Obj(scenario_id="w-map", timestamps_seconds=times, current_time_index=1,
               sdc_track_index=0, tracks=[Obj(id=5, object_type=1, states=states)],
               tracks_to_predict=[], objects_of_interest=[],
               map_features=[
                   Obj(id=11, lane=Obj(polyline=[Obj(x=0., y=0., z=0.),
                                                       Obj(x=10., y=0., z=0.)],
                                       exit_lanes=[12], entry_lanes=[],
                                       type=2, speed_limit_mph=25.)),
                   Obj(id=12, lane=Obj(polyline=[Obj(x=10., y=0., z=0.),
                                                       Obj(x=20., y=0., z=0.)],
                                       entry_lanes=[11], exit_lanes=[])),
                   Obj(id=13, crosswalk=Obj(polygon=[Obj(x=1.,y=2.), Obj(x=3.,y=2.),
                                                        Obj(x=3.,y=4.), Obj(x=1.,y=4.)]))
               ],
               dynamic_map_states=[
                   Obj(lane_states=[Obj(lane=11, state=4, stop_point=Obj(x=1.,y=0.))]),
                   Obj(lane_states=[Obj(lane=11, state=6, stop_point=Obj(x=1.,y=0.))]),
                   Obj(lane_states=[Obj(lane=11, state=4, stop_point=Obj(x=1.,y=0.))]),
                   Obj(lane_states=[Obj(lane=11, state=6, stop_point=Obj(x=1.,y=0.))]),
               ])


def _av2_map():
    return {"lane_segments": {"7": {
        "id": 7, "lane_type": "VEHICLE", "is_intersection": False,
        "right_lane_mark_type": "DASHED_WHITE", "left_lane_mark_type": "SOLID_WHITE",
        "left_lane_boundary": [{"x": 0., "y": 2., "z": 0.},
                               {"x": 10., "y": 2., "z": 0.}],
        "right_lane_boundary": [{"x": 0., "y": 0., "z": 0.},
                                {"x": 10., "y": 0., "z": 0.}],
        "predecessors": [], "successors": [8],
        "left_neighbor_id": None, "right_neighbor_id": 8,
    }}, "drivable_areas": {"9": {"id": 9, "area_boundary": [
        {"x": 0, "y": -1, "z": 0}, {"x": 10, "y": -1, "z": 0},
        {"x": 10, "y": 3, "z": 0}, {"x": 0, "y": 3, "z": 0},
    ]}}, "pedestrian_crossings": {"10": {"id": 10,
        "edge1": [{"x": 2, "y": -1, "z": 0}, {"x": 2, "y": 3, "z": 0}],
        "edge2": [{"x": 4, "y": -1, "z": 0}, {"x": 4, "y": 3, "z": 0}],
    }}}


def _av2_rows():
    return [dict(scenario_id="av-map", track_id="AV", object_type="VEHICLE",
                 object_category="UNSCORED_TRACK", timestep=i,
                 position_x=float(i), position_y=0., heading=0.,
                 velocity_x=1., velocity_y=0., observed=i <= 1,
                 start_timestamp=0, end_timestamp=200_000_000,
                 num_timestamps=3) for i in range(3)]


def test_womd_feature_geometry_types_topology_signal_enum():
    m = from_womd_scenario(_womd())
    assert m.complete_geometry
    assert m.coordinate_frame == "womd_global_xy"
    assert [(p.feature_id,p.kind) for p in m.primitives] == [
        ("11", "lane"), ("12", "lane"), ("13", "crosswalk")]
    assert m.primitives[0].successors == ("12",)
    assert m.primitives[1].predecessors == ("11",)
    assert m.primitives[2].geometry_type == "polygon"
    assert [s.state for s in m.signals] == [
        "LANE_STATE_STOP", "LANE_STATE_GO", "LANE_STATE_STOP", "LANE_STATE_GO"]
    assert all(s.visibility == "recorded_not_proven_observed" for s in m.signals)


def test_logged_future_signal_is_not_encoder_input_even_when_future_available():
    source = _womd()
    sample = build_scene_forecast_sample(parse_womd_scenario_proto(source).scene)
    assert len(sample.future_signal_targets) == 2
    assert len(sample.map_context_history.signals) == 2
    payload = sample.encoder_inputs
    assert "future_signal_targets" not in payload
    assert payload["static_map"].signals == ()
    assert len(payload["static_map"].primitives) == 3
    source.dynamic_map_states[2].lane_states[0].state = 6
    changed = build_scene_forecast_sample(parse_womd_scenario_proto(source).scene)
    assert changed.encoder_inputs["static_map"] == payload["static_map"]
    assert changed.map_context_history == sample.map_context_history
    assert changed.future_signal_targets != sample.future_signal_targets


def test_womd_test_does_not_expose_future_signals():
    scene = parse_womd_scenario_proto(_womd(), split="testing").scene
    sample = build_scene_forecast_sample(scene)
    assert sample.future_signal_targets == ()
    assert len(scene.online_view().map_context.signals) == 2
    assert "dynamic_map_states_digest" not in scene.online_view().manifest.metadata
    assert "dynamic_map_states" not in scene.online_view().map_metadata


def test_av2_map_archive_has_lane_polygons_and_crossing_correct_order():
    m = from_av2_map_json(_av2_map(), scenario_id="av-map")
    assert m.complete_geometry
    assert len(m.primitives) == 5
    lane = next(x for x in m.primitives if x.feature_id == "lane_segment:7")
    assert lane.geometry_type == "polygon"
    assert [(v.x, v.y) for v in lane.vertices] == [
        (0, 2), (10, 2), (10, 0), (0, 0)]
    assert lane.successors == ("lane_segment:8",)
    crossing = next(x for x in m.primitives if x.kind == "pedestrian_crossing")
    assert [(v.x, v.y) for v in crossing.vertices] == [
        (2, -1), (2, 3), (4, 3), (4, -1)]
    assert m.signals == ()  # AV2 Motion map has no controller timeline.


def test_av2_map_is_attached_and_localized_with_tracks(tmp_path: Path):
    p = tmp_path / "log_map_archive_av-map.json"
    p.write_text(json.dumps(_av2_map()))
    parsed = parse_av2_rows(_av2_rows(), map_file=p)
    scene = parsed.scene
    assert scene.map_context.complete_geometry
    assert scene.map_context.source_map_sha256 == parsed.map_content_sha256
    local = localize_scene(scene, origin_xy=(1., 0.), yaw_rad=math.pi/2)
    assert local.validate() == ()
    assert local.map_context.coordinate_frame == "local_xy"
    lane = next(x for x in local.map_context.primitives if x.feature_id == "lane_segment:7")
    assert lane.vertices[0].x == pytest.approx(2.)
    assert lane.vertices[0].y == pytest.approx(1.)
    # A second localization is relative to the already transformed positions.
    sample = build_scene_forecast_sample(local)
    assert sample.encoder_inputs["static_map"].coordinate_frame == "local_xy"


def test_womd_stop_point_transforms_exactly_with_map_and_ego():
    scene = parse_womd_scenario_proto(_womd()).scene
    new_scene = localize_scene(scene, origin_xy=(2., 1.), yaw_rad=0.)
    assert new_scene.map_context.signals[0].stop_point.x == -1.
    assert new_scene.map_context.signals[0].stop_point.y == -1.
    assert new_scene.map_context.coordinate_frame == new_scene.manifest.coordinate_frame


def test_unknown_map_features_mark_incomplete_not_fake_coordinates():
    src = _womd()
    src.map_features.append(Obj(id=99))
    m = from_womd_scenario(src)
    assert not m.complete_geometry
    assert m.primitives[-1].geometry_type == "missing"
    bad = from_av2_map_json({"lane_segments": {"7": {}}}, scenario_id="test")
    assert not bad.complete_geometry


def test_duplicate_map_id_nonfinite_and_mismatched_id_fail():
    src = _womd()
    src.map_features.append(src.map_features[0])
    with pytest.raises(MapContractError, match="duplicate"):
        from_womd_scenario(src)
    with pytest.raises(MapContractError, match="finite"):
        MapVertex(float("nan"), 2)
    bad = _av2_map()
    bad["lane_segments"]["7"]["id"] = 6
    with pytest.raises(MapContractError, match="disagree"):
        from_av2_map_json(bad, scenario_id="av-map")


def test_scene_map_frame_mismatch_fails_closed():
    scene = parse_womd_scenario_proto(_womd()).scene
    inconsistent = replace(scene, map_context=replace(scene.map_context,
                                                      coordinate_frame="local_xy"))
    assert "map_context:coordinate_frame_mismatch" in inconsistent.validate()


def test_map_polygon_geometry_is_not_formal_collision_certificate():
    m = from_av2_map_json(_av2_map(), scenario_id="av-map")
    assert not hasattr(m, "certified_safe")
    assert not hasattr(m, "formal_resource_permissions")


def test_online_view_does_not_expose_full_future_time_axis_in_metadata():
    source = _womd()
    scene = parse_womd_scenario_proto(source).scene
    obs = scene.online_view()
    assert obs.manifest.timestamps == (0., .1)
    assert "source_timestamps" not in obs.manifest.metadata
    assert not any(s.timestep > 1 for s in obs.map_context.signals)


def test_optional_proto_stop_point_presence_avoids_invented_zero_coordinate():
    class LaneState(Obj):
        def HasField(self, key):
            return False if key == "stop_point" else True

    src = _womd()
    src.dynamic_map_states[0].lane_states[0] = LaneState(
        lane=11, state=4, stop_point=Obj(x=0., y=0., z=0.))
    m = from_womd_scenario(src)
    assert m.signals[0].stop_point is None


def test_av2_official_numeric_track_category_maps_to_benchmark_targets():
    rows = _av2_rows()
    for row in rows:
        row['object_category'] = 3
        row['focal_track_id'] = 'AV'
    parsed = parse_av2_rows(rows)
    focal = parsed.scene.tracks[0]
    assert focal.track_id == 'AV'
    assert focal.is_focal and focal.to_predict
    assert focal.metadata['object_category'] == 'FOCAL_TRACK'
    # Explicit category fallback must work when focal_track_id isn't supplied.
    for row in rows:
        row.pop('focal_track_id')
    inferred = parse_av2_rows(rows)
    assert inferred.scene.manifest.metadata['focal_track_id_source'] == 'object_category'
    assert inferred.scene.tracks[0].to_predict


def test_av2_unknown_track_category_rejected_instead_of_erasing_score_mask():
    rows = _av2_rows()
    for row in rows:
        row['object_category'] = 8
    from rampd_core import RecordParseError
    with pytest.raises(RecordParseError, match='object_category'):
        parse_av2_rows(rows)


def _admission_fixture(tmp_path):
    """Actual parser + raw SHA checks on WOMD-shaped objects (no Waymo install)."""
    import hashlib
    from rampd_core.datasets.split_manifest import SCHEMA
    samples={}; rows=[]; payloads={}
    for split, names in [('training',('good-train','bad-xy','bad-poly','missing-map')),('validation',('good-val',))]:
        folder=tmp_path/split;folder.mkdir();path=folder/'part.tfrecord';path.touch();payloads[path]=[]
        for index,name in enumerate(names):
            src=_womd();src.scenario_id=name
            # Full 30-step forecast and a valid response rolling anchor.
            import copy
            src.timestamps_seconds=tuple(i*.1 for i in range(41));src.current_time_index=10
            src.tracks[0].states=[copy.deepcopy(src.tracks[0].states[0]) for _ in src.timestamps_seconds]
            src.dynamic_map_states=[copy.deepcopy(src.dynamic_map_states[i%4]) for i in range(41)]
            for st in src.tracks[0].states:st.length=4.;st.width=2.;st.height=1.
            for aid,v in [(20,0.),(21,2.)]:
                track=copy.deepcopy(src.tracks[0]);track.id=aid
                for st in track.states:st.center_x=1.;st.velocity_x=v
                src.tracks.append(track)
            if name=='bad-xy':src.map_features.append(Obj(id=39,road_edge=Obj(polyline=[Obj(x=3.,y=4.,z=0.),Obj(x=3.,y=4.,z=1.)])))
            if name=='bad-poly':src.map_features[-1].crosswalk.polygon=[Obj(x=0.,y=0.),Obj(x=1.,y=1.),Obj(x=2.,y=2.)]
            if name=='missing-map':src.map_features=[]
            raw=src.SerializeToString();samples[raw]=src;payloads[path].append(raw)
            rows.append(dict(split=split,scenario_id=name,shard=path.relative_to(tmp_path).as_posix(),record_index=index,record_sha256=hashlib.sha256(raw).hexdigest()))
    m=dict(schema=SCHEMA,scope='BOUNDED_OFFICIAL_DIRECTORY_PILOT',root=str(tmp_path),records=rows)
    return m,lambda path: iter(payloads[path]),samples.__getitem__


def test_womd_geometry_admission_continues_only_with_explicit_receipt(tmp_path):
    from rampd_core.datasets.split_manifest import stream_records,geometry_coverage
    m,reader,decoder=_admission_fixture(tmp_path)
    with pytest.raises(MapContractError,match='degenerate geometry for 39'):
        list(stream_records(m,reader=reader,decoder=decoder))
    rejected=[];records=list(stream_records(m,reader=reader,decoder=decoder,on_geometry_reject=rejected.append))
    ids={r['scene']['manifest']['scenario_id'] for r in records}
    assert ids=={'good-train','good-val'}
    assert [r['issues'][0]['reason'] for r in rejected]==['DEGENERATE_XY_GEOMETRY','INVALID_XY_POLYGON','INCOMPLETE_PARSED_MAP']
    assert rejected[0]['issues'][0]['feature_id']=='39' and rejected[0]['issues'][0]['unique_xy']==1
    receipt=geometry_coverage(m,{r['scenario_id'] for r in m['records']},ids,rejected)
    assert receipt['rejected_splits']=={'training':3,'validation':0}
    with pytest.raises(ValueError,match='roster'):geometry_coverage(m,receipt['requested_ids'],ids,rejected[:-1])
    # Raw-byte corruption is never swallowed as a geometry rejection.
    broken=dict(m,records=[dict(r) for r in m['records']]);broken['records'][1]['record_sha256']='a'*64
    with pytest.raises(ValueError,match='raw record changed'):
        list(stream_records(broken,reader=reader,decoder=decoder,on_geometry_reject=lambda r:None))


def test_womd_export_audit_replay_and_response_share_admission(tmp_path,monkeypatch):
    import sys,functools
    from rampd_core.datasets.split_manifest import stream_records
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import export_derived_supervision as export, audit_derived_review as audit, replay_derived_sample as replay, export_response_evidence as response
    m,reader,decoder=_admission_fixture(tmp_path);mp=tmp_path/'manifest.json';mp.write_text(json.dumps(m));out=tmp_path/'derived'
    for module in (export,replay,response):monkeypatch.setattr(module,'stream_records',functools.partial(stream_records,reader=reader,decoder=decoder))
    monkeypatch.setattr(sys,'argv',['export','--manifest',str(mp),'--all-raw','--queue-context','--output',str(out)]);export.main()
    s=json.loads((out/'summary.json').read_text());assert s['raw_all_requested_records_accounted'] and not s['raw_all_manifest_records'] and not s['raw_all_selected_records']
    assert s['raw']['scenes']==2 and len(s['geometry_admission']['rejected'])==3
    a=audit.run(out);assert a['scenes']==2 and a['geometry_admission']['rejected_splits']['training']==3
    r=replay.run(out,mp,2,check_direct=True);assert r['status']=='PASS' and r['geometry_admission_rechecked_rejections']==3 and r['direct_geometry']['compared_samples']>0
    res=tmp_path/'response';monkeypatch.setattr(sys,'argv',['response','--manifest',str(mp),'--rolling-stride','10','--output',str(res)]);response.main()
    rs=json.loads((res/'summary.json').read_text());assert rs['geometry_admission']==s['geometry_admission'] and rs['anchors']==2
    assert (res/'response_v2.jsonl').stat().st_size>0
    # An unaccounted rejection must not become an apparently complete label set.
    s['geometry_admission']['rejected'].pop();(out/'summary.json').write_text(json.dumps(s))
    with pytest.raises(ValueError,match='roster'):audit.run(out)
    with pytest.raises(ValueError,match='roster'):replay.run(out,mp,2)


def test_lane_broad_phase_exact_equivalence(tmp_path):
    import copy,random
    from rampd_core.datasets.public_map_context import map_relations
    from rampd_core.datasets.split_manifest import canonical_digest
    src=_womd();r=parse_womd_scenario_proto(src).to_dict();scene=r['scene'];mc=scene['map_context'];rng=random.Random(18)
    mc['primitives']=list(mc['primitives']);scene['tracks']=list(scene['tracks']);lane=mc['primitives'][0]
    for i in range(120):
        p=copy.deepcopy(lane);p['feature_id']=str(1000+i);x=rng.uniform(-100,100);y=rng.uniform(-100,100)
        p['vertices']=[dict(x=x+j*.8,y=y+j*.13,z=0.) for j in range(30)];mc['primitives'].append(p)
    # Exact threshold, endpoint and tie cases must keep original sorting/digest.
    for i,(x,y) in enumerate([(0.,4.),(0.,-4.),(10.,4.),(0.,4.00000000001),(0.,3.99999999999),(10000001.,0.)]):
        t=copy.deepcopy(scene['tracks'][0]);t['track_id']=str(900+i);st=t['states'][scene['manifest']['current_time_index']];st['x']=x;st['y']=y;scene['tracks'].append(t)
    assert canonical_digest(map_relations(r))==canonical_digest(map_relations(r,_broad_phase=False))
