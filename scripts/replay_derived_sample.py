#!/usr/bin/env python3
"""Strict JSON-value raw regeneration, with diagnostic failure receipts.
Install as scripts/replay_derived_sample.py in RAMP-D. No source labels are changed.
"""
import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from rampd_core.datasets.split_manifest import stream_records, validate_manifest, geometry_coverage
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.derived_supervision import (
    raw_geometry_labels, raw_sampled_speed_rows, raw_queue_context_rows,
)

NAMES = ('geometry_signal', 'raw_speed_drop', 'raw_queue_context')
SCOPE = 'SAMPLED_RAW_REGENERATION_SAME_FORMULAS_NOT_INDEPENDENT_GEOMETRIC_ORACLE'


def canonical_json(value):
    # Same JSON encoding used by canonical_digest. Tuple/list are equivalent
    # JSON arrays; array order, numbers, booleans, null and all fields remain strict.
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def differences(old, new, limit=12):
    """Exact JSON differences with JSON-pointer paths; no rounding/tolerance."""
    old, new = json.loads(canonical_json(old)), json.loads(canonical_json(new))
    out = []
    def emit(path, kind, a, b):
        out.append(dict(path=path or '/', kind=kind, stored=a, regenerated=b))
    def preview(x):
        if isinstance(x, (dict, list)):
            return dict(container=type(x).__name__, length=len(x))
        return x
    def walk(a, b, path):
        if len(out) >= limit:
            return
        if type(a) is not type(b):
            emit(path, 'type', preview(a), preview(b)); return
        if isinstance(a, dict):
            for key in sorted(a.keys() | b.keys()):
                if len(out) >= limit: break
                p = path + '/' + key.replace('~', '~0').replace('/', '~1')
                if key not in a: emit(p, 'missing_in_stored', None, preview(b[key]))
                elif key not in b: emit(p, 'missing_in_regenerated', preview(a[key]), None)
                else: walk(a[key], b[key], p)
        elif isinstance(a, list):
            if len(a) != len(b): emit(path, 'array_length', len(a), len(b))
            for i, (x, y) in enumerate(zip(a, b)):
                if len(out) >= limit: break
                walk(x, y, path + '/' + str(i))
        elif canonical_json(a) != canonical_json(b):
            emit(path, 'value', a, b)
    walk(old, new, '')
    return out


def direct_geometry(record, row):
    """Differential contact check: no AABB and no prepared polygon.
    Shares normalized raw footprints and selected resource with current code;
    not an independent geometry oracle or a continuous-clearance certificate.
    """
    from shapely.geometry import Polygon
    if row['resource_id'] is None:
        return 0, []
    poly = Polygon(row['resource_polygon'])
    scene = record['scene']; k = scene['manifest']['current_time_index']
    n = len(row['sample_times']); tracks = {str(t['track_id']): t for t in scene['tracks']}
    compared = 0; diffs = []
    for a in row['occupancy']:
        aid = a['actor_id']
        for j, (s, actual) in enumerate(zip(tracks[aid]['states'][k:k+n], a['sampled_contact'])):
            if not s['valid'] or any(s.get(z) is None or not math.isfinite(s[z]) for z in ('x','y','heading','length','width')) or s['length'] <= 0 or s['width'] <= 0:
                direct = None
            else:
                c, si = math.cos(s['heading']), math.sin(s['heading'])
                L, W = s['length']/2, s['width']/2
                vertices = [(s['x']+c*x-si*y, s['y']+si*x+c*y) for x,y in ((-L,-W),(L,-W),(L,W),(-L,W))]
                direct = bool(poly.intersects(Polygon(vertices)))
            compared += 1
            if direct is not actual:
                diffs.append(dict(actor_id=aid, sample_index=j, timestamp=row['sample_times'][j], direct=direct, optimized=actual))
    return compared, diffs


def run(source, manifest, n=20, seed=7, *, scenario_ids=None, check_direct=False,reuse_reviewed_manifest=None,reuse_reviewed_source=None):
    if n < 2: raise ValueError('sample size')
    s = json.loads((source/'summary.json').read_text()); m = json.loads(manifest.read_text())
    validate_manifest(m)
    manifest_sha = file_sha(manifest)
    if not s['raw_source_replayed'] or manifest_sha != s['raw_source_sha256']:
        raise ValueError('raw manifest identity')
    rng = random.Random(seed); groups = defaultdict(list); expected = {}; seen = set()
    manifest_rows={r['scenario_id']:r for r in m['records']}
    for name in NAMES:
        p = source/(name+'.jsonl')
        if file_sha(p) != s['output_sha256'][p.name]: raise ValueError('file hash '+p.name)
        if name == 'geometry_signal':
            roster = set()
            with p.open() as f:
                for l in f:
                    r = json.loads(l); sid = r['scenario_id']
                    if sid in roster: raise ValueError('duplicate geometry scenario '+sid)
                    if sid not in manifest_rows or (r['split'],r['source_digest'])!=(manifest_rows[sid]['split'],manifest_rows[sid]['record_sha256']):raise ValueError('geometry row manifest identity '+sid)
                    roster.add(sid)
                    groups[r['split'], bool(r['resource_id']), any(v is True for a in r['occupancy'] for v in a['sampled_contact'])].append(sid)
    admission=s.get('geometry_admission')
    if admission is not None:
        requested=set(admission['requested_ids']); rejected=admission['rejected']
        if s.get('raw_all_requested_records_accounted'):
            part=s['partition']; eligible=[r for r in m['records'] if part['split'] is None or r['split']==part['split']]
            if s.get('reused_review') is not None:
                if reuse_reviewed_manifest is None or reuse_reviewed_source is None:raise ValueError('incremental review requires prior source and manifest')
                from rampd_core.datasets.review_reuse import reviewed_coverage
                covered,receipt=reviewed_coverage(m,reuse_reviewed_manifest,reuse_reviewed_source)
                if receipt!=s['reused_review']:raise ValueError('prior reuse receipt mismatch')
                eligible=[r for r in eligible if r['scenario_id'] not in covered]
            elif reuse_reviewed_manifest is not None or reuse_reviewed_source is not None:raise ValueError('unexpected prior reuse inputs')
            shards=sorted({(r['split'],r['shard']) for r in eligible})
            assigned=set(shards[part['index']::part['count']]); full={r['scenario_id'] for r in eligible if (r['split'],r['shard']) in assigned}
            if requested!=full:raise ValueError('requested manifest partition mismatch')
        if geometry_coverage(m,requested,roster,rejected)!=admission:raise ValueError('geometry admission receipt mismatch')
        # Reconfirm every declared rejection against its raw record. A rejected
        # scene becoming admissible, or vice versa, must not pass silently.
        rechecked=[]; bad={r['scenario_id'] for r in rejected}
        if bad:
            if list(stream_records(m,selected_ids=bad,on_geometry_reject=rechecked.append)) or sorted(rechecked,key=lambda r:r['scenario_id'])!=rejected:
                raise ValueError('geometry rejection replay mismatch')
    if scenario_ids is not None:
        selected = set(scenario_ids)
        if not selected or not selected <= roster: raise ValueError('requested scenario absent from labels')
    else:
        # Original stratified sampler, preserving seed and within-group order.
        selected = set(); keys = sorted(groups)
        while len(selected) < n and keys:
            for key in list(keys):
                if len(selected) >= n: break
                g = groups[key]; i = rng.randrange(len(g)); selected.add(g.pop(i))
                if not g: keys.remove(key)
        if len(selected) != n: raise ValueError('insufficient scenarios for requested sample')
    for name in NAMES:
        rows = defaultdict(list)
        with (source/(name+'.jsonl')).open() as f:
            for l in f:
                r = json.loads(l)
                if r['scenario_id'] in selected: rows[r['scenario_id']].append(r)
        expected[name] = rows
    counts = dict.fromkeys(NAMES, 0); matched = dict.fromkeys(NAMES, 0)
    mismatches = []; mismatch_total = 0; serialization_only = 0
    direct_count = 0; direct_errors = 0; direct_examples = []; geometry_seconds = 0.; direct_seconds = 0.
    sample_rejected=[]
    records=stream_records(m,selected_ids=selected,on_geometry_reject=sample_rejected.append) if admission is not None else stream_records(m,selected_ids=selected)
    for record in records:
        sid = record['scene']['manifest']['scenario_id']
        if sid in seen: raise ValueError('duplicate replay scene '+sid)
        seen.add(sid)
        t = time.perf_counter(); q = [raw_geometry_labels(record)]; geometry_seconds += time.perf_counter()-t
        v = list(raw_sampled_speed_rows(record)); u = list(raw_queue_context_rows(record))
        for row in v: row['raw_source_replayed'] = True
        for name, z in [('geometry_signal', q), ('raw_speed_drop', v), ('raw_queue_context', u)]:
            old = expected[name][sid]; counts[name] += len(z)
            if canonical_json(z) == canonical_json(old):
                matched[name] += len(z)
                serialization_only += z != old
            else:
                mismatch_total += 1
                if len(mismatches) < 100:
                    mismatches.append(dict(scenario_id=sid, label=name, stored_rows=len(old), regenerated_rows=len(z), differences=differences(old,z)))
        if check_direct:
            t = time.perf_counter(); c, ds = direct_geometry(record, q[0]); direct_seconds += time.perf_counter()-t
            direct_count += c; direct_errors += len(ds)
            for d in ds[:max(0,100-len(direct_examples))]:
                direct_examples.append(dict(scenario_id=sid, **d))
    if seen != selected or sample_rejected: raise ValueError('missing or newly rejected sample')
    result = dict(scope=SCOPE, status='PASS' if mismatch_total == 0 and direct_errors == 0 else 'FAIL',
                  scenarios=len(seen), scenario_ids=sorted(seen), rows=counts, matched_rows=matched,
                  comparison='EXACT_CANONICAL_JSON_NO_NUMERIC_TOLERANCE',
                  serialization_only_scene_label_pairs=serialization_only,
                  mismatch_scene_label_pairs=mismatch_total, mismatches=mismatches,
                  manifest_sha256=manifest_sha, source_summary_sha256=file_sha(source/'summary.json'),
                  seed=seed, selection='EXPLICIT_IDS' if scenario_ids is not None else 'ORIGINAL_STRATIFIED',
                  training_allowed=False, formal_sc=False)
    if admission is not None:result['geometry_admission_rechecked_rejections']=len(admission['rejected']);result['geometry_admission_accepted_splits']=admission['accepted_splits']
    if check_direct:
        result['direct_geometry'] = dict(scope='DIFFERENTIAL_CONTACT_CHECK_SHARED_FOOTPRINT_AND_RESOURCE_NOT_INDEPENDENT_ORACLE', compared_samples=direct_count, mismatch_samples=direct_errors, examples=direct_examples, optimized_full_geometry_label_seconds=geometry_seconds, direct_contact_only_seconds=direct_seconds, timing_note='Different scopes; do not compute speedup from these timers.')
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--samples', type=int, default=20)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--scenario-id', action='append', help='Explicit diagnostic ID; repeatable; overrides sampler')
    p.add_argument('--check-direct-geometry', action='store_true')
    p.add_argument('--reuse-reviewed-manifest',type=Path)
    p.add_argument('--reuse-reviewed-source',type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): p.error('refusing to overwrite evidence: '+str(a.output))
    try:
        r = run(a.source,a.manifest,a.samples,a.seed,scenario_ids=a.scenario_id,check_direct=a.check_direct_geometry,reuse_reviewed_manifest=a.reuse_reviewed_manifest,reuse_reviewed_source=a.reuse_reviewed_source)
    except Exception as exc:
        r = dict(scope=SCOPE,status='ERROR',error_type=type(exc).__name__,error=str(exc),training_allowed=False,formal_sc=False)
        with a.output.open('x') as f: json.dump(r,f,indent=2,allow_nan=False)
        raise
    with a.output.open('x') as f: json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps(r,indent=2,allow_nan=False))
    return 0 if r['status']=='PASS' else 3


if __name__ == '__main__':
    sys.exit(main())
