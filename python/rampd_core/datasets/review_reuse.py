"""Identity-only reuse of a prior derived review, not new training permission."""
import json
from pathlib import Path
from .split_manifest import validate_manifest,geometry_coverage,canonical_digest
from .factual_dataset import file_sha


def reviewed_coverage(manifest,old_manifest_path,source,*,queue_context=True):
    old=json.loads(old_manifest_path.read_text());validate_manifest(old);receipt=json.loads((source/'summary.json').read_text());g=receipt['geometry_admission']
    if Path(old['root']).resolve()!=Path(manifest['root']).resolve() or receipt['raw_source_sha256']!=file_sha(old_manifest_path) or receipt.get('raw_all_requested_records_accounted') is not True or geometry_coverage(old,g['requested_ids'],g['accepted_ids'],g['rejected'])!=g:raise ValueError('prior review identity')
    required=['geometry_signal.jsonl','raw_speed_drop.jsonl']+(['raw_queue_context.jsonl'] if queue_context else [])
    if any(file_sha(source/n)!=receipt['output_sha256'].get(n) for n in required):raise ValueError('prior review byte binding')
    oldby={r['scenario_id']:r for r in old['records']};newby={r['scenario_id']:r for r in manifest['records']};covered=set(g['requested_ids'])
    if any(newby.get(sid)!=oldby[sid] for sid in covered):raise ValueError('reviewed identity changed or removed')
    return covered,dict(summary_sha256=file_sha(source/'summary.json'),manifest_sha256=file_sha(old_manifest_path),excluded_ids_digest=canonical_digest(sorted(covered)),excluded_count=len(covered),scope='REFERENCES_ONLY_KEEP_ORIGINAL_REVIEW_AND_RECOVERY')
