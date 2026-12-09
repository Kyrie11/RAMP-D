#!/usr/bin/env python3
"""One model-independent replay/consumer entry for the existing physical labels.
References immutable old artifacts; no simulator run, no checkpoint, no new grant.
A completed report qualifies the *configured scope*, not every paper label.
"""
import argparse,json,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.factual_dataset import file_sha
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.learning.supervision_source_policy import inventory,receipt
from report_model_independent_release import metadata


def dump(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)


def verify_published(root):
    r,c,q,links,conf=metadata(root)
    for e in c['sources']:
        d=Path(e['path']);files=e['files']
        if not d.is_dir() or file_sha(d/'summary.json')!=e['summary_sha256'] or any(Path(n).name!=n or file_sha(d/n)!=h for n,h in files.items()):raise ValueError('published bytes changed: '+e['kind'])
        if e['kind']=='geometry':
            for src in json.loads((d/'summary.json').read_text())['sources']:
                if file_sha(src['path'])!=src['sha256']:raise ValueError('geometry source bytes changed')
    return r,c,q,conf


def ref(path,files,role,report=None):
    p=Path(path).resolve();return dict(path=str(p),files={n:file_sha(p/n) for n in files},role=role,report=None if report is None else dict(path=str(Path(report).resolve()),sha256=file_sha(report)))


def run(release,sumo,ray,preparation,native,out):
    release,sumo,ray,preparation,native,out=map(lambda p:Path(p).resolve(),(release,sumo,ray,preparation,native,out))
    if out.exists():raise FileExistsError(out)
    r,c,q,conf=verify_published(release);out.mkdir(parents=True,exist_ok=False)
    from audit_sumo_response_consumer import audit_inputs
    from audit_projected_masked_consumer import run as projected
    from audit_existing_ray_coverage import run as ray_replay
    from audit_preparation_task_signal import load as prep_replay
    from audit_native_transfer_signal import run as native_replay
    try:
        print('SUMO: replay and consumer tensors',flush=True);ss=audit_inputs(sumo,out/'sumo_consumer')
        print('Projected: source and masked consumer tensors',flush=True);ps=projected(release,Path(conf['cache']),None,out/'projected_consumer')
        print('CARLA: existing raw captures',flush=True);rs=ray_replay(ray,out/'ray_review')
        print('Preparation: exact existing teacher',flush=True);rows,counts=prep_replay(preparation);dump(out/'preparation_replay.json',dict(rows=len(rows),counts=counts,exact_replay=True,training_allowed=False,formal_sc=False))
        print('Native: existing bound transfer',flush=True);ns=native_replay(native,release,release/'native_task_components'/'banks.jsonl',out/'native_transfer')
        rv=ray/'dynamic_expanded_views' if (ray/'dynamic_expanded_views').is_dir() else out/'ray_review'/'dynamic_expanded_views';cov=json.loads((out/'ray_review'/'coverage.json').read_text())
        if not rs['captures']:raise ValueError('no admitted ray captures')
        # Keep new and old families separate. Earlier ray captures may reuse the
        # same physical site/profile; never sum both as independent training data.
        references=dict(published_catalog=ref(release,['catalog.json','quality.json','links.json','production_config.json','release_receipt.json'],'IMMUTABLE_PREVIOUS_RELEASE'),sumo_expanded=ref(sumo,['summary.json','pairs.jsonl'],'SAMPLED_SIMULATOR_INTERVENTION_REVIEW',out/'sumo_consumer'/'summary.json'),projected=ref(release/'projected_views',['summary.json','pairs.jsonl'],'DECLARED_PROJECTED_NOT_LOGGED_COUNTERFACTUAL',out/'projected_consumer'/'summary.json'),ray_expanded=ref(rv,['summary.json','rows.jsonl'],'RAW_SENSOR_RETURN_REVIEW_NOT_DETECTION',out/'ray_review'/'replay_summary.json'),ray_split=ref(out/'ray_review',['survey.json','roster.json','admission.jsonl','family_split_manifest.json','coverage.json'],'FROZEN_PHYSICAL_SITE_SPLITS'),ray_observation_references=ref(out/'ray_review',['observation_references.jsonl','observation_references_summary.json'],'PAST_RAW_HISTORY_TO_EXISTING_COUNT_NOT_DETECTION_OR_ASSOCIATION'),preparation=ref(preparation,['summary.json','rows.jsonl'],'RESTRICTED_TEMPORAL_TEACHER',out/'preparation_replay.json'),native_transfer=ref(native,['summary.json','rows.jsonl'],'RELATED_FIXED_TUBE_BOUND_TRANSFER',out/'native_transfer'/'summary.json'))
        result=dict(scope='CONFIGURED_EXISTING_LABELS_REPLAY_AND_CONSUMER_AUDIT_NOT_ALL_PAPER_LABELS',published_release_receipt_sha256=file_sha(release/'release_receipt.json'),previous_c1_receipts=[dict(kind=x['kind'],calculation=x['calculation']) for x in q['sources']],references=references,existing_source_roles=inventory(c),matched_existing_available_supervision=receipt(c,['factual','declared']),sumo_pairs=ss['pairs'],projected_comparisons=ps['counts']['comparisons'],projected_bound=ps['counts'].get('BOUND',0),projected_unbound_families=ps['unbound_families'],ray_captures=rs['captures'],ray_frames=rs['frames'],ray_all_conditions_admitted=cov['all_conditions_admitted'],ray_by_split=cov['by_split'],preparation_rows=len(rows),native_transfer_rows=ns['exact_transfer_rows'],native_original_candidates=ns['original_candidates'],remaining=['public detection/observation likelihood and association (not semantic zero returns)','resource reentry and responsive turning not covered by current SUMO interventions','general continuous same-prefix viability/deferral beyond fixed certified bank','actual matched training use receipts for new sources; C3/C4 performance deferred'],notes=['Prior C1 receipts and current published byte integrity are not a new full old-source replay.','The same physical site or parent task may occur in related views; do not sum as independent examples.','No output authorizes training beyond the original source policy.'],all_paper_labels_complete=False,full_joint_training_allowed=False,physical_authorization=False,formal_sc=False)
        result['digest']=canonical_digest(result);dump(out/'summary.json',result);return result
    except BaseException as exc:
        dump(out/'FAILED.json',dict(error_type=type(exc).__name__,error=str(exc),completed=False));raise

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('release','sumo','ray','preparation','native','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.release,a.sumo,a.ray,a.preparation,a.native,a.output),indent=2))
