#!/usr/bin/env python3
"""Rational transfer of certified lower bounds under explicit public constraint changes.
No new trajectory/certificate is inferred. UNKNOWN if transferred bounds do not
certify a formerly certified fixed candidate. Optional original Native re-replay.
"""
import argparse,json,sys,tempfile,shutil
from fractions import Fraction as Q
from collections import Counter,defaultdict
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'python'),str(Path(__file__).resolve().parent)]
from rampd_core.datasets.split_manifest import canonical_digest
from rampd_core.datasets.factual_dataset import file_sha
from audit_model_independent_round import native_stats
from report_model_independent_release import metadata

# Exact public bound offsets: uniform expansion of all faces of the named box.
# Speed is only tightened, so lower speed never becomes negative. No change to
# the original tube, resource geometry, collision constraints or controls.
PROFILES={
 'original':({},None),
 'road_narrow':({'road':'-1/2'},None),
 'road_boundary':({'road':'-1'},None),
 'dynamic_tight':({'speed':'-1/2','acceleration':'-1/2','steering':'-1/20','jerk':'-1/4','steering_rate':'-1/100'},None),
 'dynamic_boundary':({'steering':'-3/25','steering_rate':'-1/50'},None),
 'friction_low':({},'1/5'),
 'terminal_tight':({'terminal_px':'-1/10','terminal_py':'-1/10','terminal_psi':'-1/50','terminal_v':'-1/200'},None),
 'terminal_relaxed':({'terminal_px':'1/10','terminal_py':'1/10','terminal_psi':'1/50','terminal_v':'1/100','terminal_a':'1/100','terminal_delta':'1/1000'},None),
}

def transform(lower,shifts,mu):
    result={}
    for k,x in lower.items():
        b=Q.from_float(float(x['value']));z=b+Q(shifts.get(k,'0'))
        if k=='friction_slack' and mu is not None:
            # Original dynamics rhs is independent of mu (wheelbase only); this
            # is the *same motion tube*, checked against a new friction budget.
            z=1-(1-b)*(Q.from_float(.4)/Q(mu))**2
        result[k]=dict(lower_exact=str(z),unit=x['unit'])
    return result

def run(source,release,out,certificate=None):
    source=Path(source);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    _,cat,quality,_,conf=metadata(release);entry=next(x for x in cat['sources'] if x['kind']=='native_components')
    if file_sha(source/'summary.json')!=entry['summary_sha256'] or file_sha(source/'banks.jsonl')!=entry['files']['banks.jsonl']:raise ValueError('native source does not match published receipt')
    s=json.loads((source/'summary.json').read_text())
    if s['certificate_sha256']!=conf['certificate_sha256']:raise ValueError('certificate identity mismatch')
    native_stats(source);tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'-',dir=out.parent));counts=Counter();values=defaultdict(set)
    try:
        if certificate is not None:
            from export_native_task_components import run as native
            native(certificate,tmp/'native_replay',expected_sha=s['certificate_sha256'])
            if file_sha(tmp/'native_replay'/'banks.jsonl')!=entry['files']['banks.jsonl']:raise ValueError('native re-replay mismatch')
            shutil.rmtree(tmp/'native_replay')
        with (tmp/'rows.jsonl').open('x') as f:
            for line in (source/'banks.jsonl').open():
                bank=json.loads(line)
                for c in bank['candidates']:
                    if c['viability']!=1:continue
                    z=c['component_evidence'];base=z['continuous_lower_bounds']
                    for profile,(offsets,mu) in PROFILES.items():
                        result=transform(base,offsets,mu);ok=all(Q(x['lower_exact'])>=0 for x in result.values()) and Q(result['collision_axis']['lower_exact'])>0 and Q(result['terminal_resource_clearance']['lower_exact'])>0
                        status='CERTIFIED_BY_BOUND_TRANSFER' if ok else 'UNKNOWN_BOUND_INSUFFICIENT';counts[bank['split']+':'+profile+':'+status]+=1
                        for k,v in result.items():values[k].add(v['lower_exact'])
                        row=dict(family=bank['family'],split=bank['split'],receipt=bank['receipt'],deadline=bank['deadline'],candidate_binding=c['binding'],source_bank_digest=bank['digest'],certificate_sha256=s['certificate_sha256'],profile=profile,public_uniform_face_offsets=offsets,public_friction_coefficient=mu or 'original_binary64_0.4',status=status,transferred_lower_bounds=result,margin_training_target=result if ok else None,general_deferral=None,scope='SAME_CERTIFIED_TUBE_PUBLIC_CONSTRAINT_BOUND_TRANSFER_NOT_NEW_DYNAMICS',training_allowed=False,online_allowed=False,formal_sc=False);row['digest']=canonical_digest(row);f.write(json.dumps(row,allow_nan=False)+'\n')
        res=dict(scope='RECEIPT_BOUND_EXACT_LOWER_BOUND_SENSITIVITY_NOT_NEW_NATIVE_TRAJECTORY',base_candidates=14,profiles=list(PROFILES),rows=sum(counts.values()),counts=dict(counts),distinct_lower_bounds={k:len(v) for k,v in values.items()},native_certificate_replayed_here=certificate is not None,source_summary_sha256=entry['summary_sha256'],files={'rows.jsonl':file_sha(tmp/'rows.jsonl')},training_allowed=False,online_allowed=False,formal_sc=False);(tmp/'summary.json').write_text(json.dumps(res,indent=2));tmp.rename(out);return res
    except BaseException:shutil.rmtree(tmp);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--release',type=Path,required=True);p.add_argument('--certificate',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(run(a.source,a.release,a.output,a.certificate))
