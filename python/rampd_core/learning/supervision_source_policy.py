"""Source/role contract for matched-supervision experiments. No training grant.
Use only a separately approved training consumer and training-family split.
"""
from rampd_core.datasets.split_manifest import canonical_digest

ROLES={
 'factual':('OBSERVED_FACTUAL','strong_observed_motion_existing_consumer'),
 'raw_motion':('OBSERVED_FACTUAL','review_only_duplicate_or_mapfree_view'),
 'geometry':('DERIVED_GEOMETRY','sampled_geometry_or_motion_proxy'),
 'declared':('DECLARED_PROTOCOL','conditional_simulator_scope_only'),
 'mechanisms':('DECLARED_PROTOCOL','conditional_simulator_scope_only'),
 'projected':('DECLARED_PROJECTED_FROM_REAL_INITIAL_STATE','weak_mechanism_or_auxiliary_only_never_logged_counterfactual'),
 'sumo':('SIMULATOR_INTERVENTION','matched_simulator_scope_only'),
 'crossing':('SIMULATOR_INTERVENTION','matched_simulator_scope_only'),
 'ray':('SIMULATOR_SENSOR','raw_measurement_and_positive_semantic_hit_only'),
 'dynamic_ray':('SIMULATOR_SENSOR','raw_measurement_and_positive_semantic_hit_only'),
 'task':('INDEPENDENT_MATHEMATICAL_TEACHER','fixed_bank_only'),
 'finite':('INDEPENDENT_MATHEMATICAL_TEACHER','restricted_exact_temporal_class_only'),
 'native_components':('INDEPENDENT_MATHEMATICAL_TEACHER','fixed_certified_candidate_only'),
}
EXISTING={'factual':'EXISTING_FACTUAL_CACHE_RIGHTS_ONLY','declared':'EXISTING_DECLARED_TRAIN_SPLIT_ONLY'}

def receipt(catalog, sources, *, family_weighting='one_parent_family_not_one_derived_view'):
    if catalog['digest']!=canonical_digest({k:v for k,v in catalog.items() if k!='digest'}):raise ValueError('catalog digest')
    if family_weighting!='one_parent_family_not_one_derived_view':raise ValueError('explicit family weighting required')
    entries={x['kind']:x for x in catalog['sources']};selected=[]
    if len(set(sources))!=len(sources):raise ValueError('duplicate source')
    for k in sorted(sources):
        x=entries[k]
        if k not in EXISTING or x['permission']!=EXISTING[k] or x['online_allowed'] is not False:raise ValueError('source not authorized by existing consumer: '+k)
        selected.append(dict(kind=k,summary_sha256=x['summary_sha256'],files=x['files'],role=ROLES[k][1],permission=x['permission']))
    # This describes the available supervision. Actual baseline sampling and
    # optimization must still produce their own use receipts and be audited.
    r=dict(scope='MATCHED_AVAILABLE_SUPERVISION_CONTRACT_NOT_TRAINING_AUTHORIZATION',sources=selected,split='training',family_weighting=family_weighting,online_teacher_access=False,full_joint_training_allowed=False)
    r['digest']=canonical_digest(r);return r

def compare_available_receipts(a,b):
    for x in (a,b):
        if x.get('digest')!=canonical_digest({k:v for k,v in x.items() if k!='digest'}):raise ValueError('supervision receipt digest')
    if a!=b:raise ValueError('matched-supervision availability mismatch')
    return True

def inventory(catalog):
    return [dict(kind=e['kind'],domain=ROLES[e['kind']][0],permitted_future_role=ROLES[e['kind']][1],current_permission=e['permission'],training_expansion_allowed=False,online_teacher_access=False) for e in catalog['sources']]
