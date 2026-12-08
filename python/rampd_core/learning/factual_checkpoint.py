"""Frozen factual checkpoint loading, independent of Native planning."""
import hashlib
import json
import torch
from .joint_decoder import FactualJointModel

def load_factual_only(run):
    """Independent base checkpoint; no incompatible old adapter is loaded."""
    report=json.loads((run/'training_report.json').read_text());ck=run/'weights.pt'
    raw=hashlib.sha256(ck.read_bytes()).hexdigest()
    if raw!=report['weights_sha256'] or report.get('active_heads')!=['joint'] or report.get('checkpoint_replay_match') is not True:raise ValueError('factual checkpoint identity/scope')
    settings={k:report['settings'][k] for k in ('d','modes','neighbors')}
    settings.update({k:report['settings'].get(k,False) for k in ('motion_context','local_history','soft_gate','query_modes','anchor_cv','trajectory_modes')})
    model=FactualJointModel(**settings);model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));model.require_prefix_consistent_mode_prior()
    return model.eval(),dict(base_binding=raw,settings=settings,cache_manifest_sha256=report['cache_manifest_sha256'],original_file_verified=True,scope='FACTUAL_ONLY_NO_RESPONSE_CHECKPOINT')
