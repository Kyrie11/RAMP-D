#!/usr/bin/env python3
"""Bounded official-directory audit and streaming feature preparation."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from rampd_core.datasets.split_manifest import build_manifest,extend_training_manifest,replace_validation_manifest
from rampd_core.datasets.factual_dataset import prepare

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scenario-root',required=True);p.add_argument('--manifest',type=Path,help='consume exact existing roster, no resampling');p.add_argument('--strict-geometry',action='store_true');p.add_argument('--base-manifest');p.add_argument('--fresh-validation',action='store_true',help='exclude previous validation IDs and build new official development split');p.add_argument('--output',required=True);p.add_argument('--train-limit',type=int,default=5);p.add_argument('--validation-limit',type=int,default=5);p.add_argument('--max-shards',type=int,default=2);p.add_argument('--horizon',type=int,default=10);p.add_argument('--history-steps',type=int,default=11);p.add_argument('--max-agents',type=int,default=128);p.add_argument('--max-map',type=int,default=256);p.add_argument('--closest-map-crop',action='store_true');a=p.parse_args()
    if a.manifest:
        if a.base_manifest or a.fresh_validation:p.error('exact manifest cannot be extended or refreshed')
        m=json.loads(a.manifest.read_text())
        if Path(m['root']).resolve()!=Path(a.scenario_root).resolve():p.error('manifest root mismatch')
    elif max(a.train_limit,a.validation_limit)>1000:p.error('use an audited exact --manifest for larger rosters')
    elif a.base_manifest:
        base=json.loads(Path(a.base_manifest).read_text())
        if Path(base['root']).resolve()!=Path(a.scenario_root).resolve():p.error('base manifest root mismatch')
        if not a.fresh_validation and sum(r['split']=='validation' for r in base['records'])!=a.validation_limit:p.error('validation-limit must equal base validation roster')
        m=extend_training_manifest(base,train_limit=a.train_limit,max_shards=a.max_shards)
        if a.fresh_validation:m=replace_validation_manifest(m,validation_limit=a.validation_limit,max_shards=a.max_shards)
    else:
        if a.fresh_validation:p.error('fresh validation requires base manifest')
        m=build_manifest(a.scenario_root,train_limit=a.train_limit,validation_limit=a.validation_limit,max_shards=a.max_shards)
    s=prepare(m,a.output,horizon=a.horizon,history_steps=a.history_steps,max_agents=a.max_agents,max_map=a.max_map,closest_map_crop=a.closest_map_crop,strict_geometry=a.strict_geometry or bool(a.manifest))
    print(json.dumps(dict(status='PILOT_FEATURES_READY',accepted=len(s['accepted']),rejected=len(s['rejected']),scope=s['scope'])))
if __name__=='__main__': main()
