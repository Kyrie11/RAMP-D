# Phase7C common factual evaluation — map-contract repair

Base: exact Task Information release, 956 manifest entries. This patch does not alter original caches, manifests, checkpoints, planner scoring, Native verification, or training objectives. It preserves the original strict default; omitted `closest_map_crop` means false, and omitted `radius` means 100 m (the current feature adapter defaults). Real differences other than map crop still fail with a field-wise diagnostic. Verify actual old/new cache settings before opting in; the uploaded release does not contain the server's original cache summaries.

## Server execution

Use the existing Git workflow and review the patch before committing/pushing. `python scripts/verify_release.py` checks the new source manifest; it is not a substitute for checking the training cache/weight bindings. No Native library is needed for this offline evaluator.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
FIRST="$ROOT/reports/phase7c_first_training"
R="$ROOT/reports/phase7c_task_information"
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_first_training
OLD_CACHE="$ROOT/reports/factual_500_freshdev"
NEW_CACHE="$DATA/factual_2000_1000"
python - "$OLD_CACHE" "$NEW_CACHE" <<'PY'
import sys,json
from pathlib import Path
from evaluate_common_factual import feature_plan
s=[json.loads((Path(p)/'summary.json').read_text())['settings'] for p in sys.argv[1:]]
for p,v in zip(sys.argv[1:],s): print(p,json.dumps(v,sort_keys=True))
print('comparison:',feature_plan(s,'shared-map-ablation'))
PY
python -m pytest -q tests/test_common_factual_feature_contract.py tests/test_phase7c_task_information.py tests/test_learning_pilot.py
python scripts/evaluate_common_factual.py \
 --original-cache "$OLD_CACHE" --run "$ROOT/reports/local_radial_7" \
 --original-cache "$NEW_CACHE" --run "$FIRST/factual_7" \
 --original-cache "$NEW_CACHE" --run "$FIRST/factual_17" \
 --original-cache "$NEW_CACHE" --run "$FIRST/factual_27" \
 --exclude-manifest /data0/senzeyu2/dataset/RAMP-D/phase7c_closed_loop/manifest_2000_1000.json \
 --exclude-manifest "$DATA/manifest_10000_1000.json" \
 --limit 300 --max-shards 40 --feature-policy shared-map-ablation \
 --output "$R/common_factual"
```

If output exists, use a new name and preserve the old files. If other prior development rosters exist, add them before the first evaluation; do not remove known exclusions. If non-map fields differ, stop and inspect actual settings instead of rewriting the cache. No training cache can be generated from the evaluation manifest.

## Interpretation

All models are evaluated with both map variants on the same raw record roster and the intersection of admitted scenes. Both variants must have identical history, actor identities, target/mask, CV, frame and explicit logged ego query. Strict geometry admission still applies. `results` and `per_scene.jsonl:models` retain the old shape and refer to the predeclared primary `shared_closest` policy. `results_by_policy.shared_midpoint` is sensitivity; `native_contract_results` selects the already computed matching crop result for each checkpoint. The latter may use different map tensors and is an end-to-end frozen-system comparison, not a controlled training-scale causal comparison. Weak event scores are mode-mean indicator votes, not full-density event probabilities. No fitting or test-set hyperparameter selection. 300 requested is not 300 guaranteed accepted. Exact-record disjointness is not geography or recording-family isolation.

Local result: 69 passed (3 new tests, 5 Task Information tests and 61 learning-pilot tests), synthetic raw Scenario fixtures and actual checkpoint/cache binding. No server WOMD, Native execution, CARLA or full learning suite was run. Upload summary.json, manifest.json, per_scene.jsonl, and original cache settings/training settings or reports for interpretation.
