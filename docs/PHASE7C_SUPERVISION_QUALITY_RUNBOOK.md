# Phase7C supervision quality runbook

Apply only to the 979-file supplied four-layer release. Keep old outputs and
weights. This is a scoped quality/audit update, no new native build needed.

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
cd "$ROOT"
python scripts/verify_release.py
export PYTHONPATH="$ROOT/python:$ROOT/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/data0/senzeyu2/dataset/RAMP-D
ORIG="$DATA/phase7c_first_training"
L="$DATA/phase7c_four_layer"
OLD="$ROOT/reports/phase7c_four_layer"
FIRST="$ROOT/reports/phase7c_first_training"
R="$ROOT/reports/phase7c_supervision_quality"
P="$ORIG/protocol_h8"
A="$ORIG/protocol_h8_audit/summary.json"
mkdir -p "$R"
python -m pytest -q tests/test_phase7c_response_distribution.py tests/test_phase7c_four_layer.py tests/test_common_factual_feature_contract.py tests/test_phase7c_task_information.py tests/test_learning_pilot.py tests/test_supervision_unrolled.py tests/test_supervision_finalization.py tests/test_incident_response.py
python scripts/audit_response_distribution.py --source "$P" --audit-receipt "$A" --labels "$L/response" --fit "$OLD/fit" --draws 8 --seed 701 --output "$R/response_distribution"
python scripts/audit_semantic_visibility.py --source "$OLD/carla_visibility" --output "$R/carla_replay"
python scripts/visualize_four_layer_factual.py --cache "$ORIG/factual_2000_1000" --plots-per-class 6 --output "$R/factual_visual"
```

Optional controlled replay, not needed for the frozen-checkpoint audit. No prior
optimizer updates; do not overwrite the old fit. This is same declared grid.

```bash
python scripts/train_four_layer_response.py --source "$P" --audit-receipt "$A" --labels "$L/response" --epochs 20 --prior-epochs 0 --seed 7 --output "$R/frozen_uniform"
```

Existing server evidence is already replayed for index, geometry, factual,
start and task scores. Do not rerun merely to generate identical labels.
The previous Four-layer runbook section 3 remains the entry for projected
external rule and SUMO A/AA/B pair review, Waymax optional. No results for these
were in the latest server upload. Run these on the original source identity
when available, keep no-response/eligibility interruption and early stop masks;
no promotion to training until explicit label/feature admission. Do not launch
CARLA for the raw replay above. For future new observation data use different
sites and moving occluders and independent detector evaluation. Native Teacher
replay (if needed) must use original `$ORIG/curved_teacher/certificates.json`.

Send response_distribution/{summary.json,per_pair.jsonl}, carla_replay/summary.json,
factual_visual/summary.json and selected plots, optional frozen_uniform/summary.json,
and projected/SUMO review summaries if newly generated. Keep the unchanged
label hashes and original source receipts. No automatic weight promotion.
