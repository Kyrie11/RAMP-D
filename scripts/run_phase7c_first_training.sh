#!/usr/bin/env bash
# First complete *scoped* loss-routing run. Does not replace production weights.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT/python:$ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
: "${DATA:?set DATA to a new or existing supervised data directory}"
: "${R:?set R to a new training run directory}"
: "${RAMPD_INTERVAL_LIB:?set Native library path}"
mkdir -p "$DATA" "$R"
P=${PROTOCOL_SOURCE:-$DATA/protocol_h8}
A=${PROTOCOL_AUDIT:-$DATA/protocol_h8_audit}
C=${CURVED_SOURCE:-$DATA/curved_teacher}
# Reuse exact source and audit if supplied. Existing partial directories fail
# rather than silently regenerate or overwrite source rows.
if [ ! -d "$P" ]; then python scripts/export_joint_transition_labels.py --output "$P" --horizon 8; fi
if [ ! -f "$A/summary.json" ]; then python scripts/audit_joint_transition_labels.py --source "$P" --output "$A"; fi
if [ ! -f "$C/certificates.json" ]; then python scripts/run_curved_branch.py --output "$C"; fi
python scripts/train_public_marked_grid.py --source "$P" --audit "$A/summary.json" --output "$R/marked" --epochs 8
python scripts/train_scoped_world.py --source "$P" --audit-receipt "$A/summary.json" --output "$R/world" --epochs 8
python scripts/train_curve_task_heads.py --certificates "$C/certificates.json" --output "$R/task" --epochs 120
python scripts/train_scoped_eight.py --source "$P" --audit-receipt "$A/summary.json" --marked "$R/marked" --world "$R/world" --task-dir "$R/task" --certificates "$C/certificates.json" --output "$R/eight" --updates 8
printf '%s\n' 'SCOPED_EIGHT_LOSS_TRAINING_COMPLETED_NOT_FULL_REA_OR_PHYSICAL_AUTHORIZATION' > "$R/status.txt"
