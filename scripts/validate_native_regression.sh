#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Prepare the explicit certificate inputs before the historical zero-skip gate.
: "${A5_NATIVE_BUILD_DIR:?fresh native build required}"
: "${RAMPD_INTERVAL_LIB:?fresh native shared library required}"
export REPORT_DIR="${REPORT_DIR:-$ROOT/reports/phase7bc_delivery/native_$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ -z "${RAMPD_RESTRICTED_SOURCE:-}" && -z "${RAMPD_RESTRICTED_CERTS:-}" ]]; then
    P="${REPORT_DIR}_prerequisites"
    [ ! -e "$P" ] || { echo REFUSE_EXISTING_PREREQUISITES >&2; exit 4; }
    python "$ROOT/scripts/run_continuous_corridor.py" --output "$P/continuous"
    python "$ROOT/scripts/replay_continuous_corridor_native.py" --source "$P/continuous/summary.json" --output "$P/continuous_native"
    export RAMPD_RESTRICTED_SOURCE="$P/continuous/summary.json"
    export RAMPD_RESTRICTED_CERTS="$P/continuous_native"
fi
[ -f "${RAMPD_RESTRICTED_SOURCE:-}" ] && [ -d "${RAMPD_RESTRICTED_CERTS:-}" ] || { echo MISSING_RESTRICTED_REPLAY_INPUTS >&2; exit 4; }
exec bash "$ROOT/scripts/validate_phase6c_a75.sh" "$@"
