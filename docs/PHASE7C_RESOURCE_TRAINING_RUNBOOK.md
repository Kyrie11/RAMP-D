# Phase7C Resource Training 复现

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_resource_training
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_resource_training.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_resource_training"
PREV="$ROOT/reports/phase7c_typed_integration"
mkdir "$R"
python scripts/audit_semantic_visibility.py --source "$PREV/carla_semantic_teacher" --output "$R/semantic_audit"
python scripts/probe_conditional_resource_teacher.py --tasks 96 --output "$R/resource_smoke"
python scripts/probe_resource_grid_closed_loop.py --source "$R/resource_smoke" --output "$R/resource_loop"
python scripts/probe_resource_grid_search.py --source "$R/resource_smoke" --output "$R/resource_search"
python scripts/probe_protocol_diversity.py --families 48 --output "$R/protocol_smoke"
python scripts/probe_resource_sample_efficiency.py --source "$R/resource_smoke" --output "$R/resource_efficiency.json"
mkdir "$R/gradient_review"
for seed in 7 17 27; do
  for routing in sum protect_primary; do
    python scripts/probe_typed_supervision_losses.py --source "$PREV/typed_smoke" --steps 25 --seed "$seed" --routing "$routing" --output "$R/gradient_review/${seed}_${routing}.json"
  done
done
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```

如 PREV 语义传感器目录不存在，可使用包中 `docs/evidence/phase7c_resource_training/server_receipts/carla_semantic_teacher`；typed_smoke 则使用服务器本轮生成的原始目录，不能使用仅有 summary 的副本。

```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/audit_rolling_curve_execution.py --source "$PREV/rolling_v2" --output "$R/rolling_audit.json"
PYTHONPATH=python python -m pytest -q tests/test_phase7c_continuous_integration.py tests/test_phase7c_typed_integration.py tests/test_phase7c_resource_training.py
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```

不要启动全量生产。本轮新数据是声明 Teacher / 旧SUMO及CARLA审查复用。服务器不必重复生成相同静态语义帧；下一次真实感知采集需要新场地/不同距离与方位、遮挡程度、移动目标、独立实际检测器与匹配误差，不能把 semantic Actor ID 输入在线 Encoder。下一次 Native Teacher 应具有不同信息时钟、多个资源及实际连续可验证边界，而不是继续仅生成共同前缀时间。返回新报告、逐行标签和原始传感器证据。
