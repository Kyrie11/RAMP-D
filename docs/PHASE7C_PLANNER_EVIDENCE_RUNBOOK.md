# Phase 7C Planner evidence — server runbook

每个输出目录须不存在；不要覆盖旧证据。当前原始训练路径沿用用户已验收路径。先跑无需重新训练的真实抽样及混合选择；不要生成全量标签。以下在 bash/mfrp 环境执行。

```bash
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_planner_evidence
mkdir "$NEW"
unzip -q RAMP-D_Phase7C_planner_evidence.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
R="$ROOT/reports/phase7c_planner_evidence"
mkdir "$R"
PREV="$ROOT/reports/phase7c_world_integration"
C="$ROOT/reports/phase7bc_relation/factual_external"
ORIGINAL_CACHE="$ROOT/reports/factual_500_freshdev"
FACTUAL_RUN="$ROOT/reports/local_radial_7"
FEEDBACK="$ROOT/reports/phase7c_persistent_worlds/dynamic_ablation"
python scripts/audit_world_integration_receipts.py --source "$PREV" --output "$R/server_audit.json"
```

## A. 真实统计抽样与规划选择（不同用途）
先限10场景，避免大量车辆的共同反馈消耗过大。真实结果尚未本地验收。若运行通过且资源允许，另建输出目录将limit扩到50、draws扩到128，建议多个sample-seed。不要将样本频率解释为已保留原子质量。

```bash
python scripts/audit_sampled_joint_worlds.py --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" --persistent-run "$PREV/9_legacy_additive" --feedback-run "$FEEDBACK" --seed 7 --limit 10 --draws 32 64 --output "$R/mc_smoke"
python scripts/audit_persistent_world_expansion.py --cache "$C" --original-cache "$ORIGINAL_CACHE" --run "$FACTUAL_RUN" --persistent-run "$PREV/9_legacy_additive" --feedback-run "$FEEDBACK" --seed 7 --hybrid --max-query-actors 8 --pool-multiplier 3 --limit 50 --budgets 8 16 32 --output "$R/hybrid9"
```

查看MC的exact_pre/sample_pre/sample_post、CDF误差、抽样不确定区间；查看hybrid的post coverage、focused query、允许集合及Brier区间、实际保留质量。候选池成本需计入未来完整Planner评价。资源多边形接口仅声明fixture验收，真实缓存没有完整资源映射。

## B. 声明协议与有限公共策略连接
```bash
python scripts/probe_declared_protocol_worlds.py --output "$R/declared_protocol.json"
python scripts/probe_public_world_planner.py --tasks 60 --output "$R/finite_multi"
```
预期24条路径/候选、外生时钟和共享前缀通过；60任务×5配置300/300与完整有限求解一致。仅声明域。

## C. Native fresh evidence
```bash
cmake -S . -B "$R/native_build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$R/native_build" -j "$(nproc)"
(cd "$R/native_build" && ctest --output-on-failure) | tee "$R/native_ctest.log"
export RAMPD_INTERVAL_LIB="$R/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$R/native_build"
python scripts/probe_native_lazy_policy_search.py --tasks 8 --output "$R/native_lazy"
python scripts/audit_native_policy_evidence.py --source "$R/native_lazy" --output "$R/native_policy_audit.json"
python scripts/build_supervision_catalog.py --native "$R/native_lazy" "$R/native_policy_audit.json" --output "$R/native_catalog.json"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
REPORT_DIR="$R/native_regression" bash scripts/validate_native_regression.sh
```
本地已有原服务器.so结果：5可行/3 UNKNOWN；80 primitive、120公共策略、24 PASS/51 FAIL/45 UNKNOWN。时间随平台变化。若结果变化或复核不通过，保留证据，不放宽Native容差。学习回归237 passed,5 deselected。

## D. CARLA P1
已有Town06_Opt报告可直接复算，预期exit 4（有比较模型差异），不是校准通过：
```bash
if python scripts/a65_review_carla_conformance.py --input "$PREV/carla_town06_brake_smoke.json" --output "$R/carla_existing_conformance.json"; then
  echo 'descriptive comparison passed, NOT calibration'
else
  rc=$?; if [ "$rc" -ne 4 ]; then exit "$rc"; fi
  echo 'comparison discrepancy retained'
fi
```
在隔离空闲CARLA 0.9.16 / Town06_Opt服务器已启动后，保持同一车辆、天气、物理参数和场地，比较低制动输入和固定时间步。每次重复独立文件。以下是诊断而非校准；控制命令前后及原始tick全部保留。不同固定步长需核对substep配置。
```bash
for dt in 0.05 0.025; do
  for brake in 0.15 0.30 0.45; do
    for rep in 1 2; do
      python scripts/carla_actor_trials.py --mode smoke --host 127.0.0.1 --port 2000 --expected-map Town06_Opt --site-prefer-longest --confirm-isolated-world --confirm-exclusive-tick --smoke-speed 5 --smoke-maneuver brake --brake-only-fraction "$brake" --fixed-delta "$dt" --output "$R/carla_brake_${dt}_${brake}_${rep}.json"
      if python scripts/a65_review_carla_conformance.py --input "$R/carla_brake_${dt}_${brake}_${rep}.json" --output "$R/carla_compare_${dt}_${brake}_${rep}.json"; then
        echo 'descriptive comparison passed, NOT calibration'
      else
        rc=$?; if [ "$rc" -ne 4 ]; then exit "$rc"; fi
        echo 'comparison discrepancy retained'
      fi
    done
  done
done
```
如前置状态不满足或采集错误，请保留报错停止，勿人为减小场地要求。后续再做转向、组合控制及实际ego sensor时钟。现有SUMO九组派生证据无需重复生产。

## E. 返回报告
mc_smoke及后续完整抽样、hybrid9、declared_protocol、finite_multi、native_lazy（含证书和全部JSONL）、native_policy_audit、native_catalog、learning/native regression日志、CARLA原始与复核JSON。无需重复上传全量WOMD，真实独立测试集及新资源标签另行冻结。论文保持原样。
