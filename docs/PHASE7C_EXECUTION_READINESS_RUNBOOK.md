# Phase 7C — 服务器复现 Runbook

只在隔离、空闲、独占 CARLA 0.9.16 世界执行实验控制。所有新输出目录不得覆盖旧证据。命令使用 bash；不使用 python -O。先确认真实路径，下面变量沿用之前报告目录。

```bash
conda activate mfrp
ROOT=/home/senzeyu2/code/RAMP-D
NEW=/home/senzeyu2/code/RAMP-D_execution_readiness
PREV="$ROOT/reports/phase7c_robust_bridge"
R="$ROOT/reports/phase7c_execution_readiness"
mkdir "$NEW"
unzip -q RAMP-D_phase7c_execution_readiness.zip -d "$NEW"
cd "$NEW"
python scripts/verify_release.py
mkdir -p "$R"
export PYTHONPATH="$NEW/python"
export RAMPD_INTERVAL_LIB="$PREV/native_build/librampd_interval.so"
export A5_NATIVE_BUILD_DIR="$PREV/native_build"
ls -l "$RAMPD_INTERVAL_LIB"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_phase7c_execution_readiness.py tests/test_phase7c_warmup.py tests/test_phase7c_robust_bridge.py tests/test_phase7c_state_search.py tests/test_phase7c_execution_bridge.py tests/test_phase7c_prediction_bridge.py tests/test_phase7c_persistent_contract.py tests/test_phase7c_continuous_integration.py tests/test_phase7c_actuator_contract.py | tee "$R/targeted.log"
REPORT_DIR="$R/learning" bash scripts/validate_learning_pilot.sh
```
本地专项54 PASS；服务器完整Learning预期304 passed,15 deselected（需实际结果；Native专项另跑）。保留所有失败、skip原因。

## P0 — 原始诊断和对照
```bash
python scripts/audit_actuator_conformance.py --source "$PREV/ack_warm" --output "$R/ack_warm_original_audit.json"
python scripts/audit_actuator_conformance.py --source "$PREV/ack_switch" --output "$R/ack_switch_original_audit.json"
common=(--host 127.0.0.1 --port 2000 --expected-map Town06_Opt --experimental-ackermann --ackermann-accel-limit 1.0 --warmup-settle --warmup-max-ticks 80 --warmup-spawn-distance 12.0 --confirm-isolated-world --confirm-exclusive-tick)
for arm in ack_warm_settle ack_warm_prime_settle ack_switch_settle; do
  extra=()
  case "$arm" in
    ack_warm_settle) extra=(--ackermann-warmup);;
    ack_warm_prime_settle) extra=(--ackermann-warmup --ackermann-prime-drive);;
  esac
  rc=0
  python scripts/probe_carla_planner_actuation.py "${common[@]}" "${extra[@]}" --output "$R/$arm" || rc=$?
  echo "$arm exit=$rc" | tee -a "$R/carla_exits.log"
  if [ "$rc" -eq 4 ]; then echo 'cleanup failure: stop, inspect world'; break; fi
  if [ -f "$R/$arm/trace.json" ] && [ -f "$R/$arm/summary.json" ]; then
    python scripts/audit_actuator_conformance.py --source "$R/$arm" --output "$R/${arm}_audit.json" || break
  else
    echo 'missing evidence: stop'; break
  fi
  if [ "$rc" -ne 0 ] && [ "$rc" -ne 3 ]; then echo 'unexpected error: stop'; break; fi
done
```
同地图、蓝图、固定dt、同出生位置和控制器参数；分别记录实际初态与首个命令；三组是诊断对照，不能将差异全部归因于挡位。只要状态管首次不符合就停止。不扩大原域；未启动不算符合性通过。若仍失配，独立采集限域速度/加速度/指令变化、挡位与滞后；训练/标定与验证场景分离。仍未获得真实连续授权。

## P1 / P2 — 现有日志时域复核
```bash
python scripts/audit_sampled_horizon.py --source "$PREV/sampled_review" --output "$R/horizon_audit.json"
python scripts/audit_prefix_union_teacher.py --source "$PREV/search" --output "$R/prefix_teacher.json"
```
采样时域预期3s正例0、9s正例15；后者不是15个独立事件。实际几何重放需要此前原始 state_logs，而非仅当前 rows。持续支持验证须另增完整出生/未见参与者/观测合同。

## P1 — WOMD 缺测适配（需已有原始目录及基础权重）
`BASE_CACHE` 为产生正式冻结事实模型的 cache 目录，包含 manifest.json、summary.json；`BASE_RUN` 为对应训练目录，包含 weights.pt、training_report.json。请按真实路径设置变量，不将不同权重混用。原始 WOMD 不改写。
```bash
DATA=/data0/senzeyu2/dataset/RAMP-D/phase7c_execution_readiness
SCENARIO=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
mkdir -p "$DATA"
: "${BASE_CACHE:?set matching factual cache path}"
: "${BASE_RUN:?set matching factual training run path}"
N=$(python -c 'import json,sys; print(max(500,sum(r["split"]=="training" for r in json.load(open(sys.argv[1]))["records"])))' "$BASE_CACHE/manifest.json")
python scripts/build_response_manifest.py --base-manifest "$BASE_CACHE/manifest.json" --scenario-root "$SCENARIO" --train-limit "$N" --validation-limit 300 --max-shards 40 --output "$DATA/stale_manifest.json"
for seed in 7 17 27; do
  python scripts/train_stale_adapter.py --manifest "$DATA/stale_manifest.json" --base-cache "$BASE_CACHE" --base-run "$BASE_RUN" --epochs 3 --batch-size 2 --train-cap 500 --validation-cap 300 --seed "$seed" --output "$R/stale_adapter_$seed"
done
```
如果官方验证场景已被更多旧实验使用，须先纳入全部已接触的记录/父日志排除；上面的精确ID排除并非地理/父日志独立性证明。比较同样本0/.2/.5/1/1.5s模型、CV及残差，输出按年龄有效数及NLL，正常输出完全一致。先用模型选择集，最终另建独立holdout。只在增益稳定且无正常退化时考虑下一步解冻；未获在线权限。真实数据尚未在本环境测试。

## P2 — 按域标签生产（不授权八头全量）
以下命令只产生新 manifest 的 raw sampled/factual 候选标签。先小规模检查 summary、拒绝原因、时间戳、身份、valid mask、类分布、未来变异；然后分批扩大，训练标志不自动变更。
```bash
python scripts/export_response_evidence.py --manifest "$DATA/stale_manifest.json" --rolling-stride 10 --output "$DATA/response_review"
python scripts/export_derived_supervision.py --manifest "$DATA/stale_manifest.json" --all-raw --queue-context --output "$DATA/derived_review"
```
Event/Observation 的实际消息、规则协议和 Causal 配对干预源需从原 CARLA/SUMO 原始日志获得，Viability/Margin/Deadline 由独立 Native/有限 oracle 生成；不伪造缺失字段。若已有旧八头源目录（包含 derived, transition_labels, transition_audit, map_source），另运行 `python scripts/audit_eight_supervision.py --source "$EIGHT_SOURCE" --cache "$BASE_CACHE" --output "$R/eight_scoped_audit"`。先验证分域合同再放行数据，不将 UNKNOWN 填为负例。

## P3 — 共享预算和计算价值
```bash
python scripts/probe_budgeted_tube_refinement.py --source "$PREV/tube_refine" --output "$R/budgeted_refinement" --budgets 0 0.1 1 5 20
python scripts/probe_search_task_diversity.py --output "$R/search_recheck"
python scripts/export_search_work_review.py --source "$R/search_recheck" --output "$R/search_work_recheck"
python scripts/audit_prefix_union_teacher.py --source "$R/search_recheck" --output "$R/prefix_teacher_recheck.json"
```
预算是软截止时间，不是WCET。新证书超时则拒绝；零预算不发新证书，已有合法继承策略另计。partial_rows.json 每次完成一个任务/预算即写盘；summary只在全跑完生成。记录各stage实际检查/积分次数和耗时，不能只数候选。需要原来独立 reference tasks 文件才可对12证书做跨文件identity重放（本次上传未含其原始文件），如已有：`python scripts/audit_tube_control_refinement.py --source "$PREV/tube_refine" --reference "$TUBE_REFERENCE" --output "$R/tube_reaudit.json"`。六家族不支持最终SC训练；下一轮新增跨场景家族及更复杂公共观测树后，按家族隔离训练，重点Cheap不足子集。

## 回传
上传 `$R` 的 summary、trace、audit、targeted.log、learning.log、预算rows/summary/partial_rows、三seed stale_adapter summary与权重哈希、search_work/source summaries及新增标签summary。原始旧文件保留；可另上传相应raw state_logs、factual cache和模型权重，方便进一步独立复核。不要把未执行或skip写为通过。
