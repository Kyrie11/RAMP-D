# RAMP-D Phase7BC Parallel 服务器运行手册
所有命令在 `/home/senzeyu2/code/RAMP-D` 执行。版本仍为 `1.0.0.dev0`。解压新发布源码覆盖源文件时保留历史 `reports/`；不要将旧报告改名或删除。

```bash
cd /home/senzeyu2/code/RAMP-D
conda activate mfrp
set -euo pipefail
ROOT=/home/senzeyu2/code/RAMP-D
R="$ROOT/reports/phase7bc_parallel"
C="$ROOT/reports/phase7bc_relation/factual_external"
GRID="$ROOT/reports/phase7bc_converge"
PREV="$ROOT/reports/phase7bc_conditional"
RUN="$ROOT/reports/local_radial_17"
AD="$ROOT/reports/phase7bc_supervision/start_7/start_time_integrated_average.pt"
PAIRS="$ROOT/reports"
python scripts/verify_release.py
python scripts/run_parallel_acceptance.py --root "$ROOT" --output "$R" --cache "$C" --grid "$GRID" --previous "$PREV" --jobs 2
```
不要提前创建 `$R`：入口要求输出目录不存在，防止覆盖。默认构建新的 Native 库。两并行任务、每任务数值线程2；内存充足时可用 `--jobs 3`，不建议无界并行。`$R/dag/summary.json` 在任务完成时更新；每项日志在 `$R/dag/logs/`。缺失输入标记 BLOCKED_INPUT，失败依赖标记 BLOCKED_DEPENDENCY，其他无关任务继续。非零退出表示至少一个所选任务未通过。`SCOPED_JOBS_COMPLETE` 只表示所选受限任务通过，不表示正式 SC 或全模型训练通过。默认运行全部节点（integrity, configure, native_build, wait_context, reconcile, curve_branch, coverage, teacher, task_heads, eight, scored_planner, learning_regression, cleanup_regression, native_regression）。

依赖：wait_context 使用 C；reconcile 使用 GRID/transition_labels 和 GRID/marked_7；eight 还使用 PREV/scoped_world 的 summary.json 和 weights.pt。Native 生成 curve_branch 后，coverage/teacher/task_heads 可以并行；scored_planner 依赖 coverage、task_heads；eight 依赖 task_heads、reconcile。Native 全量回归自备历史直线证书，不与 curve_branch 写同一目录。当前运行不需要重新跑旧 PAIRS、RUN、AD 的训练；路径保留用于后续完整真实 FactualJointModel 接入。

单独复验使用独立的新输出子目录（不要覆盖原结果）：
```bash
python scripts/run_parallel_acceptance.py --root "$ROOT" --output "$R/recheck_curve" --jobs 2 --select coverage scored_planner teacher
python scripts/run_parallel_acceptance.py --root "$ROOT" --output "$R/recheck_learning" --jobs 2 --select wait_context reconcile
```
`--select` 会递归包含依赖。现有 Native build 可以显式通过 `--native-build "$R/native_build" --native-lib "$R/native_build/librampd_interval.so"` 重用；默认新编译更加适合正式服务器验收。

本轮重点：wait_context 复验三种子且区分启动/静止；reconcile 保证允许世界质量归一化并记录不相容质量；coverage 检查根覆盖与公共后继覆盖；task_heads 保存有来源绑定的固定候选标签；eight 实际八项优化但不采用诊断权重；scored_planner 早信息6次完成、晚信息0次执行，未知预算拒绝；native_regression 最终仍为 CONDITIONAL_NATIVE_AND_FINITE_SUBGATES_ONLY。

上传 `$R/dag/` 和所有 summary.json、各任务 labels、weights、Native certificates、XML 日志、执行轨迹。若需压缩 Native build 可只上传 librampd_interval.so 与 CTest 日志，保留原服务器 build 供后续使用。不要将当前 8 项诊断的权重作为最终模型或把 scope 提升为真实道路标签权限。
