#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# **用户这个项目的最终目标那一跑**：手写一份调度计划，然后让它自动执行。
#
#     「最后是能手写流水线并行的调度方案，然后能自动执行的那种」
#
# 这个脚本从**命令行**跑一份**人手写的 jsonl 计划**——不经过任何内置调度器。
# 在这个脚本之前，手写计划只能在 Python 里驱动；命令行那条路是断的
# （`--flexsched-plan-file` 有定义、没有人读）。
#
# 这个脚本给 `gpu` 角色原样执行。写它的人（design）**跑不了 GPU**，所以**它没有在真机上跑过
# 一次**；本机能钉住的只到"读文件 → 过五道 pass → 建出动作串"
# （`flexsched/tests/test_entry_plan_file.py`，15 条）。**端到端这一跑就是这个脚本本身**，
# 而"命令行通了"这件事在它绿之前不算成立。
#
# 用法（在仓库根目录）：
#     bash megatron/core/pipeline_parallel/flexsched/examples/run_plan_file_two_stage.sh
#
# 已核实的真机事实（来自 gpu 的回执，直接用，不要重新考证）：
#   * 解释器 /opt/venv/python3.14.4/bin/python，torch 2.12.1，transformer_engine 2.16.0
#   * **别加 --attention-backend flash**（flash-attn 2.8.4 超出 TE 支持上限 2.8.3）
#   * 离线数据用 --tokenizer-type NullTokenizer --vocab-size N 加 --mock-data
#   * `--num-workers 0`：不设的话 data-iterators-setup 要 54.6 秒（实测 54648ms → 66ms）
#   * **上游这个提交的 `pretrain_gpt.py --help` 本身是坏的**（argparse TypeError），
#     参数写错时会先崩在那个错误上，排查时先怀疑自己的参数

set -euo pipefail

PYTHON="${PYTHON:-/opt/venv/python3.14.4/bin/python}"

# 这份计划是**人手写的**，就在仓库里：examples/plans/two_stage_1f1b.jsonl
# 2 段 × 4 微批的 1F1B。想换排法就直接改那个文件（或者照 docs/手写计划.md 自己写一份）。
PLAN="${PLAN:-megatron/core/pipeline_parallel/flexsched/examples/plans/two_stage_1f1b.jsonl}"

# 规模必须和计划 header 对得上，否则 manual_plan 的自检会报错（那是故意的）。
WORLD_SIZE=2
PP=2
TP=1
MICRO_BATCH=1
GLOBAL_BATCH=4          # dp = 2/(1*2) = 1，所以微批数 = 4/1 = 4，和 header 一致
TRAIN_ITERS=5
NUM_WORKERS="${NUM_WORKERS:-0}"

MODEL_ARGS=(
  --num-layers 4
  --hidden-size 256
  --num-attention-heads 8
  --seq-length 128
  --max-position-embeddings 128
)

DATA_ARGS=(
  --tokenizer-type NullTokenizer
  --vocab-size 1024
  --mock-data
  --num-workers "${NUM_WORKERS}"
)

TRAIN_ARGS=(
  --micro-batch-size "${MICRO_BATCH}"
  --global-batch-size "${GLOBAL_BATCH}"
  --train-iters "${TRAIN_ITERS}"
  --lr 1e-4
  --lr-decay-style constant
  --bf16
  --tensor-model-parallel-size "${TP}"
  --pipeline-model-parallel-size "${PP}"
  --log-interval 1
  --eval-iters 0
  --save-interval 1000000
  --no-save-optim
  --no-load-optim
)

echo "[plan-file] 手写计划：${PLAN}"
exec "${PYTHON}" -m torch.distributed.run \
  --nproc_per_node "${WORLD_SIZE}" \
  --nnodes 1 \
  megatron/core/pipeline_parallel/flexsched/examples/pretrain_gpt_flexsched.py \
  "${MODEL_ARGS[@]}" "${DATA_ARGS[@]}" "${TRAIN_ARGS[@]}" \
  --flexsched-plan-file "${PLAN}" \
  --flexsched-costs 1.0,2.0,0.5

# ---------------------------------------------------------------------------
# 期望看到什么
#
# 1. 第一个 iteration 之前，rank 0 上有且只有一行，而且**它要显示手写计划自己的出处**：
#
#        [flexsched] 计划已登记：hand-written: 2 stages, 4 microbatches, 1F1B；2 段 × 4 微批
#
#    **那一行是这一跑的核心判据。** `produced_by` 显示的是**写计划的人填的字符串**，不是
#    "manual_plan(...)" —— 因为走 PlanScheduler 这条路时 `build_plan` 把 Plan 原样交出去
#    （`schedulers/manual_plan.py` 的 docstring，`tests/test_manual_plan.py::TestProducedBy`
#    在守）。所以看到那行字就等于看到"**执行的真是那个文件**"，而不是某个内置调度器。
#
#    看不到这一行 = 注册位没设上 = 分派走的是上游原生 1F1B，那这一跑不算通过。
#
# 2. 5 个 iteration 的 loss 都是有限数且整体在下降。
#
# 3. loss 应当和 `run_smoke_two_stage.sh`（内置 1f1b，同样 2 段 4 微批）**逐 iteration 接近**。
#    手写的这份计划和 1f1b 展开出来的是**同一个调度**，所以数学应当一样；差别大就是真问题。
#    bf16 下不要求逐位相同。
#
# 4. ⚠️ **撞到 `ManualPlanOptions 缺必填字段：['plan']` 的话，不是你的参数错了**——
#    那是入口脚本没把计划读进来，也就是这一卡的改动没生效（检出是不是在那个提交上？）。
#
# 5. ⚠️ **撞到"计划是按 N 段做的，实际的流水线有 M 个"的话**，是 PP / global-batch 和计划
#    header 不一致。那个报错是故意的：两边必有一个写错了，静默用其中一个会让人以为自己设的
#    参数生效了。改 PP 或者改那份 jsonl 的 header，别改报错。
#
# 6. 时间：`--flexsched-costs 1.0,2.0,0.5` 喂给 pass 4 的是**预测模型**的代价（毫秒），
#    不是实测。它只影响计划里的 start_time/end_time（分析用），**不影响执行**。
#    这组数下这份计划的预测 makespan 是 17.0（本机算过）。
