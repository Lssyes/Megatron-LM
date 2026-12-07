#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# 冒烟测试：单机两卡、两个 stage、1F1B 计划，跑几个 iteration 拿到 loss。
#
# 这个脚本给 `gpu` 角色原样执行。写它的人（design）**跑不了 GPU**，所以它没有在真机上
# 跑过一次 —— 期望值、要看什么、撞到什么怎么判，都写在下面注释里。
#
# 用法（在仓库根目录）：
#     bash megatron/core/pipeline_parallel/flexsched/examples/run_smoke_two_stage.sh
#     bash .../run_smoke_two_stage.sh baseline     # 同样的配置跑上游原生 1F1B，用来对照
#     bash .../run_smoke_two_stage.sh delta3       # δ=3 的计划：非阻塞改造的首要证据
#
# 已核实的真机事实（来自 gpu 的卡 001 回执，直接用，不要重新考证）：
#   * 解释器 /opt/venv/python3.14.4/bin/python，torch 2.12.1，transformer_engine 2.16.0 已装
#   * **别加 --attention-backend flash**（flash-attn 2.8.4 超出 TE 支持上限 2.8.3）
#   * 离线数据用 --tokenizer-type NullTokenizer --vocab-size N 加 --mock-data
#   * megatron/core/datasets/helpers_cpp 两台都编好了
#   * **上游这个提交的 `pretrain_gpt.py --help` 本身是坏的**（argparse TypeError）。参数写错时
#     会先崩在那个错误上、看不到真正的问题 —— 排查时别被带偏，先怀疑自己的参数。

set -euo pipefail

PYTHON="${PYTHON:-/opt/venv/python3.14.4/bin/python}"
MODE="${1:-flexsched}"

# 两卡、两段、不切张量；dp = 2/(1*2) = 1，所以微批数 = global/micro = 4。
# 取 m=4、S=2 是故意的：m >= S，避开"微批数少于段数"那个截断区间（接口文档第 13 节），
# 裁判测试也一律用 m >= S（决策表 3.2a）。
WORLD_SIZE=2
PP=2
TP=1
MICRO_BATCH=1
GLOBAL_BATCH=4
TRAIN_ITERS=5

# dataloader 的工作进程数。**默认 0，而且这既是修复也是实验的拨杆。**
#
# 背景（`gpu` 2026-12-07 的真机里程碑）：`train/valid/test-data-iterators-setup` 花了
# **55.4 秒**，而同一阶段 `model-and-optimizer-setup` 只 0.57 秒；那 55 秒里反复出现成对的
# `MimoModelConfig` + `flash-attn` 提示。
#
# 查出来的（都是读码读到的，不是猜的）：
#
# * 那 55 秒**不可能是建数据集**：这个配置一共 5 个 iteration × global batch 4，二十来个样本。
# * **那两条提示只在模块体被执行时才打**，所以"反复出现"**确实**说明模块被重新执行了，
#   不是某段代码被反复调用：`MimoModelConfig` 那句在**类体里**
#   （`megatron/core/models/mimo/config/base_configs.py:37-40`），而 flash-attn 那次探测被
#   `get_fa_version` 的模块级字典缓存住（`megatron/core/utils.py:452`）。
# * **工作进程正是在那个计时区间里创建的**：`iter(dataloader)`（`training.py:5989`）。
#   `num_workers` 默认 **2**、`persistent_workers` 默认 **True**
#   （`megatron/training/config/dataset_config.py:77,86`），而本脚本原来一个都没设。
#   train / valid / test 各建一个 loader，所以每个 rank 可能起到 2–6 个工作进程。
# * 这个检出放在**共享卷**上，而 megatron 是上千个 .py 文件——几个进程同时冷导入它，
#   55 秒完全说得通。
#
# **还没查清的那一半，明说**：megatron 全仓**没有**设过多进程启动方式、也没传
# `multiprocessing_context`（grep 零命中），所以用的是 torch 的默认值；Linux 上默认是
# `fork`，而 **fork 出来的工作进程不会重新 import**。可是 `_worker_init_fn` 又在关闭继承来的
# `/dev/nvidia` 文件描述符（`data_samplers.py`），那只有 fork 才解释得通。
# **这两条互相矛盾**，而那个矛盾意味着"重复 import"和"dataloader 工作进程"**可能是两件事**，
# 把它们当成一件去修会修错方向。
#
# 所以这里**既放修复也放实验**：
#
#   NUM_WORKERS=0  （默认）5 个 iteration 的 mock 数据烟测本来就不需要工作进程；
#   NUM_WORKERS=2  复现旧行为。
#
# **两者各跑一次就能把"修好了"和"原因是这个"分开**（这两个问题不能用一个答案糊过去）。
# 想直接看是不是 import 的开销，在 LAUNCH 里给 python 加 `-X importtime`，stderr 末尾会按模块
# 给出累计耗时；想分清"新进程"还是"同进程里重新执行"，在日志里打 PID 看它变不变。
NUM_WORKERS="${NUM_WORKERS:-0}"

# 小到几秒就能跑完，但层数要能被两段分开。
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
  # 见上面 NUM_WORKERS 那一段：默认 0，既是修复也是 A/B 的拨杆。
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

LAUNCH=(
  "${PYTHON}" -m torch.distributed.run
  --nproc_per_node "${WORLD_SIZE}"
  --nnodes 1
)

if [[ "${MODE}" == "delta3" ]]; then
  # **这一条是非阻塞改造的首要证据**（技术方案 12.7 验收第 3 条）。
  # 两段、启动数向量 [4,1]，于是 δ = 4 - 1 = 3。阻塞收发下 δ≥3 必死锁（决策表 4.16），
  # 非阻塞之后它应当跑起来。m=4 刚好够 launch[0]=4。
  echo "[smoke] flexsched: manual_launch [4,1], delta=3 (blocking could never run this)"
  exec "${LAUNCH[@]}" \
    megatron/core/pipeline_parallel/flexsched/examples/pretrain_gpt_flexsched.py \
    "${MODEL_ARGS[@]}" "${DATA_ARGS[@]}" "${TRAIN_ARGS[@]}" \
    --flexsched-scheduler manual_launch \
    --flexsched-launch 4,1
fi

if [[ "${MODE}" == "baseline" ]]; then
  # 对照组：同样的配置，走上游原生的非交错 1F1B（不设注册位，分派照原样走）。
  echo "[smoke] baseline: upstream native 1F1B"
  exec "${LAUNCH[@]}" pretrain_gpt.py \
    "${MODEL_ARGS[@]}" "${DATA_ARGS[@]}" "${TRAIN_ARGS[@]}"
fi

echo "[smoke] flexsched: 1f1b plan through our runtime"
exec "${LAUNCH[@]}" megatron/core/pipeline_parallel/flexsched/examples/pretrain_gpt_flexsched.py \
  "${MODEL_ARGS[@]}" "${DATA_ARGS[@]}" "${TRAIN_ARGS[@]}" \
  --flexsched-scheduler 1f1b

# ---------------------------------------------------------------------------
# 期望看到什么
#
# 1. 起来之后、第一个 iteration 之前，rank 0 上有且只有一行：
#        [flexsched] 计划已登记：1f1b(OneFOneBOptions())；2 段 × 4 微批
#    没有这一行 = 注册位没设上 = 分派根本没走我们的执行器（那就只是在跑上游原生 1F1B，
#    看到 loss 也不算这张卡通过）。
#
# 2. 5 个 iteration 的 loss 都是有限数且整体在下降。
#
# 3. **和 baseline 比**：同样的种子和数据，`bash ... baseline` 那一路的 loss 应当和上面
#    这一路逐 iteration 接近（bf16 下不要求逐位相同）。差别大就是真问题，不是噪声。
#
# 4. **δ=3 那一路（`delta3`）是这次改造的首要证据。**
#    阻塞收发下 δ≥3 一律死锁（决策表 4.16 实测）。非阻塞之后它应当：
#      a. 过得了 pass 链（起来之后能看到 `[flexsched] 计划已登记：manual_launch(...)`）；
#      b. 5 个 iteration 拿到有限且下降的 loss；
#      c. loss 和 baseline 逐 iteration 接近——**δ 改变的是重叠和在飞激活，不是数学**。
#    **pass 链不会拦它**：`impl-a` 的非阻塞改造早就在主干里了。实测 S∈{2,3,4} × δ∈{1,2,3,4,5,8}
#    全部通过 `run_passes`，一个都没被拦（`review` 和 `design` 各自量过）。
#    所以**这一路现在就该跑**，别因为"检查器可能还没改"而跳过——那会把 12.7 验收第 1、3 条
#    一起跳掉，而那两条是这次改造唯一的硬证据。
#    真被拦住了那是**新情况**：取回报错原文，**不要改计划、也不要绕过检查器**。
#
# 5. **δ=2 和 δ=3 的墙钟对比**（技术方案 12.7 验收第 4 条）要在那条真慢链路上做，
#    不是这个单机两卡的冒烟测试能回答的。这里只回答"能不能跑起来"。
#
# 可能撞到什么（按可能性排序；都写进回执，别自己改实现绕过去）
#
# a. **入口脚本报 ImportError 或 TypeError**。这个脚本和入口脚本都没在真机上跑过一次，
#    入口脚本是最可能要改一次的东西。它的 import 路径是照上游 pretrain_gpt.py 第 33-62 行
#    逐个静态核对过的，但 `pretrain(...)` 的调用形状只是照抄上游的 __main__ 块，没验证过。
#
# b. **"计划是按 N 个微批做的，这一步 Megatron 要跑 M 个"**。那是运行时故意的报错，不是
#    bug：说明 global/micro/dp 算出来的微批数和计划不一致。把三个数报回来。
#
# c. **卡住不动（死锁）**。**别照上游 `_p2p_ops` 去查**：本包自己写了一层传输、从不调用那个
#    函数，所以它那层 PP==2 保护在这里不生效（`review` 2026-12-07 纠正了原来这句错话）。
#    守 PP==2 的是本包 `runtime/transport.py` 的 `_pick_groups`——照抄了 `_p2p_ops` 的奇偶 +
#    双 communicator。真卡住了：**先确认是 `bootstrap()` 那一步还是真实通信那一步**
#    （热身在 `[flexsched] 计划已登记` 之后、第一个 iteration 的日志之前），再用 py-spy 看两个
#    rank 各停在哪个收发上，把两边的动作串位置报回来 —— 动作串是确定的，见下。
#
# d. **custom_backward 的 `output.numel() == 1` 断言炸**。那说明 deallocate 的位置错了
#    （顺序必须是 发出去 → deallocate → 反向）。这是纯 Python 那半边的逻辑，本机可测，
#    报回来我在本机复现。
#
# 两个 rank 应当各自按下面的动作串走（都是从**真实 pass 输出**算出来、并钉在
# tests/test_runtime_program.py 里的；F/B 后的数字是微批号，d=deallocate、GS=打开 grad sync）：
#
# 默认那一路（1f1b、δ=1）：
#   stage 0: F0 sF0 F1 sF1 rB0 d0 B0 F2 sF2 rB1 d1 B1 F3 sF3 rB2 d2 B2 rB3 d3 GS B3
#   stage 1: rF0 F0 d0 B0 sB0 rF1 F1 d1 B1 sB1 rF2 F2 d2 B2 sB2 rF3 F3 d3 GS B3 sB3
#   在飞激活峰值 (2, 1)
#
# `delta3` 那一路（manual_launch 4,1、δ=3）：
#   stage 0: F0 sF0 F1 sF1 F2 sF2 F3 sF3 rB0 d0 B0 rB1 d1 B1 rB2 d2 B2 rB3 d3 GS B3
#   stage 1: rF0 F0 d0 B0 sB0 rF1 F1 d1 B1 sB1 rF2 F2 d2 B2 sB2 rF3 F3 d3 GS B3 sB3
#   在飞激活峰值 (4, 1)
#
# **stage 0 那两串的区别就是这次改造的全部意义**：δ=3 那一路**连发四个 sF 才等第一次**
# （`d0` 是第一个等待点），δ=1 发一个就得等。中间那段就是重叠窗口。
# 所以报数时**墙钟和在飞激活峰值要一起报**（12.2）：δ=3 的时间是拿显存买的。
# ---------------------------------------------------------------------------
