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

# dataloader 的工作进程数。**默认 0。病因已经实测确认，不再是假设。**
#
# 真机实测（`gpu` 2026-12-07）：`train/valid/test-data-iterators-setup`
# **从 54648 ms 降到 66 ms**（约 650–825 倍），同一阶段 `model-and-optimizer-setup` 只 0.57 秒。
# 病因就是 dataloader 的工作进程。
#
# ## 机制
#
# **实测的**：这台机器上多进程启动方式是 **`forkserver`**，而
# `get_start_method(allow_none=True)` 返回 `None`——**谁都没设过**，是解释器的默认值
# （megatron 全仓没设过启动方式、也没传 `multiprocessing_context`，grep 零命中）。
# `gpu` 另外用 canary 证明了**工作进程确实会重新 import**。
#
# **标准库那一半（我自己核的，带行号）**：`forkserver.ForkServer.__init__` 把
# `_preload_modules` 设成 `['__main__']`（`multiprocessing/forkserver.py:40`）；预载非空时父进程
# 把 `main_path` 传过去（`:129-134`）；服务进程的 `main()` 于是执行
# `spawn.import_main_path(main_path)`（`:167-175`）。**所以入口模块会在服务进程里被跑一遍。**
#
# ⚠️ **但那一条单独还不足以解释这 54.6 秒，这里要说清**（我读标准库源码得到的，没实测）：
# `spawn._fixup_main_from_path` 用 `run_name="__mp_main__"` 跑入口脚本，所以
# `if __name__ == "__main__":` **不会触发**、本脚本的 `main()` 不被调用——而本脚本的模块体
# 几乎是空的（只有一句 `sys.path` 插入），重的 import 全在 `main()` 里面。
# 所以那 54.6 秒**更可能落在每个工作进程反序列化 dataset 的时候**（那些类都在 megatron 模块里，
# 一碰就得把整条链拉进来）。**两条路径都被 `--num-workers 0` 一刀切掉**，所以结论不依赖分清
# 它们；真要分清，给 python 加 `-X importtime` 看 stderr 末尾按模块的累计耗时。
#
# ⚠️ **没被独立确认的那半，不许写成已核**："Python 3.14 把 Linux 的默认从 `fork` 改成
# `forkserver`"**只是一个解释**——`DefaultContext.get_start_method` 的源码只显示它返回
# `self._default_context._name`，没显示那个名字在哪儿被定成 `forkserver`。
# **上面所有结论都不依赖这半**，所以不去钉它。
#
# ## 我原来在这里写错了一条，收回
#
# 原文说 `_worker_init_fn` 关闭继承来的 `/dev/nvidia` 文件描述符"只有 fork 才解释得通"，
# 并把它当成和"重复 import"冲突的另一极。**那个读法是错的**（`gpu` 纠的）：上游那段自己的注释
# 是 "**Defensively** close GPU device FDs"（`training/datasets/data_samplers.py:23`），而那个函数
# docstring 第一句是 "Initialize workers **without relying on** parent-process training globals"
# （`:22`）。**"不依赖父进程全局状态"恰恰是给 spawn / forkserver 写的**，它本来就指向
# "不要假设继承"。我把一段防御性代码读成了"证明是 fork"。
#
# ## 一条更一般的（这是一类问题，不是一个问题）
#
# **上游这套代码是按 `fork` 的年代写的，而这台机器上那个前提已经不成立了。**
# 顺带一个开发机上量到的对照：macOS + Python 3.9.6 上 `get_start_method()` 是 **`spawn`**，
# `allow_none=True` 同样是 `None`——**两台机器都不是 fork，而且原因还不一样**。
# 所以凡是上游"靠继承"的假设（继承来的全局状态、已 import 的模块、打开的句柄、CUDA 上下文），
# **在这些机器上都要重新问一遍**。
#
# ## 这个旋钮
#
#   NUM_WORKERS=0  （默认）5 个 iteration 的 mock 数据烟测本来就不需要工作进程；
#   NUM_WORKERS=2  复现旧行为（上面那个 54648 ms 就是这一档量的）。
#
# 留着 `=2` 这一档的理由：**"修好了吗"和"病因是这个吗"是两个问题，不能用一个答案糊过去。**
# 只跑 `=0` 的话，我们会有一个修好了的系统和一个没被证实的病因。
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
