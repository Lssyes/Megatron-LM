# 本目录的许可证归属

本目录（`megatron/core/pipeline_parallel/flexsched/`）是本分叉新增的代码。

## 1. 适用的许可证

| 来源 | 许可证 | 能不能借 |
|---|---|---|
| 本仓库上游 NVIDIA/Megatron-LM | BSD-3-Clause（NVIDIA 版），全文见仓库根 `LICENSE` | 能。借鉴设计、直接抄代码、继续开发都允许，没有 copyleft |
| sail-sg/zero-bubble-pipeline-parallelism | BSD-3-Clause | 能，同上 |

仓库根 `LICENSE` 第 1 行写的是 "The following applies to all files unless
otherwise noted"，所以本目录下的文件默认落在它那段 NVIDIA 的 BSD-3 声明之下。

BSD-3-Clause 的三个条件里，和本目录有关的是第三条：
**不得用 NVIDIA 或其贡献者的名义为本项目做背书或宣传。**

## 2. 两段式文件头的模板

本目录分两类文件，头部写法不同。

### 2.1 照着 zero-bubble 写的文件

数据结构和 pass 的骨架借自 sail-sg/zero-bubble-pipeline-parallelism 的
`megatron/core/pipeline_parallel/zerobubble/scheduler/graph.py`。凡是照它写的
文件，头部**两段都要写**：

```python
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).
```

为什么要加第二行：sail-sg 新增的那些文件**一个版权头都没写**，而它的 `LICENSE`
说 "applies to all files unless otherwise noted"。字面上这些文件落在 NVIDIA 的
声明之下，但实际作者是 sail-sg。两段都写，无论按哪种解读都合规。

另注：GitHub 把 zero-bubble 的 license 识别成 `NOASSERTION`，因为它的 `LICENSE`
是拼接文件（BSD-3 加上第三方的 Apache-2.0 和 MIT），自动扫描器认不出。将来做合规
审查时要人工说明实际是 BSD-3-Clause。

### 2.2 本项目自己写的文件

只写第一段：

```python
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
```

### 2.3 现在各文件用的是哪一段

| 文件 | 头 | 为什么 |
|---|---|---|
| `graph.py` | 两段 | `OpType` / `Node` / `NodeKey` / `get_prev_key` / `GraphConfig` 的形状借自它的 `graph.py` |
| `tests/test_get_prev_key.py` | 两段 | 这些断言编码的是借来的前驱推导语义 |
| 其余 `.py`、`conftest.py`、`plan_io.py` | 一段 | jsonl 落盘格式、包骨架、其余测试都是本项目自己写的 |

## 3. 不抄的东西

- **不抄 `zb.py`**：它要 `pulp`（ILP 求解器），会把 CBC 求解器二进制拖进依赖。
  本项目三个调度器都是手写模式，不需要求解器。
- **不从 zero-bubble 直接移植运行时**：它的 `runtime.py` 有 9 处调用已被上游标记
  Deprecated 的 `set_virtual_pipeline_model_parallel_rank`，用的还是旧版模块级 p2p
  函数而不是现在的 `P2PCommunicator` 对象。只借数据结构，运行时按新上游重写。
