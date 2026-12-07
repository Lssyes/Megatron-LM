# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`h1f1b`：H-1F1B，预热深度**逐链路**地跟着那条链路的通信耗时走。

整个文件做的只有一件事：**算启动数向量**。铺节点、算微批号、填 `layer_group` 全是共用展开器
的事（`../expander.py`），所以这里一行都不碰它。

论文式 (11)（1-indexed）：

    δ_i = N_i − N_{i+1} = 1 + ⌈2·c_i / (f + b)⌉

`c_i` 是 stage i 与 stage i+1 之间**一次**传输的耗时。本项目的向量 0-indexed（见
`../docs/接口.md` 第 13 节），`c_i` 就是 `config.cost_comm[r]`——`cost_comm` 本来就是**逐
链路**的，`cost_comm[r]` 正是 stage r 与 r+1 之间那一次传输的耗时（接口文档第 6 节）。

于是从最后一段往前推：

    launch[S-1] = 1
    launch[r]   = launch[r+1] + δ_r        （r 从 S-2 递减到 0）
    launch      = 逐项 min(·, m)           （最后整体在 m 处截断）

为什么这样就对：`δ_r >= 1`（`⌈2c/(f+b)⌉ >= 0`，`c >= 0`），所以原始向量严格递减、末项为 1、
每项 `>= 1`；逐项取 `min(·, m)` 保持非增并把每项压进 `[1, m]`。三条规则（接口文档第 13 节）
因此自动成立，不用在这里自己校验——展开器入口会调 `validate_launch_counts`。

两个退化情形，拿来当自检：

- `cost_comm` 全 0 → 每个 `δ_r = 1 + ⌈0⌉ = 1` → 向量是 ``{S, S-1, …, 1}``，**和 `1f1b`
  一模一样**。慢链路不慢时 H-1F1B 退化回 1F1B，这是它该有的性质。
- 某条链路特别慢 → 只有那一级的 `δ` 变大，别的级不受影响。这就是"逐链路"的意思。

论文 §2.3.1 的算例 ``{5, 2, 1}`` 由 `../tests/test_h1f1b.py` 里的
`test_paper_example_five_two_one` 把守，那是本文件最硬的一条断言。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..graph import GraphConfig
from ..options import SchedulerOptions
from ..registry import register


def _bottleneck_fb(config: GraphConfig) -> float:
    """式 (11) 分母里的 `f + b`：取**各 stage 中 ``cost_f[s] + cost_b[s]`` 的最大值**。

    依据是论文 **§4.2.4**：它把所有较快 stage 的计算时间"拉伸"到瓶颈 stage 的 `t_max`，
    从而把不均衡的流水线化归成均衡的，再套前面几节的结论。所以分母取**瓶颈段**的一次前向
    加一次反向。

    **这是对论文的一种读法，论文在这一处偏松，以后可能要改。** 将来若要换成逐 stage 的
    `f + b`（即 `δ_r` 用链路两端自己的计算时间），**只改这一个函数**：`launch_counts` 只知道
    "有一个分母"，不知道它是怎么来的。

    `f + b <= 0` 时报错而不是硬算：那时式 (11) 的分母没有意义（除零或者负的 `δ`）。
    `GraphConfig` 只校验长度、不校验取值（接口文档第 6 节），所以这一关在这里把。
    """
    bottleneck = max(
        forward + backward for forward, backward in zip(config.cost_f, config.cost_b)
    )
    if not bottleneck > 0.0:
        raise ValueError(
            "h1f1b 要求各 stage 中 cost_f[s] + cost_b[s] 的最大值为正（它是论文式 (11) 的"
            f"分母），拿到 {bottleneck!r}；cost_f={config.cost_f!r}、cost_b={config.cost_b!r}"
        )
    return bottleneck


@dataclass(frozen=True)
class H1F1BOptions(SchedulerOptions):
    """`h1f1b` 没有任何参数。

    式 (11) 要的 `c_i` 和 `f + b` 全都从 `config`（`cost_comm` / `cost_f` / `cost_b`）来，
    不是调度器的旋钮。即便是空的也给一个 dataclass（接口文档第 16.2 节）。

    没有字段要查，所以不用写 `__post_init__`。
    """


class H1F1B:
    """H-1F1B：`δ_i = 1 + ⌈2·c_i / (f + b)⌉`，逐链路。"""

    name = "h1f1b"
    options_cls = H1F1BOptions
    #: 式 (11) 要逐链路的 c_i（cost_comm），以及算分母 f + b 的 cost_f / cost_b。
    #: 这一行是 cost_fields 这处声明落地时（卡 004）补的，口径见 docs/接口.md 第 17 节。
    cost_fields = ("cost_f", "cost_b", "cost_comm")

    def launch_counts(self, config: GraphConfig, options: H1F1BOptions) -> tuple[int, ...]:
        """论文式 (11)，从最后一段往前推，最后在 `m` 处截断。

        不读全局状态、不做 IO，同样的输入永远给同样的输出。
        """
        num_stages = config.num_stages
        num_microbatches = config.num_microbatches

        launch = [1] * num_stages
        if num_stages >= 2:
            # 只有存在链路时分母才有意义：`S == 1` 时 `cost_comm` 是空元组，没有 δ 要算。
            bottleneck_fb = _bottleneck_fb(config)
            for stage in range(num_stages - 2, -1, -1):
                delta = 1 + math.ceil(2.0 * config.cost_comm[stage] / bottleneck_fb)
                launch[stage] = launch[stage + 1] + delta

        return tuple(min(value, num_microbatches) for value in launch)


register(H1F1B.name, H1F1B())
