# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`1f1b`：非交错的 1F1B，第一个调度器，也是写别的调度器的样板。

整个文件做的只有一件事：**算启动数向量**。铺节点、算微批号、填 `layer_group` 全是共用展开器
的事（`../expander.py`），所以这里一行都不碰它。

向量：``launch[r] = min(S - r, m)``，其中 `S = num_stages`、`m = num_microbatches`。

- `S = 3` 且 `m` 足够大时是 ``{3, 2, 1}``，逐级差 `δ = 1`，这正是 1F1B 的定义。
- 减 1 之后和上游的 `num_warmup_microbatches` 逐项相等（见 `../docs/接口.md` 第 13 节，
  那里也写明了 `m < S` 时两边差 1 的原因）。
- `min(..., m)` 那一层截断在微批数少于段数时起作用，会合法地造出相邻相等项，这就是向量
  规则取"非增"而不是"严格递减"的原因。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..graph import GraphConfig
from ..options import SchedulerOptions
from ..registry import register


@dataclass(frozen=True)
class OneFOneBOptions(SchedulerOptions):
    """`1f1b` 没有任何参数。

    即便是空的也给一个 dataclass，不用 `None`、不用字典、不用 `**kwargs`：这样
    `Plan.produced_by` 里记下的 ``1f1b(OneFOneBOptions())`` 形状和别的调度器一致，将来真要
    加参数也不用改调用方，而且读计划文件的那一层对所有调度器都是同一句
    `build_options(name, raw)`，不用特判"这个调度器没有参数"。

    没有字段要查，所以不用写 `__post_init__`。
    """


class OneFOneB:
    """非交错 1F1B。"""

    name = "1f1b"
    options_cls = OneFOneBOptions
    #: 1F1B 的向量只用 num_stages 和 num_microbatches，不看任何代价。
    cost_fields = ()

    def launch_counts(self, config: GraphConfig, options: OneFOneBOptions) -> tuple[int, ...]:
        """``launch[r] = min(S - r, m)``。不读全局状态，同样的输入永远给同样的输出。"""
        num_stages = config.num_stages
        num_microbatches = config.num_microbatches
        return tuple(
            min(num_stages - stage, num_microbatches) for stage in range(num_stages)
        )


register(OneFOneB.name, OneFOneB())
