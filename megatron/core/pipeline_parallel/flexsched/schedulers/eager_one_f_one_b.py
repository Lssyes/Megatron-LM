# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`eager_1f1b`：Eager-1F1B，每一级比下一级多启动**两个**前向微批。

整个文件做的只有一件事：**算启动数向量**。铺节点、算微批号、填 `layer_group` 全是共用展开器
的事（`../expander.py`），所以这里一行都不碰它。

向量：``launch[r] = min(2 * (S - r - 1) + 1, m)``，其中 `S = num_stages`、
`m = num_microbatches`。

论文 §2.3.1 的原话是 1-indexed 的"stage i 在预热期启动 ``2 × (S − i) + 1`` 个前向微批"。
本项目的向量 0-indexed（见 `../docs/接口.md` 第 13 节：``launch[r]`` 就是论文里的
``N_{r+1}``），所以把 `i = r + 1` 代进去，得到的就是上面那条式子。

- `S = 3` 且 `m` 足够大时是 ``{5, 3, 1}``，逐级差 `δ = 2`——这正是 Eager-1F1B 的定义。
- 末项 `r = S - 1` 处是 ``2 × 0 + 1 = 1``：最后一段不预热，和规则 2 一致。
- `min(..., m)` 那一层截断在微批数不够时起作用，会**合法地**造出相邻相等项，这就是向量规则
  取"非增"而不是"严格递减"的原因（接口文档第 13 节）。截断不会把向量弄成上升的：逐项取
  `min(·, m)` 保持非增。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..graph import GraphConfig
from ..options import SchedulerOptions
from ..registry import register


@dataclass(frozen=True)
class EagerOneFOneBOptions(SchedulerOptions):
    """`eager_1f1b` 没有任何参数。

    `δ = 2` 是这个调度器的定义本身，不是可调的旋钮；想要别的 `δ` 就是另一个调度器。
    即便是空的也给一个 dataclass（接口文档第 16.2 节），这样读计划文件的那一层对所有调度器
    都是同一句 `build_options(name, raw)`。

    没有字段要查，所以不用写 `__post_init__`。
    """


class EagerOneFOneB:
    """Eager-1F1B：`δ_i = 2`。"""

    name = "eager_1f1b"
    options_cls = EagerOneFOneBOptions
    #: 向量只用 num_stages 和 num_microbatches，不看任何代价。
    #: 这一行是 cost_fields 这处声明落地时（卡 004）补的，口径见 docs/接口.md 第 17 节。
    cost_fields = ()

    def launch_counts(
        self, config: GraphConfig, options: EagerOneFOneBOptions
    ) -> tuple[int, ...]:
        """``launch[r] = min(2 * (S - r - 1) + 1, m)``。

        不读全局状态、不做 IO，同样的输入永远给同样的输出。
        """
        num_stages = config.num_stages
        num_microbatches = config.num_microbatches
        return tuple(
            min(2 * (num_stages - stage - 1) + 1, num_microbatches)
            for stage in range(num_stages)
        )


register(EagerOneFOneB.name, EagerOneFOneB())
