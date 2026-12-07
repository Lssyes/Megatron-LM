# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`manual_plan`：整份节点表来自人手写的计划，调度器只做一次自检就原样交出去。

**它不是普通调度器，是 `PlanScheduler`**（决策表 2.11，接口文档第 15、16.4 节）：它不算启动
数向量，也不过展开器，直接给出一份 `Plan`。

**一行 IO 都没有。** `options.plan` 拿到的是**已经解析好的 `Plan` 对象，不是路径**：

| 谁 | 干什么 |
|---|---|
| 读计划文件的那一层 | 看到 `kind: manual_plan` + `plan_file: plans/x.jsonl` 时，自己用 `plan_io.read_plan(path)` 读成 `Plan`，再把 `{"plan": <那个 Plan>}` 交给 `build_options` |
| 本文件 | 校一下和 `config` 对不对得上，然后 `return options.plan` |

为什么非要这么分："调度器是纯函数、不做 IO"是承重的铁律（决策表 2.11），它是"调度器能在
笔记本上零依赖测全"的前提，**不给任何调度器开 IO 例外**。**路径永远不进调度器**——谁想让
`manual_plan` 自己读文件，停下写 question。

`create_schedule` 只做**基本自检**（`Plan` 的三个计数和 `config` 对不对得上）。`F`/`BW` 有没
有漏做、重复、次序错，**不在这里查**——那是 pass 1 `pre_validate` 的活，它对所有调度器一视
同仁，在这里抄一遍只会多出一处会和它跑偏的判断。自检不过是**报错**，不是警告：`config` 说
四段、计划写了三段，那两边必有一个是错的，接着往下跑只会在更远的地方炸。

`produced_by` 保持手写计划自己的那一个（也就是 jsonl 的 header 里写的那个），**不被覆盖**：
接口文档第 15 节"`Plan.produced_by` 由 `build_plan` 写成 `<name>(<options 的 repr>)`"说的是
`Scheduler` 那条路；走 `PlanScheduler` 这条路时 `build_plan` 把 `Plan` 原样交出去，实测如此，
由 `../tests/test_manual_plan.py::TestProducedBy` 把守。这样更合用：一份手写计划的出处是写它
的人，而不是"manual_plan 这个调度器"。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..graph import GraphConfig, Plan
from ..options import SchedulerOptions
from ..registry import register


@dataclass(frozen=True)
class ManualPlanOptions(SchedulerOptions):
    """`plan`：**已经解析好的 `Plan` 对象，不是路径字符串**。"""

    plan: Plan

    def __post_init__(self) -> None:
        if not isinstance(self.plan, Plan):
            raise ValueError(
                "plan 必须是一份已经解析好的 Plan 对象，不是路径——读文件是计划文件加载器"
                "的活（决策表 2.11），路径永远不进调度器。拿到的是 "
                f"{type(self.plan).__name__}：{self.plan!r}"
            )


class ManualPlan:
    """整份节点表由人给定。`PlanScheduler`，不走展开器。"""

    name = "manual_plan"
    options_cls = ManualPlanOptions
    #: 整份计划直接来自 options，不看任何代价。
    #: 这一行是 cost_fields 这处声明落地时（卡 004）补的，口径见 docs/接口.md 第 17 节。
    cost_fields = ()

    def create_schedule(self, config: GraphConfig, options: ManualPlanOptions) -> Plan:
        """自检三个计数，然后原样交出 `options.plan`。不做任何 IO。"""
        plan = options.plan
        for field_name in ("num_stages", "num_microbatches", "num_layer_groups"):
            from_plan = getattr(plan, field_name)
            from_config = getattr(config, field_name)
            if from_plan != from_config:
                raise ValueError(
                    f"manual_plan：手写计划和 config 的 {field_name} 对不上——"
                    f"计划里是 {from_plan}、config 里是 {from_config}"
                )
        return plan


register(ManualPlan.name, ManualPlan())
