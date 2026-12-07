# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""flexsched：可扩展的流水线并行调度计划（plan）。

本包分三层（详见 `docs/接口.md`）：

1. 调度器：纯函数，只写计算节点（``F`` / ``BW``），不写通信。
2. post-processing：一串 pass，自动补齐依赖、对端 stage、时间、收发节点。
3. 运行时：哑执行器，按节点列表顺序执行，不做任何调度决策。

本包第 1 到第 5 个 PR 的代码是纯 Python：不依赖 torch，也不依赖本仓库其他
模块，审阅的人在自己的笔记本上就能跑全部测试。

许可证与归属见本目录 ``LICENSE-NOTICE.md``；对上游已有文件的改动逐条记在本
目录 ``上游改动清单.md``。
"""

from .expander import expand_launch_counts, validate_launch_counts
from .graph import COST_FIELD_NAMES, GraphConfig, Node, NodeKey, OpType, Plan
from .options import SchedulerOptions
from .plan_io import plan_from_jsonl, plan_to_jsonl, read_plan, write_plan
from .registry import (
    SCHEDULERS,
    PlanScheduler,
    Scheduler,
    build_options,
    build_plan,
    get_cost_fields,
    get_options_cls,
    get_scheduler,
    register,
)

# 放在最后：导入内置调度器就等于把它们注册上，而注册要先有 registry。
from . import schedulers  # noqa: E402  # isort: skip

__all__ = [
    "COST_FIELD_NAMES",
    "GraphConfig",
    "Node",
    "NodeKey",
    "OpType",
    "Plan",
    "PlanScheduler",
    "SCHEDULERS",
    "Scheduler",
    "SchedulerOptions",
    "build_options",
    "build_plan",
    "expand_launch_counts",
    "get_cost_fields",
    "get_options_cls",
    "get_scheduler",
    "plan_from_jsonl",
    "plan_to_jsonl",
    "read_plan",
    "register",
    "schedulers",
    "validate_launch_counts",
    "write_plan",
]
