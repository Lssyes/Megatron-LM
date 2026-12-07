# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""pass 3：`add_time` —— 离散事件模拟，填 `start_time` / `end_time`。

**这个 pass 顺手就是依赖环检测器**，不用另写图算法：能跑完就说明依赖图在"各 stage
按列表顺序执行"这个约束下是可实现的；扫不动了就说明有环或者有节点不可达，报
`DependencyCycleError` 并打印每个 stage 卡在哪个节点、在等哪个前驱。

一个节点能开始，要同时满足三件事：

1. 本 stage 列表里排在它前面的节点全都已经结束（所以只看每个 stage 的队首）；
2. 它的前驱节点已经结束；
3. 前驱在别的 stage 时，再加上那条链路的 `config.cost_comm[min(两个 stage)]`。

节点自己的耗时：`F` 用 `config.cost_f[stage]`，`BW` 用 `config.cost_b[stage]`
（两个都是逐 stage 的元组，所以支持异构）。

`start_time = max(本 stage 空出来的时刻, 前驱给出的最早时刻)`。

算出来的时间**只供检查和对照**（`docs/接口.md` 第 3 节第 9、10 行），不参与运行时
决策；PR 8 的真实时间线要和它并排比。

反复扫到不动为止。每一轮里一个 stage 能连着推进好几个节点，这只影响跑得快不快：
每个节点的开始时刻只取决于它的前驱和它在本 stage 的前一个节点，所以不管按什么顺序
求出来，结果都是同一组数。
"""

from __future__ import annotations

from ..graph import GraphConfig, OpType, Plan
from .errors import DependencyCycleError, PlanValidationError, fmt_key, locate


def add_time(plan: Plan, config: GraphConfig) -> Plan:
    """填每个计算节点的 `start_time` / `end_time`，返回同一个 `plan`。

    扫不动但还有节点没排上就抛 `DependencyCycleError`。
    """
    _check_shapes(plan, config)

    scheduled = {}  # NodeKey -> Node（已经排上的）
    cursors = [0] * len(plan.stages)
    stage_free = [0.0] * len(plan.stages)
    remaining = sum(len(nodes) for nodes in plan.stages)

    while remaining:
        progressed = False
        for stage, nodes in enumerate(plan.stages):
            while cursors[stage] < len(nodes):
                node = nodes[cursors[stage]]
                ready = _ready_time(node, plan, config, scheduled)
                if ready is None:
                    break
                node.start_time = max(stage_free[stage], ready)
                node.end_time = node.start_time + _cost(node, config)
                stage_free[stage] = node.end_time
                scheduled[node.key()] = node
                cursors[stage] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise DependencyCycleError(_stall_message(plan, cursors, scheduled))
    return plan


def _check_shapes(plan: Plan, config: GraphConfig) -> None:
    """计划和 config 必须是同一副规模，而且输入里只能有计算节点。"""
    for name, got, want in (
        ("num_stages", config.num_stages, plan.num_stages),
        ("num_microbatches", config.num_microbatches, plan.num_microbatches),
        ("num_layer_groups", config.num_layer_groups, plan.num_layer_groups),
    ):
        if got != want:
            raise PlanValidationError(
                f"add_time：config.{name}={got} 和 plan.{name}={want} 不一致，"
                f"这两份东西必须描述同一副规模"
            )
    if len(plan.stages) != plan.num_stages:
        raise PlanValidationError(
            f"add_time：plan.stages 有 {len(plan.stages)} 层，但 "
            f"plan.num_stages={plan.num_stages}。先过 pass 1 pre_validate"
        )
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            if not node.op.is_computation():
                raise PlanValidationError(
                    f"add_time：{locate(stage, index, node)} 是通信节点。这个 pass 只能"
                    f"在插收发节点（pass 4）之前跑：通信节点没有 cost_f / cost_b，"
                    f"它们的时间不在本 pass 的范围里"
                )


def _cost(node, config: GraphConfig) -> float:
    """节点自己的耗时。`F` 取 `cost_f[stage]`，`BW` 取 `cost_b[stage]`。"""
    costs = config.cost_f if node.op is OpType.F else config.cost_b
    return costs[node.stage]


def _ready_time(node, plan: Plan, config: GraphConfig, scheduled):
    """前驱给出的最早开始时刻；前驱还没排上就返回 `None`。

    前驱在别的 stage 时加上该链路的 `cost_comm[min(两个 stage)]`：`cost_comm[i]` 是
    stage i 与 stage i+1 之间一次传输的耗时，相邻两个 stage 取小的那个就是链路号。
    """
    prev_key = node.get_prev_key(plan.num_layer_groups)
    if prev_key is None:
        return 0.0
    prev = scheduled.get(prev_key)
    if prev is None:
        return None
    ready = prev.end_time
    if prev.stage != node.stage:
        ready += config.cost_comm[min(prev.stage, node.stage)]
    return ready


def _stall_message(plan: Plan, cursors, scheduled) -> str:
    """扫不动时的报错信息：每个 stage 卡在哪个节点、在等哪个前驱、那个前驱在哪。"""
    position = {}
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            position[node.key()] = (stage, index)

    stuck = sum(len(nodes) - cursors[s] for s, nodes in enumerate(plan.stages))
    lines = [
        f"add_time 扫不动了：还有 {stuck} 个节点排不上，说明依赖有环或者有节点不可达。"
        f"各 stage 卡住的位置："
    ]
    for stage, nodes in enumerate(plan.stages):
        index = cursors[stage]
        if index >= len(nodes):
            lines.append(f"  stage {stage}：全部排完")
            continue
        node = nodes[index]
        prev_key = node.get_prev_key(plan.num_layer_groups)
        if prev_key is None:
            waiting = "没有前驱（本不该卡住）"
        elif prev_key in scheduled:
            waiting = f"在等 {fmt_key(prev_key)}（它已经排完了，本不该卡住）"
        elif prev_key in position:
            prev_stage, prev_index = position[prev_key]
            waiting = (
                f"在等前驱 {fmt_key(prev_key)}，它是 stage {prev_stage} 第 "
                f"{prev_index} 个节点，也还没排上"
            )
        else:
            waiting = f"在等前驱 {fmt_key(prev_key)}，但计划里没有这个节点"
        lines.append(f"  {locate(stage, index, node)} {waiting}")
    return "\n".join(lines)
