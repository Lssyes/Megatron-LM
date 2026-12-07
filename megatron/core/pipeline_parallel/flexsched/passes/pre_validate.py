# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""`pre_validate` —— 只做静态检查，一个字段都不改。

调度器交出来的计划先过这一关。这里拦住的全是"人或调度器写错了"的问题，而且每一条
都带定位信息（哪个 stage、哪个节点、违反了第几条），不只说"计划不合法"。

要拦住的七条（编号就是报错信息里的编号）：

====  ====================================================================
规则  内容
====  ====================================================================
0     `len(plan.stages)` 必须等于 `plan.num_stages`。空 stage 也要留一个空列表
      占位，因为外层下标就是 stage 号（`docs/接口.md` 第 6 节）。
1     `plan.stages[i]` 里每个节点的 `stage` 字段必须等于 `i`。
2     每个 `(layer_group, mb)` 的 `F` 恰好一次（不许漏、不许重复）。
3     每个 `(layer_group, mb)` 的 `BW` 恰好一次。
4     同一个 stage 的列表里，某个 `(layer_group, mb)` 的 `BW` 不许排在它的 `F` 之前。
5     输入里不许出现通信节点。收发是 `insert_comm_nodes` 插的，这一关之前不该有。
6     `mb` 必须在 `[0, num_microbatches)`，`layer_group` 必须在
      `[0, num_layer_groups)`。
====  ====================================================================

规则 0 不在任务卡列的六条里，但它是规则 1 的地基（`plan.stages` 的长度和
`num_stages` 不一致时，"stage 字段应该等于下标"这句话本身就没意义了），而且
`docs/接口.md` 第 6 节已经明文要求空 stage 留空列表，所以在这里一并拦住。

检查顺序是有讲究的：**先逐节点查规则 1、5、6，再查计数和次序**。因为 `mb` 或
`layer_group` 越界时，拿它们做计数的键会把错误传染给规则 2、3，报出来的信息就不是
第一现场了。
"""

from __future__ import annotations

from ..graph import OpType, Plan
from .errors import PlanValidationError, locate


def pre_validate(plan: Plan) -> Plan:
    """静态检查一份只有计算节点的计划。不合法就抛 `PlanValidationError`。

    不改任何字段；原样返回传进来的那个 `plan`，只为了能和别的 pass 串起来写。
    """
    _check_shape(plan)
    _check_nodes(plan)
    _check_counts(plan)
    _check_order(plan)
    return plan


def _check_shape(plan: Plan) -> None:
    """规则 0：`len(plan.stages)` 和 `num_stages` 必须一致。"""
    if len(plan.stages) != plan.num_stages:
        raise PlanValidationError(
            f"pre_validate 规则 0：plan.stages 有 {len(plan.stages)} 层，"
            f"但 plan.num_stages={plan.num_stages}。外层下标就是 stage 号，"
            f"某个 stage 没有节点时也要留一个空列表占位"
        )


def _check_nodes(plan: Plan) -> None:
    """逐节点查规则 1、5、6。"""
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            where = locate(stage, index, node)
            if node.op.is_communication():
                raise PlanValidationError(
                    f"pre_validate 规则 5：{where} 是通信节点。这个 pass 的输入只能有"
                    f"计算节点（F / BW），收发节点由 `insert_comm_nodes` 插入"
                )
            if node.stage != stage:
                raise PlanValidationError(
                    f"pre_validate 规则 1：{where} 的 stage 字段是 {node.stage}，"
                    f"但它在 plan.stages[{stage}] 里。plan.stages[i] 里每个节点的 "
                    f"stage 都必须等于 i"
                )
            if not 0 <= node.mb < plan.num_microbatches:
                raise PlanValidationError(
                    f"pre_validate 规则 6：{where} 的 mb={node.mb} 越界，"
                    f"合法范围是 [0, {plan.num_microbatches})"
                )
            if not 0 <= node.layer_group < plan.num_layer_groups:
                raise PlanValidationError(
                    f"pre_validate 规则 6：{where} 的 layer_group={node.layer_group} 越界，"
                    f"合法范围是 [0, {plan.num_layer_groups})"
                )


def _check_counts(plan: Plan) -> None:
    """规则 2、3：每个 `(layer_group, mb)` 的 `F` 和 `BW` 各恰好一次。"""
    seen = {}
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            seen.setdefault((node.op, node.layer_group, node.mb), []).append(
                (stage, index, node)
            )

    rules = {OpType.F: 2, OpType.BW: 3}
    for op, rule in rules.items():
        for layer_group in range(plan.num_layer_groups):
            for mb in range(plan.num_microbatches):
                places = seen.get((op, layer_group, mb), [])
                if len(places) == 1:
                    continue
                target = f"(layer_group={layer_group}, mb={mb}) 的 {op.name}"
                if not places:
                    raise PlanValidationError(
                        f"pre_validate 规则 {rule}：{target} 一次也没出现（漏做）。"
                        f"每个 (layer_group, mb) 的 {op.name} 必须恰好一次"
                    )
                where = "、".join(locate(s, i, n) for s, i, n in places)
                raise PlanValidationError(
                    f"pre_validate 规则 {rule}：{target} 出现了 {len(places)} 次（重复）："
                    f"{where}。每个 (layer_group, mb) 的 {op.name} 必须恰好一次"
                )


def _check_order(plan: Plan) -> None:
    """规则 4：同一个 stage 的列表里，`BW` 不许排在同一个 `(layer_group, mb)` 的 `F` 之前。

    只在**同一个 stage 的列表里**比较位置：两者落在不同 stage 时，谁先谁后由依赖和
    各自的列表顺序决定，那是 `add_time` 的离散事件模拟管的事（走不动它会报环）。

    跑到这里时规则 2、3 已经过了，所以同一个 `(op, layer_group, mb)` 在整份计划里只
    出现一次，下面那张表每个键只会被写一次。
    """
    for stage, nodes in enumerate(plan.stages):
        at = {}
        for index, node in enumerate(nodes):
            at[(node.op, node.layer_group, node.mb)] = (index, node)
        for index, node in enumerate(nodes):
            if node.op is not OpType.BW:
                continue
            layer_group, mb = node.layer_group, node.mb
            forward = at.get((OpType.F, layer_group, mb))
            if forward is None:
                continue
            bw_index, bw_node = index, node
            f_index, f_node = forward
            if bw_index < f_index:
                raise PlanValidationError(
                    f"pre_validate 规则 4："
                    f"{locate(stage, bw_index, bw_node)} 排在它的前向"
                    f"{locate(stage, f_index, f_node)}之前。"
                    f"同一个 stage 的列表里，(layer_group={layer_group}, mb={mb}) 的 "
                    f"BW 必须排在它的 F 之后"
                )
