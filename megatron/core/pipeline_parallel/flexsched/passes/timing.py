# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""pass `add_time`：离散事件模拟，给**所有**节点填 `start_time` / `end_time`。

它跑在 `insert_comm_nodes` **之后**（决策表 4.12），所以通信节点这时已经在计划里了，
它一视同仁地给每个节点算时间。

**这个 pass 顺手就是依赖环检测器**，不用另写图算法：能跑完就说明"各 stage 按列表顺序
执行"这个约束下的依赖图是可实现的；扫不动了就报 `DependencyCycleError`，并打印每个
stage 卡在哪个节点、在等什么。

节点的时长
----------

============  ==========================================================
节点          时长
============  ==========================================================
`F`           `config.cost_f[stage]`
`BW`          `config.cost_b[stage]`
`SEND_*`      `config.cost_comm[min(stage, comm_peer_stage)]`
`RECV_*`      同上（一次传输的两端是同一条链路）
============  ==========================================================

**链路代价是通信节点自己的时长，不是"边上的权重"**（决策表 4.12）。原来 `add_time` 跑在
插收发节点之前，只能把 `cost_comm` 加在两个计算节点之间的那条边上，于是通信节点没有时间、
而且等于有了第二份计时模型。两份模型会漂移 —— 和 4.7 同一个道理。

能开始的条件
------------

**计算节点**（两条）：

1. 本 stage 列表里排在它前面的节点全都已经结束（所以只看每个 stage 的队首）；
2. 它的前驱（`get_prev_key`）已经结束。**不再额外加链路代价** —— 跨 stage 的那段时间
   现在由 `RECV_*` 节点自己占着，而 `RECV_*` 就排在消费者前面（`validate_comm` 把守这条）。

**通信节点**：按**批**算，不是按个算。一批（`comm_flush.collect_batch` 切出来的那一段）
是一次 `batch_isend_irecv`，**是个 rendezvous**（决策表 4.11）。记一批的**提交时刻**为
本 stage 上它前面那个节点的结束时刻（批排在队首就是 0），则批里每个节点：

    start = max(本批的提交时刻, 对端那一批的提交时刻)
    end   = start + 这条链路的 cost_comm

于是**一对收发的 `start` / `end` 两边算出来必然相同**：两边取的都是同样那两个提交时刻的
较大者。本 stage 要等这一批**全部**结束才能往下走（`stage_free = max(批内各节点的 end)`），
这和"一批里每个 op 都有对端才算完成"一致。

为什么用"对端那一批的提交时刻"而不是"对端那个节点的结束时刻"：同一批里的两个 op 是**一起
提交、并发完成**的，谁也不等谁。按"对端节点结束"算会立刻出现循环 —— 1F1B 稳态里 stage 0
的 `{SEND_ACT, RECV_GRAD}` 和 stage 1 的 `{SEND_GRAD, RECV_ACT}` 正好互为对端，各自要等对方
那一批里的一个 op 结束，谁都动不了。改成"对端那一批的提交时刻"就没有环：提交时刻只取决于
两个 stage 上**严格更早**的节点。

算出来的时间**只供检查和对照**（`docs/接口.md` 第 3 节第 9、10 行），不参与运行时决策；
PR 8 的真实时间线要和它并排比，所以通信节点也得有时间 —— 这正是把这个 pass 挪到插收发
之后的理由。

一个边界要知道：`add_time` 按计划里**实际有的**节点算。在 `insert_comm_nodes` 之前单独调
它（或者计划缺收发节点），跨 stage 的链路代价就没人占，算出来的时间会偏乐观。
`run_passes` 的顺序保证了正常路径上不会这样，而"该有的收发节点不在"由 `validate_comm` 的位置检查
拦住（决策表 4.13）。
"""

from __future__ import annotations

from .. import comm_flush
from ..graph import GraphConfig, OpType, Plan
from .errors import (
    CommDeadlockError,
    DependencyCycleError,
    PlanValidationError,
    fmt_key,
    locate,
)

# 计划描述的是训练。和 `validate_comm` 一样固定按 forward_only=False 切批：两边必须切得一样，
# 否则时间和死锁判定会对不上（决策表 4.7）。
_FORWARD_ONLY = False


def add_time(plan: Plan, config: GraphConfig) -> Plan:
    """给每个节点填 `start_time` / `end_time`，返回同一个 `plan`。

    扫不动但还有节点没排上就抛 `DependencyCycleError`；通信节点缺 `comm_pair_id`、
    `comm_peer_stage` 或者对端不在计划里，抛 `PlanValidationError`。
    """
    _check_shapes(plan, config)
    batch_start_at, batch_members = _batch_index(plan)
    peer_at = _peer_index(plan)

    scheduled = {}  # NodeKey -> Node（已经排上的计算节点）
    cursors = [0] * len(plan.stages)
    stage_free = [0.0] * len(plan.stages)
    remaining = sum(len(nodes) for nodes in plan.stages)

    while remaining:
        progressed = False
        for stage, nodes in enumerate(plan.stages):
            while cursors[stage] < len(nodes):
                node = nodes[cursors[stage]]
                if node.op.is_computation():
                    ready = _compute_ready(node, plan, scheduled)
                    if ready is None:
                        break
                    node.start_time = max(stage_free[stage], ready)
                    node.end_time = node.start_time + _compute_cost(node, config)
                    stage_free[stage] = node.end_time
                    scheduled[node.key()] = node
                    cursors[stage] += 1
                    remaining -= 1
                else:
                    members = batch_members[(stage, cursors[stage])]
                    if not _time_batch(
                        plan, config, stage, members, peer_at, batch_start_at
                    ):
                        break
                    stage_free[stage] = max(nodes[index].end_time for index in members)
                    cursors[stage] += len(members)
                    remaining -= len(members)
                progressed = True
        if not progressed:
            raise _stall_error(plan, cursors, scheduled, peer_at, batch_start_at)
    return plan


def _check_shapes(plan: Plan, config: GraphConfig) -> None:
    """计划和 config 必须是同一副规模，通信节点必须填好对端和 `comm_pair_id`。"""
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
            f"plan.num_stages={plan.num_stages}。先过 `pre_validate`"
        )
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            if node.op.is_computation():
                continue
            where = locate(stage, index, node)
            if node.comm_pair_id is None or node.comm_peer_stage is None:
                raise PlanValidationError(
                    f"add_time：{where} 的 comm_pair_id={node.comm_pair_id}、"
                    f"comm_peer_stage={node.comm_peer_stage}，通信节点这两个字段都得有"
                    f"（它们由 insert_comm_nodes 填）"
                )
            if not 0 <= node.comm_peer_stage < len(plan.stages):
                raise PlanValidationError(
                    f"add_time：{where} 的 comm_peer_stage={node.comm_peer_stage} 越界，"
                    f"合法范围是 [0, {len(plan.stages)})"
                )
            if node.comm_peer_stage == stage:
                raise PlanValidationError(
                    f"add_time：{where} 的 comm_peer_stage 指着自己（stage {stage}），"
                    f"一次传输的两端必须在不同的 stage 上"
                )


def _batch_index(plan: Plan):
    """把每个 stage 的通信节点按 `comm_flush.collect_batch` 切成批。

    返回两张表：`(stage, 下标) → 本批起始下标`，和 `(stage, 起始下标) → 批内下标列表`。
    切批只调共用的那一份判据，不自己写（决策表 4.7）。
    """
    batch_start_at = {}
    batch_members = {}
    for stage, nodes in enumerate(plan.stages):
        index = 0
        while index < len(nodes):
            if not nodes[index].op.is_communication():
                index += 1
                continue
            members = comm_flush.collect_batch(nodes, index, _FORWARD_ONLY)
            batch_members[(stage, index)] = members
            for member in members:
                batch_start_at[(stage, member)] = index
            index += len(members)
    return batch_start_at, batch_members


def _peer_index(plan: Plan):
    """`(stage, 下标) → 对端的 (stage, 下标)`，按 `comm_pair_id` 配对。

    配不上的留空（取不到时由调用方报错），因为"收发不配对"的详细报告是 `validate_comm` 的活。
    """
    by_pair = {}
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            if node.op.is_communication():
                by_pair.setdefault(node.comm_pair_id, []).append((stage, index, node))

    peer_at = {}
    for members in by_pair.values():
        if len(members) != 2:
            continue
        (stage_a, index_a, node_a), (stage_b, index_b, node_b) = members
        if node_b.op is not node_a.op.peer_type():
            continue
        if node_a.comm_peer_stage != stage_b or node_b.comm_peer_stage != stage_a:
            continue
        peer_at[(stage_a, index_a)] = (stage_b, index_b)
        peer_at[(stage_b, index_b)] = (stage_a, index_a)
    return peer_at


def _compute_cost(node, config: GraphConfig) -> float:
    """计算节点的时长。`F` 取 `cost_f[stage]`，`BW` 取 `cost_b[stage]`。"""
    costs = config.cost_f if node.op is OpType.F else config.cost_b
    return costs[node.stage]


def _comm_cost(node, config: GraphConfig) -> float:
    """通信节点的时长：这条链路一次传输的耗时。

    `cost_comm[i]` 是 stage i 与 stage i+1 之间一次传输的耗时，相邻两个 stage 取小的
    那个就是链路号。
    """
    return config.cost_comm[min(node.stage, node.comm_peer_stage)]


def _compute_ready(node, plan: Plan, scheduled):
    """计算节点的前驱给出的最早开始时刻；前驱还没排上就返回 `None`。

    **不加链路代价**：跨 stage 的那段时间由 `RECV_*` 节点自己占着（决策表 4.12）。
    """
    prev_key = node.get_prev_key(plan.num_layer_groups)
    if prev_key is None:
        return 0.0
    prev = scheduled.get(prev_key)
    if prev is None:
        return None
    return prev.end_time


def _post_time(plan: Plan, stage: int, batch_start: int):
    """一批的提交时刻：本 stage 上它前面那个节点的结束时刻；排在队首就是 0。

    还没算出来（前面那个节点没排上）就返回 `None`。
    """
    if batch_start == 0:
        return 0.0
    return plan.stages[stage][batch_start - 1].end_time


def _time_batch(plan, config, stage, members, peer_at, batch_start_at) -> bool:
    """给一批通信节点填时间。对端那一批还没提交就什么都不改，返回 `False`。"""
    nodes = plan.stages[stage]
    mine = _post_time(plan, stage, members[0])
    if mine is None:
        return False

    times = []
    for index in members:
        node = nodes[index]
        peer_position = peer_at.get((stage, index))
        if peer_position is None:
            raise PlanValidationError(
                f"add_time：{locate(stage, index, node)} 配不上对端"
                f"（comm_pair_id={node.comm_pair_id}）：收发不配对。"
                f"详细报告由 `validate_comm` 给出"
            )
        peer_stage, peer_index = peer_position
        theirs = _post_time(plan, peer_stage, batch_start_at[(peer_stage, peer_index)])
        if theirs is None:
            return False  # 等对端那一批被提交
        start = max(mine, theirs)
        times.append((node, start, start + _comm_cost(node, config)))

    for node, start, end in times:
        node.start_time = start
        node.end_time = end
    return True


def _stall_error(plan: Plan, cursors, scheduled, peer_at, batch_start_at):
    """扫不动时该抛哪个异常，带上"谁卡在哪、在等什么"。

    **异常类型按根因分，判法只有一句**：把通信节点全摘掉，只按计算节点的依赖
    （`get_prev_key`）和各 stage 的次序，这份计划走得通吗？

    * **走不通** → `DependencyCycleError`：依赖有环或者有节点不可达，这是本 pass 本来
      就该查的那件事，插不插收发节点都一样卡。
    * **走得通** → `CommDeadlockError`：依赖没问题，是收发配不上。**详细的死锁报告是
      `validate_comm` 的活**（它按批模拟，能说出每个 stage 在等哪个
      `comm_pair_id`、对端在哪），单独跑它就能拿到。

    不能按"卡住的那个节点是计算还是通信"来分：`RECV_*` 就插在消费它的计算节点前面，所以
    一个计算节点卡住时，本 stage 的队首**看起来**是那个接收节点。

    为什么本 pass 也会在通信上扫不动：一批的提交时刻取决于本 stage 上它前面那个节点，
    而那个节点要等本 stage 当前这一批算完 —— 两个 stage 的批互相等对方更靠后的节点时，
    这条链就成环了。这种计划 `validate_comm` 一定也判死锁（本 pass 的条件更松：它只要对端那一批
    的**提交时刻**，`validate_comm` 要对端那一批**正挂在那里**），所以**本 pass 不会出现 `validate_comm`
    放过、这里却卡住的假阳性**。
    """
    position_of = {}
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            if node.op.is_computation():
                position_of[node.key()] = (stage, index)

    details = []
    for stage, nodes in enumerate(plan.stages):
        index = cursors[stage]
        if index >= len(nodes):
            details.append(f"  stage {stage}：全部排完")
            continue
        node = nodes[index]
        if node.op.is_computation():
            waiting = _compute_waiting(node, plan, scheduled, position_of)
        else:
            waiting = _comm_waiting(plan, stage, index, peer_at, batch_start_at)
        details.append(f"  {locate(stage, index, node)} {waiting}")

    total = sum(len(nodes) - cursors[s] for s, nodes in enumerate(plan.stages))
    if not _computations_alone_can_run(plan):
        head = (
            f"add_time 扫不动了：还有 {total} 个节点排不上，说明依赖有环或者有节点不可达。"
            f"各 stage 卡住的位置："
        )
        return DependencyCycleError("\n".join([head] + details))
    head = (
        f"add_time 扫不动了：还有 {total} 个节点排不上。把通信节点全摘掉只看计算节点的"
        f"依赖是走得通的，所以问题在收发配不上，不是依赖环。"
        f"**详细的死锁报告单独跑 validate_comm**，它按批模拟，能说出每个 stage "
        f"在等哪个 comm_pair_id、对端在哪。各 stage 卡住的位置："
    )
    return CommDeadlockError("\n".join([head] + details))


def _computations_alone_can_run(plan: Plan) -> bool:
    """把通信节点全摘掉，只按计算节点的依赖和各 stage 的次序，这份计划走得通吗。

    用来分清"扫不动"的根因（见 `_stall_error`）。只问能不能走通，不算时间。
    """
    lists = [[node for node in nodes if node.op.is_computation()] for nodes in plan.stages]
    done = set()
    cursors = [0] * len(lists)
    remaining = sum(len(nodes) for nodes in lists)
    while remaining:
        progressed = False
        for stage, nodes in enumerate(lists):
            while cursors[stage] < len(nodes):
                node = nodes[cursors[stage]]
                prev_key = node.get_prev_key(plan.num_layer_groups)
                if prev_key is not None and prev_key not in done:
                    break
                done.add(node.key())
                cursors[stage] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            return False
    return True


def _compute_waiting(node, plan: Plan, scheduled, position_of) -> str:
    prev_key = node.get_prev_key(plan.num_layer_groups)
    if prev_key is None:
        return "没有前驱（本不该卡住）"
    if prev_key in scheduled:
        return f"在等 {fmt_key(prev_key)}（它已经排完了，本不该卡住）"
    if prev_key in position_of:
        prev_stage, prev_index = position_of[prev_key]
        return (
            f"在等前驱 {fmt_key(prev_key)}，它是 stage {prev_stage} 第 {prev_index} "
            f"个节点，也还没排上"
        )
    return f"在等前驱 {fmt_key(prev_key)}，但计划里没有这个节点"


def _comm_waiting(plan: Plan, stage, index, peer_at, batch_start_at) -> str:
    node = plan.stages[stage][index]
    peer_position = peer_at.get((stage, index))
    if peer_position is None:
        return (
            f"在等 comm_pair_id={node.comm_pair_id} 的对端，但计划里配不上"
            f"（收发不配对）"
        )
    peer_stage, peer_index = peer_position
    peer_batch_start = batch_start_at[(peer_stage, peer_index)]
    return (
        f"在等 comm_pair_id={node.comm_pair_id} 的对端那一批被提交：对端是 stage "
        f"{peer_stage} 第 {peer_index} 个节点，它那一批从第 {peer_batch_start} 个节点"
        f"开始，而 stage {peer_stage} 第 {peer_batch_start - 1} 个节点还没排上"
    )
