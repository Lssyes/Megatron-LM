# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""`add_time`：离散事件模拟，给**所有**节点填 `start_time` / `end_time`。

它跑在 `insert_comm_nodes` **之后**（决策表 4.12），所以通信节点这时已经在计划里了。

**本模块按非阻塞收发建模**，唯一来源是技术方案第十二章（决策表 1.4a：用户定了"连非阻塞
一起做"）。四条语义照 12.1：

====================  ====================================================
节点                  语义
====================  ====================================================
`SEND_*`              **post 一个 isend**，非阻塞，拿到 handle 立刻返回
`RECV_*`              **post 一个 irecv** 到预分配的缓冲区，立刻返回
消费某个 recv 的计算   **先等那个 recv 的 handle**，再算
====================  ====================================================

时间模型（本次改造的核心，三句话）
-----------------------------------

1. **post 不花本 stage 的时间，也不是会合点。** 一个通信节点的
   `start_time` = 本 stage 走到它时的时刻；本 stage 的时间线**不因为它而前进**。
   于是一段连续的通信节点**全部在同一时刻 post** —— 同一批内并发（决策表 4.11），
   这条性质不变。
2. **一次传输的到达时刻** = `max(两端各自 post 的时刻) + 这条链路的 cost_comm`。
   数据要两端都 post 了才流得动，但那是**数据何时到**，不是**谁被挡住**。
   一对收发的 `end_time` 就是这个到达时刻，**两边必然相同**；`start_time` 则各是各的
   post 时刻，可以不同。
3. **等待只发生在消费点。** 一个计算节点的开始时刻是三样的较大者：本 stage 空出来的
   时刻、它的前驱结束的时刻、以及**它要消费的那个 `RECV_*` 的到达时刻**。

依赖边挂在哪（12.3a，这条最容易写错）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

====================================  ==========================================
边                                    对不对
====================================  ==========================================
`SEND_*` → **`RECV_*` 节点本身**      **错**。`RECV_*` 是"post 一个 irecv"，
                                      **post 根本不需要对端 SEND**。当成调度依赖，
                                      会在**其实能跑**的计划上报成环（假阳性）
`SEND_*` → **消费那个 `RECV_*` 的**   **对**。消费者要等 handle，handle 要对端
**计算节点**                          send 配上才完成
====================================  ==========================================

本模块就是照后者写的，而且是**结构上**保证的：主循环里通信节点**无条件 post**（一个
`continue`，不看对端），只有计算节点会被 `_compute_ready` 挡住；挡它的那一项是
`recv.end_time`（到达时刻）。所以"对端迟迟不发"表现为**消费者**排不上，不会表现为
**接收**排不上。`tests/test_add_time.py::NonBlockingPostTest` 把这条钉住。

于是通信节点的 `end_time - start_time` **不再等于** `cost_comm`：它是"从 post 到到达"
的跨度，里面含着等对端 post 的那一段。真正的链路耗时仍然只算一次。

和改造前（阻塞模型）的差别
~~~~~~~~~~~~~~~~~~~~~~~~~~

阻塞模型里一批是会合点：本 stage 要等这一批里每个 op 都有对端才能往下走，所以
`stage_free` 要推进到整批结束。那套模型准确刻画了当时那套阻塞原语，**而且正是它把
"δ≥3 死锁"照出来的**；前提变了（1.4a），模型跟着变。

**死锁条件也跟着变了（12.3）**：post 永不阻塞 ⇒ 一个 stage 总能走到它下一个等待点 ⇒
循环等待只可能出现在消费点 ⇒ 而消费点之间的先后**就是计划里本来那张依赖图**。所以
**通信死锁退化成依赖环**，也就是本 pass 一直在查的那件事。两个直接后果：

* 本模块不再需要"把卡住的根因分成依赖环 / 通信死锁"那套判定（卡 002 加的），因为
  通信节点永远不会卡住游标 —— 卡住的队首一定是计算节点。扫不动就是依赖环，一种。
* `validate_comm` 里那段会合点模拟也去掉了，它只剩三条静态检查（见该模块）。

算出来的时间**只供检查和对照**（`docs/接口.md` 第 3 节第 9、10 行），不参与运行时决策；
PR 8 的真实时间线要和它并排比。

一个边界要知道：`add_time` 按计划里**实际有的**节点算。在 `insert_comm_nodes` 之前单独
调它（或者计划缺收发节点），跨 stage 的那段等待就没人表示，算出来的时间会偏乐观。
`run_passes` 的顺序保证了正常路径上不会这样，而"该有的收发节点不在"由 `validate_comm`
的位置检查拦住（决策表 4.13）。
"""

from __future__ import annotations

from ..graph import GraphConfig, OpType, Plan
from .errors import DependencyCycleError, PlanValidationError, fmt_key, locate

#: 一个接收节点的消费者是哪种 op（决策表 4.8：接收的 `layer_group` 就是消费者的）。
_CONSUMER_OP = {OpType.RECV_ACT: OpType.F, OpType.RECV_GRAD: OpType.BW}


def add_time(plan: Plan, config: GraphConfig) -> Plan:
    """给每个节点填 `start_time` / `end_time`，返回同一个 `plan`。

    扫不动但还有节点没排上就抛 `DependencyCycleError`（依赖有环或者有节点不可达）；
    通信节点缺 `comm_pair_id` / `comm_peer_stage`、或者对端不在计划里，抛
    `PlanValidationError`。
    """
    _check_shapes(plan, config)
    peer_at = _peer_index(plan)
    recv_for = _consumer_index(plan)

    scheduled = {}  # NodeKey -> Node（已经排上的计算节点）
    cursors = [0] * len(plan.stages)
    stage_free = [0.0] * len(plan.stages)

    while True:
        progressed = False
        for stage, nodes in enumerate(plan.stages):
            while cursors[stage] < len(nodes):
                node = nodes[cursors[stage]]
                if node.op.is_communication():
                    # post 不阻塞、也不花时间：记下 post 时刻就走，stage_free 不动。
                    node.start_time = stage_free[stage]
                    cursors[stage] += 1
                    progressed = True
                    continue
                ready = _compute_ready(node, plan, stage, cursors[stage], scheduled, recv_for)
                if ready is None:
                    break
                node.start_time = max(stage_free[stage], ready)
                node.end_time = node.start_time + _compute_cost(node, config)
                stage_free[stage] = node.end_time
                scheduled[node.key()] = node
                cursors[stage] += 1
                progressed = True
        if _resolve_arrivals(plan, config, peer_at):
            progressed = True
        if _all_done(plan, cursors):
            return plan
        if not progressed:
            raise DependencyCycleError(
                _stall_message(plan, cursors, scheduled, recv_for)
            )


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
                    f"（它们由 `insert_comm_nodes` 填）"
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


def _peer_index(plan: Plan):
    """`(stage, 下标) → 对端的 (stage, 下标)`，按 `comm_pair_id` 配对。

    配不上的留空；取不到时报错，因为"收发不配对"的详细报告是 `validate_comm` 的活。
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


def _consumer_index(plan: Plan):
    """`(stage, 计算节点的下标) → 它要消费的那个 `RECV_*``；没有就不在表里。

    消费关系按决策表 4.8 定位：同 stage、同 `layer_group`、同 `mb`，`RECV_ACT` 配 `F`、
    `RECV_GRAD` 配 `BW`。

    **只认排在消费者前面的接收。** 接收排到消费者后面是位置错，由 `validate_comm` 报
    （决策表 4.13）；本 pass 不替它报，也不拿一个还没 post 的接收去卡住时间线 —— 那样
    报出来的会是"依赖环"，怪错了对象。
    """
    recv_for = {}
    for stage, nodes in enumerate(plan.stages):
        recv_at = {}
        for index, node in enumerate(nodes):
            if node.op.is_recv():
                recv_at[(_CONSUMER_OP[node.op], node.layer_group, node.mb)] = (index, node)
            elif node.op.is_computation():
                found = recv_at.get((node.op, node.layer_group, node.mb))
                if found is not None and found[0] < index:
                    recv_for[(stage, index)] = found[1]
    return recv_for


def _compute_cost(node, config: GraphConfig) -> float:
    """计算节点的时长。`F` 取 `cost_f[stage]`，`BW` 取 `cost_b[stage]`。"""
    costs = config.cost_f if node.op is OpType.F else config.cost_b
    return costs[node.stage]


def _comm_cost(node, config: GraphConfig) -> float:
    """一次传输的链路耗时。

    `cost_comm[i]` 是 stage i 与 stage i+1 之间一次传输的耗时，相邻两个 stage 取小的
    那个就是链路号。
    """
    return config.cost_comm[min(node.stage, node.comm_peer_stage)]


def _compute_ready(node, plan: Plan, stage, index, scheduled, recv_for):
    """计算节点能开始的最早时刻；还等不到就返回 `None`。

    两个前提：前驱已经结束；要消费的那个接收**已经到达**（`end_time` 有值）。
    """
    ready = 0.0
    prev_key = node.get_prev_key(plan.num_layer_groups)
    if prev_key is not None:
        prev = scheduled.get(prev_key)
        if prev is None:
            return None
        ready = max(ready, prev.end_time)
    recv = recv_for.get((stage, index))
    if recv is not None:
        if recv.end_time is None:
            return None  # 对端还没 post，到达时刻还不知道
        ready = max(ready, recv.end_time)
    return ready


def _resolve_arrivals(plan: Plan, config: GraphConfig, peer_at) -> bool:
    """两端都 post 了的传输，算出到达时刻填进**两边**的 `end_time`。

    到达时刻 = `max(两端 post 的时刻) + cost_comm`。两边取的是同样那两个数，所以一对
    收发的 `end_time` 必然相同。
    """
    progressed = False
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            if not node.op.is_communication():
                continue
            if node.start_time is None or node.end_time is not None:
                continue
            peer_position = peer_at.get((stage, index))
            if peer_position is None:
                raise PlanValidationError(
                    f"add_time：{locate(stage, index, node)} 配不上对端"
                    f"（comm_pair_id={node.comm_pair_id}）：收发不配对。"
                    f"详细报告由 `validate_comm` 给出"
                )
            peer = plan.stages[peer_position[0]][peer_position[1]]
            if peer.start_time is None:
                continue  # 对端还没 post
            arrival = max(node.start_time, peer.start_time) + _comm_cost(node, config)
            node.end_time = arrival
            peer.end_time = arrival
            progressed = True
    return progressed


def _all_done(plan: Plan, cursors) -> bool:
    """所有节点都排完了、而且每个通信节点的到达时刻也算出来了。"""
    for stage, nodes in enumerate(plan.stages):
        if cursors[stage] < len(nodes):
            return False
        for node in nodes:
            if node.end_time is None:
                return False
    return True


def _stall_message(plan: Plan, cursors, scheduled, recv_for) -> str:
    """扫不动时的报错信息：每个 stage 卡在哪个节点、在等什么。

    卡住的队首一定是**计算节点** —— post 不阻塞，通信节点不会卡住游标（12.3）。
    """
    position_of = {}
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            if node.op.is_computation():
                position_of[node.key()] = (stage, index)

    stuck = sum(len(nodes) - cursors[s] for s, nodes in enumerate(plan.stages))
    lines = [
        f"add_time 扫不动了：还有 {stuck} 个节点排不上，说明依赖有环或者有节点不可达。"
        f"非阻塞模型下通信不会卡住游标（技术方案 12.3），所以卡住的一定是计算节点。"
        f"各 stage 卡住的位置："
    ]
    for stage, nodes in enumerate(plan.stages):
        index = cursors[stage]
        if index >= len(nodes):
            lines.append(f"  stage {stage}：全部排完")
            continue
        node = nodes[index]
        lines.append(
            f"  {locate(stage, index, node)} "
            f"{_waiting_for(node, plan, stage, index, scheduled, recv_for, position_of)}"
        )
    return "\n".join(lines)


def _waiting_for(node, plan: Plan, stage, index, scheduled, recv_for, position_of) -> str:
    recv = recv_for.get((stage, index))
    if recv is not None and recv.end_time is None:
        return (
            f"在等它要消费的那个 {recv.op.name}（comm_pair_id={recv.comm_pair_id}）到达，"
            f"而对端 stage {recv.comm_peer_stage} 还没 post 配对的发送"
        )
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
