# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""`validate_comm` —— 收发的**纯结构检查**，三条。

唯一来源是技术方案第十二章（决策表 1.4a 定了非阻塞）。12.3b 把本 pass 的职责缩成：

====  ==========================================================================
#     检查
====  ==========================================================================
1     **收发配对**：每个 `comm_pair_id` 恰好两个节点，op 互为对端，落在不同的 stage
      上，`comm_peer_stage` 互指。
2     **每个 `RECV_*` 排在消费它的计算节点之前**（决策表 4.13 保留）。消费者按 4.8
      定位：同 stage、同 `layer_group`、同 `mb`，`RECV_ACT` 配 `F`、`RECV_GRAD` 配
      `BW`。
3     **没有孤立的收或发**：没有 recv 是没人消费的（第 2 条的"找不到消费者"那一支），
      没有 send 是没人收的（第 1 条的配对那一支）。
====  ==========================================================================

**会合点模拟整段删掉了**（原来那段"按批推进多个 stage、按 `comm_pair_id` 配对消解、
一轮配不上就是死锁"）。理由是 12.3 加 12.3a：

* `post` 永不阻塞，所以一个 stage 总能走到它下一个等待点，循环等待只可能出现在**消费
  点**；
* 而依赖边要从"`SEND_*` → `RECV_*` 节点"**搬到**"`SEND_*` → 消费那个 `RECV_*` 的计算
  节点"（12.3a）。边一搬，通信造成的循环等待**本身就是依赖图上的环**；
* 于是**通信死锁并进依赖环**，由 `add_time` 的离散事件模拟负责，这里不必换一个新模拟。

**那段模拟当初没有写错**：它准确刻画了当时那套阻塞原语，而且正是它把"δ≥3 死锁"照出来
的，那个发现才让用户定下 1.4a。前提变了，模型跟着变。

本 pass 仍然**不改任何字段**，而且**没有开关**：不接受"跳过检查"之类的参数，`run_passes`
也不提供（决策表 4.7）。
"""

from __future__ import annotations

from ..graph import OpType, Plan
from .errors import PlanValidationError, locate

#: 一个接收的消费者是哪种 op（决策表 4.8：接收的 `layer_group` 就是消费者的）。
_CONSUMER_OP = {OpType.RECV_ACT: OpType.F, OpType.RECV_GRAD: OpType.BW}


def validate_comm(plan: Plan) -> Plan:
    """查收发的配对和位置。不合法抛 `PlanValidationError`；不改任何字段。"""
    _check_pairing(plan)
    _check_recv_precedes_consumer(plan)
    return plan


def _check_pairing(plan: Plan) -> None:
    """检查 1 和 3 的一半：每个 `comm_pair_id` 恰好一对，两边互指。"""
    by_pair = {}
    for stage, nodes in enumerate(plan.stages):
        for position, node in enumerate(nodes):
            if node.op.is_communication():
                by_pair.setdefault(node.comm_pair_id, []).append((stage, position, node))

    for pair_id in sorted(by_pair, key=lambda value: (value is None, value)):
        members = by_pair[pair_id]
        where = "、".join(locate(s, p, n) for s, p, n in members)
        if len(members) != 2:
            missing = [m[2].op.peer_type().name for m in members]
            raise PlanValidationError(
                f"validate_comm：comm_pair_id={pair_id} 有 {len(members)} 个节点"
                f"（{where}），应当恰好两个 —— 一个发、一个收。"
                f"缺的那一个应当是 {'/'.join(sorted(set(missing)))}（收发不配对）"
            )
        (stage_a, position_a, node_a), (stage_b, position_b, node_b) = members
        if node_b.op is not node_a.op.peer_type():
            raise PlanValidationError(
                f"validate_comm：comm_pair_id={pair_id} 的两个节点 op 配不上"
                f"（{node_a.op.name} 和 {node_b.op.name}，{where}）。"
                f"{node_a.op.name} 的对端应当是 {node_a.op.peer_type().name}"
            )
        if stage_a == stage_b:
            raise PlanValidationError(
                f"validate_comm：comm_pair_id={pair_id} 的两个节点都在 stage "
                f"{stage_a} 上（{where}）。一次传输的两端必须在不同的 stage 上"
            )
        if node_a.comm_peer_stage != stage_b or node_b.comm_peer_stage != stage_a:
            raise PlanValidationError(
                f"validate_comm：comm_pair_id={pair_id} 的两个节点没有互指"
                f"（{where}）：{node_a.op.name} 的 comm_peer_stage="
                f"{node_a.comm_peer_stage}（应当是 {stage_b}），"
                f"{node_b.op.name} 的 comm_peer_stage={node_b.comm_peer_stage}"
                f"（应当是 {stage_a}）"
            )


def _check_recv_precedes_consumer(plan: Plan) -> None:
    """检查 2 和 3 的另一半：每个 `RECV_*` 都排在消费它的计算节点之前。

    消费者按决策表 4.8 定位。两种都报错：消费者在这个接收**后面**（接收挂晚了）；
    本 stage 上**根本没有**这个消费者（没人用的接收同样是 bug）。

    为什么必须有人查这条：`insert_comm_nodes` 插错了没有任何检查会说话，而运行时是哑
    执行器 —— 前向会去读一份还没到的激活，**bf16 下未必看得出来**。缺口是 `oracle`
    独立发现的（决策表 4.13）。

    发送这边不查对称的那条：`SEND_*` 的位置由 `insert_comm_nodes` 定成"紧跟在产出它的
    计算节点之后"，由它自己的测试把守。
    """
    for stage, nodes in enumerate(plan.stages):
        consumers = {}
        for position, node in enumerate(nodes):
            if node.op.is_computation():
                consumers.setdefault((node.op, node.layer_group, node.mb), position)
        for position, node in enumerate(nodes):
            if not node.op.is_recv():
                continue
            wanted = (_CONSUMER_OP[node.op], node.layer_group, node.mb)
            where = locate(stage, position, node)
            consumer_position = consumers.get(wanted)
            if consumer_position is None:
                raise PlanValidationError(
                    f"validate_comm：{where} 收来的数据没有人用 —— stage {stage} 上找不到 "
                    f"op={wanted[0].name}, layer_group={node.layer_group}, mb={node.mb} 的"
                    f"计算节点（comm_pair_id={node.comm_pair_id}）。"
                    f"消费者按决策表 4.8 定位：同 stage、同 layer_group、同 mb"
                )
            if consumer_position < position:
                consumer = nodes[consumer_position]
                raise PlanValidationError(
                    f"validate_comm：{where} 排在消费它的计算节点"
                    f"{locate(stage, consumer_position, consumer)}**之后**"
                    f"（comm_pair_id={node.comm_pair_id}）。接收必须排在消费它的计算节点"
                    f"之前，否则运行时会去读一份还没到的数据 —— 运行时是哑执行器，不会"
                    f"替你等（决策表 4.13）"
                )
