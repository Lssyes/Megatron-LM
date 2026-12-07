# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""pass 5：`validate_comm` —— 查收发的位置，再证明这份计划不会通信死锁。

两件事，顺序是定死的：**先查位置，再模拟**。位置错了就先报位置，因为那是更基本、
报错也更好读的问题。

一、每个 `RECV_*` 必须排在消费它的计算节点之前（决策表 4.13）
-------------------------------------------------------------

消费者按决策表 4.8 定位：**同一个 stage、同一个 `mb`、同一个 `layer_group`**，
`RECV_ACT` 的消费者是 `F`，`RECV_GRAD` 的消费者是 `BW`。

两种都报错：

* 消费者在这个接收**后面**（接收挂晚了）；
* 本 stage 上**根本没有**这个消费者（一个没人用的接收同样是 bug）。

为什么必须有人查这条：文档只要求 pass 4"插对"，而 pass 5 原来只管配对消解，于是这条
性质**没有被指派给任何 pass** —— pass 4 插错了没有任何检查会说话，而运行时是哑执行器，
前向会去读一份还没到的激活，**bf16 下未必看得出来**。这类静默错误最难查。
缺口是 `oracle` 独立写裁判套时发现的（决策表 4.13）。

发送节点这边不查对称的那条：`SEND_*` 的位置由 pass 4 定成"紧跟在产出它的计算节点
之后"，产出者在它前面；这条由 pass 4 自己的测试把守。

二、死锁模拟
------------

* 每个 stage 一个游标，按列表顺序往前走。
* 计算节点直接走过（它们的依赖已经由 pass 1/2/3 把守）。
* 走到通信节点就开始攒批，攒到 `comm_flush.should_flush` 说该发了为止。这一批"发出
  去"之后，**本 stage 要等这一批里的每一对都配上才能继续往下走**。
* 两边都在"已发出"的批里、`comm_pair_id` 相同、op 互为对端的那一对，一起消掉。
* 一轮下来既没有 stage 能往前走、也没有任何一对能配上 → **死锁**，抛
  `CommDeadlockError`，并打印每个 stage 卡在哪个节点、在等哪个 `comm_pair_id`、对端
  在哪（或者"计划里根本没有对端"）。

"等整批配上才能继续"是保守的那一侧：真实运行时一批就是一次 `batch_isend_irecv`，要
它里面的每个 op 都有对端才完成。所以检查器判不死锁的计划，运行时也不会死锁。

**攒批的判据不在本文件里。** 它在 `flexsched/comm_flush.py`，只有那一份，运行时调的
必须是同一个函数（决策表 4.7）。本文件按 `comm_flush.should_flush` 这个**模块属性**去
调，不 `from ... import should_flush`：这样"检查器用的就是那一个函数对象"是可验证的
（`tests/test_shared_flush_predicate.py` 把它换成一个会记账的包装再跑一遍检查器）。

**没有开关。** `validate_comm` 不接受任何"跳过检查""容忍死锁"的参数，`run_passes` 也
不提供。一个默认关掉的检查器等于没有（决策表 4.7）。
"""

from __future__ import annotations

from .. import comm_flush
from ..graph import OpType, Plan
from .errors import CommDeadlockError, PlanValidationError, locate

# 计划描述的是训练（有反向）。只做前向是运行时那一趟的事，和计划本身无关，所以这里
# 固定按 forward_only=False 模拟 —— 这也是保守的那一侧：前向-only 时通信节点更少。
_FORWARD_ONLY = False

# 一个接收的消费者是哪种 op（决策表 4.8：接收节点的 layer_group 就是消费者的）。
_CONSUMER_OP = {OpType.RECV_ACT: OpType.F, OpType.RECV_GRAD: OpType.BW}


def validate_comm(plan: Plan) -> Plan:
    """先查接收的位置，再模拟收发配对。不改任何字段。

    接收挂晚了或者没人用，抛 `PlanValidationError`；配不上抛 `CommDeadlockError`。
    """
    _check_recv_precedes_consumer(plan)
    return _simulate(plan)


def _check_recv_precedes_consumer(plan: Plan) -> None:
    """每个 `RECV_*` 都必须排在消费它的计算节点之前（决策表 4.13）。"""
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


def _simulate(plan: Plan) -> Plan:
    """多 stage 一起推进，按 `comm_pair_id` 配对消解；配不上就抛 `CommDeadlockError`。"""
    stage_count = len(plan.stages)
    cursors = [0] * stage_count
    posted = [[] for _ in range(stage_count)]  # 已发出、还没配上的通信节点

    while True:
        progressed = False
        for stage in range(stage_count):
            if posted[stage]:
                continue  # 这一批还没配完，本 stage 动不了
            nodes = plan.stages[stage]
            moved = False
            while cursors[stage] < len(nodes) and nodes[cursors[stage]].op.is_computation():
                cursors[stage] += 1
                moved = True
            if cursors[stage] < len(nodes):
                batch = _collect_batch(nodes, cursors[stage])
                posted[stage] = batch
                cursors[stage] += len(batch)
                moved = True
            progressed = progressed or moved

        if _match_pairs(posted):
            progressed = True

        done = all(
            cursors[stage] == len(plan.stages[stage]) and not posted[stage]
            for stage in range(stage_count)
        )
        if done:
            return plan
        if not progressed:
            raise CommDeadlockError(_deadlock_message(plan, cursors, posted))


def _collect_batch(nodes, start):
    """从 `start`（一个通信节点）开始攒一批，攒到判据说该发为止。"""
    batch = []
    position = start
    while position < len(nodes):
        node = nodes[position]
        if not node.op.is_communication():
            break
        batch.append(node)
        next_node = nodes[position + 1] if position + 1 < len(nodes) else None
        if comm_flush.should_flush(
            node, next_node, _next_compute(nodes, position + 1), _FORWARD_ONLY
        ):
            break
        position += 1
    return batch


def _next_compute(nodes, start):
    """`nodes` 里从 `start` 起的第一个计算节点；没有就返回 `None`。"""
    for node in nodes[start:]:
        if node.op.is_computation():
            return node
    return None


def _match_pairs(posted) -> int:
    """把能配上的收发对消掉，返回消掉了多少对。

    一律按下标删，不用 `list.remove()`：`Node` 是普通 dataclass，`remove` 按 `==` 找，
    万一两个节点字段全同就会删错那一个。
    """
    matched = 0
    for stage, batch in enumerate(posted):
        position = 0
        while position < len(batch):
            node = batch[position]
            peer_stage = node.comm_peer_stage
            if (
                peer_stage is None
                or not 0 <= peer_stage < len(posted)
                or peer_stage == stage
            ):
                position += 1
                continue
            peer_position = _find_peer(posted[peer_stage], node, stage)
            if peer_position is None:
                position += 1
                continue
            del posted[peer_stage][peer_position]
            del batch[position]  # 删掉之后下一个元素顶上来，position 不前进
            matched += 1
    return matched


def _find_peer(peer_batch, node, stage):
    """`node` 的对端在 `peer_batch` 里的下标；不在就返回 `None`。

    配对条件：`comm_pair_id` 相同、op 互为对端、而且对端的 `comm_peer_stage` 指回来。
    """
    wanted = node.op.peer_type()
    for position, candidate in enumerate(peer_batch):
        if (
            candidate.op is wanted
            and candidate.comm_pair_id == node.comm_pair_id
            and candidate.comm_peer_stage == stage
        ):
            return position
    return None


def _deadlock_message(plan: Plan, cursors, posted) -> str:
    """死锁报告：每个 stage 卡在哪、在等哪个 `comm_pair_id`、对端在哪。"""
    by_pair = {}
    for stage, nodes in enumerate(plan.stages):
        for position, node in enumerate(nodes):
            if node.op.is_communication():
                by_pair.setdefault(node.comm_pair_id, []).append((stage, position, node))

    lines = ["validate_comm：通信死锁 —— 一轮下来没有任何一对收发能配上。各 stage 的状态："]
    for stage, nodes in enumerate(plan.stages):
        waiting = posted[stage]
        if not waiting:
            if cursors[stage] >= len(nodes):
                lines.append(f"  stage {stage}：全部执行完")
            else:
                lines.append(
                    f"  stage {stage}：停在 {locate(stage, cursors[stage], nodes[cursors[stage]])}，"
                    f"手上没有未配对的通信节点（本不该卡住）"
                )
            continue
        lines.append(
            f"  stage {stage}：已发出 {len(waiting)} 个通信节点还没配上，"
            f"游标在第 {cursors[stage]} 个节点"
        )
        for node in waiting:
            lines.append(
                f"    等 comm_pair_id={node.comm_pair_id}（本端 op={node.op.name}, "
                f"mb={node.mb}, layer_group={node.layer_group}，"
                f"对端应在 stage {node.comm_peer_stage}）：{_peer_state(node, by_pair, cursors)}"
            )
    return "\n".join(lines)


def _peer_state(node, by_pair, cursors) -> str:
    """这个通信节点的对端在哪、到没到。"""
    wanted = node.op.peer_type()
    for stage, position, candidate in by_pair.get(node.comm_pair_id, []):
        if candidate is node:
            continue
        if candidate.op is not wanted:
            return (
                f"计划里 comm_pair_id={node.comm_pair_id} 的另一个节点是 "
                f"{locate(stage, position, candidate)}，op 对不上（应该是 {wanted.name}）"
            )
        if candidate.comm_peer_stage != node.stage:
            return (
                f"对端 {locate(stage, position, candidate)} 的 comm_peer_stage="
                f"{candidate.comm_peer_stage}，没有指回 stage {node.stage}"
            )
        if position >= cursors[stage]:
            return (
                f"对端是 {locate(stage, position, candidate)}，而 stage {stage} 的游标只"
                f"走到第 {cursors[stage]} 个节点 —— 对端还没发出"
            )
        return f"对端是 {locate(stage, position, candidate)}，已经发出但还没配上"
    return (
        f"计划里找不到 comm_pair_id={node.comm_pair_id} 的对端（收发不配对，"
        f"应该有一个 {wanted.name}）"
    )
