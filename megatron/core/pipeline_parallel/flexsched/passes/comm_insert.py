# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""`insert_comm_nodes` —— 为每条跨 stage 的依赖边插一对收发节点。

哪些边要插：边由 `Node.get_prev_key()` 给出（依赖规则只有那一份），**前驱和自己落在
不同 stage** 的就是一条跨 stage 边。同 stage 的边（`add_peer_stage` 填出来的
`recv_peer_stage is None`，例如最后一个层组的 `BW`，前驱是同组的 `F`）不插。

插什么：

======================  ===========================
边                      一对节点
======================  ===========================
`F` → `F`（前向激活）    `SEND_ACT` / `RECV_ACT`
`BW` → `BW`（反向梯度）  `SEND_GRAD` / `RECV_GRAD`
======================  ===========================

一对收发**共享同一个 `comm_pair_id`**（从 0 开始全局自增），两边的 `comm_peer_stage`
互指。配对靠 `comm_pair_id`，**不靠 `NodeKey` 相等**（决策表 4.8）。`comm_pair_id` 的
编号顺序是确定的：按"消费者所在的 stage，再按消费者在该 stage 列表里的位置"。

`layer_group` 取哪一侧：**决策表 4.8 已裁 —— 取它在本 stage 上相邻的那个计算节点的**。
即 `SEND_ACT` 取产出它的 `F` 的，`RECV_ACT` 取消费它的 `F` 的，`SEND_GRAD` 取产出它的
`BW` 的，`RECV_GRAD` 取消费它的 `BW` 的。这样 `layer_group` 在任何节点上都是同一个
意思："这个节点的数据在本 stage 上属于哪个层组"，于是每个 rank 只看自己那一列就能
推理 —— `comm_flush.should_flush` 判"下一个计算节点正要用这个 recv"就直接受益于它。

插在哪：**"最早安全位置"规则**（决策表 4.11 已定）
---------------------------------------------------

* `SEND_*`：**紧跟在产出它的计算节点之后**。
* `RECV_*`：**紧挨着插在消费它的计算节点之前**，也就是本 stage 列表中该计算节点的
  前一个位置。

一个计算节点最多只有一个前驱（`get_prev_key` 返回单值），所以"消费它的计算节点之前那一
格"是唯一确定的位置，不含任何"看情况"。位置对不对由 `validate_comm` 把守（决策表 4.13）。

**这条规则的代价：第一版放弃了通信和计算的重叠。** 完整的口径（"位置"和"攒批"是两件事、
为什么挪早反而会死锁、这笔账留给谁）在 `docs/接口.md` 第 9.1 节，那份是给所有角色看的。
下面只记为什么不能照"尽量早"写。

为什么不是"尽量早"
~~~~~~~~~~~~~~~~~~

按"插在本 stage 列表中该计算节点之前、且不早于产生这次接收所依赖的那个节点的最早位置"
实现之后，**最朴素的 1F1B（2 个 stage、2 个微批）会被 `validate_comm` 判为死锁，而且那是
真死锁，不是假阳性**。证据是一条测试：
`tests/test_validate_comm.py::EagerRecvPlacementTest`，它手写的就是"尽量早"规则对那份
1F1B 产出的计划。

根子在于 `validate_comm`（和运行时）的攒批语义：一批发出去之后，本 stage 要等这一批里的每一对
都配上才能往下走。所以**接收挂得越早，本 stage 阻塞得就越早**：

* stage 0 在 `F(mb1)` 之前就挂上 `RECV_GRAD(mb0)` → 它要先等 mb0 的梯度回来才肯算
  `F(mb1)`；
* 而那份梯度要等 stage 1 做完 `BW(mb0)`，stage 1 又卡在等 `RECV_ACT(mb1)` ——
  那正是 stage 0 还没发出去的东西。两边互等。

而"紧挨在消费者之前"这个位置恰好同时拿到了攒批的好处：它会和紧挨在前面的那一串通信
节点被 `should_flush` 聚成**同一批**（`should_flush` 对发送节点不触发第 2 条判据），
于是 1F1B 稳态里 `SEND_ACT(mb_k)` 和 `RECV_GRAD(mb_{k-w})` 正好合成一次
`batch_isend_irecv` —— 和上游 Megatron 1F1B 把 send-forward / recv-backward 融在一起
发是同一个形状。少开 p2p kernel 这个目的达到了，"提前挂上和计算重叠"则要等运行时把
flush 做成非阻塞（提交完拿着 handle、真要用那个张量时才 wait）才有意义；那是运行时的
语义，不是本 pass 能单方面决定的事（决策表 4.11 把这笔账记在运行时和时间线那两步）。

本 pass 只插节点，**不填时间**：时间由 `add_time` 在本 pass **之后**填（决策表 4.12），
所以本 pass 交出来的通信节点，`start_time` / `end_time` 还是 `None`。
"""

from __future__ import annotations

from ..graph import Node, OpType, Plan
from .errors import MissingDependencyError, PlanValidationError, fmt_key, locate

_PAIR_OPS = {
    (OpType.F, OpType.F): (OpType.SEND_ACT, OpType.RECV_ACT),
    (OpType.BW, OpType.BW): (OpType.SEND_GRAD, OpType.RECV_GRAD),
}


def insert_comm_nodes(plan: Plan) -> Plan:
    """为每条跨 stage 的依赖边插一对收发节点，返回同一个 `plan`。

    只能跑一次：输入里已经有通信节点就抛 `PlanValidationError`。
    """
    index = _build_index(plan)
    edges = _cross_stage_edges(plan, index)

    for pair_id, (producer_stage, producer, consumer_stage, consumer) in enumerate(edges):
        send_op, recv_op = _pair_ops(
            producer_stage, producer, consumer_stage, consumer, index
        )
        send = Node(
            op=send_op,
            stage=producer_stage,
            mb=producer.mb,
            layer_group=producer.layer_group,
            comm_peer_stage=consumer_stage,
            comm_pair_id=pair_id,
        )
        recv = Node(
            op=recv_op,
            stage=consumer_stage,
            mb=consumer.mb,
            layer_group=consumer.layer_group,
            comm_peer_stage=producer_stage,
            comm_pair_id=pair_id,
        )
        producer_nodes = plan.stages[producer_stage]
        producer_nodes.insert(_position_of(producer_nodes, producer) + 1, send)
        consumer_nodes = plan.stages[consumer_stage]
        consumer_nodes.insert(_position_of(consumer_nodes, consumer), recv)
    return plan


def _build_index(plan: Plan):
    """`NodeKey → (stage, 位置, Node)`。位置只用来报错，插入之后就过期了。"""
    index = {}
    for stage, nodes in enumerate(plan.stages):
        for position, node in enumerate(nodes):
            where = locate(stage, position, node)
            if node.op.is_communication():
                raise PlanValidationError(
                    f"insert_comm_nodes：{where} 已经是通信节点了。这个 pass 只能跑一次，"
                    f"输入必须是只有计算节点的计划"
                )
            key = node.key()
            if key in index:
                first = index[key]
                raise PlanValidationError(
                    f"insert_comm_nodes：{fmt_key(key)} 出现了两次"
                    f"（{locate(first[0], first[1], first[2])} 和 {where}）。"
                    f"先过 `pre_validate`"
                )
            index[key] = (stage, position, node)
    return index


def _cross_stage_edges(plan: Plan, index):
    """所有跨 stage 的依赖边，按"消费者的 stage、再按它在本 stage 的位置"排。

    这个顺序就是 `comm_pair_id` 的编号顺序，所以它必须是确定的。
    """
    edges = []
    for stage, nodes in enumerate(plan.stages):
        for position, node in enumerate(nodes):
            prev_key = node.get_prev_key(plan.num_layer_groups)
            if prev_key is None:
                continue
            if prev_key not in index:
                raise MissingDependencyError(
                    f"insert_comm_nodes：{locate(stage, position, node)} 的前驱 "
                    f"{fmt_key(prev_key)} 在计划里找不到（依赖写错）"
                )
            producer_stage, _, producer = index[prev_key]
            if producer_stage != stage:
                edges.append((producer_stage, producer, stage, node))
    return edges


def _pair_ops(producer_stage, producer, consumer_stage, consumer, index):
    """这条边该插哪一对 op。"""
    ops = _PAIR_OPS.get((producer.op, consumer.op))
    if ops is not None:
        return ops
    producer_where = locate(producer_stage, index[producer.key()][1], producer)
    consumer_where = locate(consumer_stage, index[consumer.key()][1], consumer)
    raise PlanValidationError(
        f"insert_comm_nodes：{producer_where} 到 {consumer_where} 这条跨 stage 的边"
        f"既不是前向激活（F→F）也不是反向梯度（BW→BW），定不出该插哪一对收发节点。"
        f"第一版非交错，同一个层组的 F 和 BW 必须落在同一个 stage 上"
    )


def _position_of(nodes, node) -> int:
    """`node` 在 `nodes` 里的当前位置，按**对象身份**找。

    插入会让下标过期，所以每次都重新找。节点表很短，这点开销换来的是规则只按"紧跟在
    谁后面 / 紧挨在谁前面"表述，不用维护一套偏移量。
    """
    for position, candidate in enumerate(nodes):
        if candidate is node:
            return position
    raise PlanValidationError(
        f"insert_comm_nodes：节点 {node} 不在它自己那个 stage 的列表里"
    )
