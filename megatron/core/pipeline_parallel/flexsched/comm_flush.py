# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""攒批的 flush 判据。**整个项目里只有这一份**。

运行时会把连续的通信节点攒成一批再发（一次 `batch_isend_irecv`，少开 p2p kernel）。
死锁检查器（`validate_comm`）必须按**完全相同**的规则去模拟，否则两边对
"哪些收发在同一批里"的理解不一致，检查器就会有假阳性。

**这是一条硬契约，不是建议**：

* `add_time`（算通信节点的时间）和 `validate_comm`（判死锁）都调本模块的
  `collect_batch`，不自己切批、也不自己判。
* **运行时（PR 6）必须调本模块的同一个 `should_flush`**，不许在运行时里另写一份、
  也不许照抄一份过去。
* `tests/test_shared_flush_predicate.py` 把守这条：它断言检查器用的就是本模块里的
  这一个函数对象，并且扫一遍本包，确认 `def should_flush` 只有一处定义。将来运行时
  落地后，那条扫描会同样挡住"运行时里又出现一份"。

这条契约有来历（决策表 4.7）：zero-bubble 分叉的检查器按"连续通信段"聚合，运行时按
"下一个计算节点是不是正要用这个 recv"判断，两套规则不一致导致检查器有假阳性，结果
他们在 7 个调用点里关掉了 3 个检查 —— **包括最朴素的 1F1B**。一个默认关掉的检查器
等于没有。所以本项目的检查器默认开着，而且**没有任何关掉它的开关或环境变量**；代价
就是判据必须只有一份。

判据本身（照 zero-bubble 运行时的做法）：攒到当前这个通信节点为止就把这一批发出去，
当且仅当

1. 下一个节点不是通信节点（包括"没有下一个节点"），**或者**
2. 当前这个节点是接收，而且下一个计算节点正要用它收来的那份数据。

第 2 条为什么必要：这时候再往后攒只会把"等这份数据"的时刻往后推，而那份数据马上就
要用。

第 2 条怎么判得这么干脆，靠的是决策表 4.8：**通信节点的 `layer_group` 取它在本 stage
上相邻的那个计算节点的 `layer_group`**。于是"谁要用这个 recv"是一个纯本地的判断：
`RECV_ACT(layer_group=g, mb=m)` 的消费者就是 `F(layer_group=g, mb=m)`，
`RECV_GRAD(layer_group=g, mb=m)` 的消费者就是 `BW(layer_group=g, mb=m)` —— 不用查表、
不用换算、不看 `stage`。（反过来取源节点侧的 `layer_group`，这里就得做一次 ±1 的换算，
而且运行时和检查器各换一次，正是出错的地方。）
"""

from __future__ import annotations

from .graph import Node, OpType


def should_flush(
    node: Node,
    next_node: Node | None,
    next_compute: Node | None,
    forward_only: bool,
) -> bool:
    """攒到 `node` 为止，这一批是不是该发出去了。

    参数：

    * `node`：刚攒进这一批的那个**通信节点**。传计算节点是用法错误，抛 `ValueError`。
    * `next_node`：本 stage 列表里紧跟在 `node` 后面的那个节点；`node` 是最后一个时
      传 `None`。
    * `next_compute`：本 stage 列表里 `node` 之后的第一个**计算**节点；没有就传
      `None`。注意它不一定是 `next_node`（中间可能还隔着别的通信节点）。
    * `forward_only`：这一趟只做前向（不做反向）。为真时反向方向的收发不执行，所以
      一个 `RECV_GRAD` 不会被"正要用"，第 2 条判据对它不成立。

    返回真就把当前这一批发出去。
    """
    if not node.op.is_communication():
        raise ValueError(
            f"should_flush() 只对通信节点有意义，{node.op.name} 是计算 op"
        )
    if next_node is None or not next_node.op.is_communication():
        return True
    return _is_consumed_by(node, next_compute, forward_only)


def next_compute(nodes, start: int) -> Node | None:
    """`nodes` 里从下标 `start` 起的第一个计算节点；没有就返回 `None`。

    就是 `should_flush` 的第三个参数该传什么。它不一定是 `nodes[start]` —— 中间可能
    还隔着别的通信节点。
    """
    for node in nodes[start:]:
        if node.op.is_computation():
            return node
    return None


def collect_batch(nodes, start: int, forward_only: bool):
    """从 `nodes[start]` 开始攒一批，返回批内节点的**下标**列表。

    `nodes[start]` 必须是通信节点（否则返回空列表）。攒到 `should_flush` 说该提交为止。

    **批的切分和 flush 判据是同一件事**，所以放在同一个模块里，而且只有这一份：
    `add_time`（算通信节点的时间）、`validate_comm`（判死锁）和运行时
    （提交 `batch_isend_irecv`）都调它。三份各自切批就会漂移 —— 那正是决策表 4.7 和
    zero-bubble 栽过的地方。
    """
    batch = []
    position = start
    while position < len(nodes):
        node = nodes[position]
        if not node.op.is_communication():
            break
        batch.append(position)
        following = nodes[position + 1] if position + 1 < len(nodes) else None
        if should_flush(node, following, next_compute(nodes, position + 1), forward_only):
            break
        position += 1
    return batch


def _is_consumed_by(node: Node, compute: Node | None, forward_only: bool) -> bool:
    """`compute` 是不是正要用 `node` 收来的那份数据。

    只对接收节点成立；发送节点没有"谁要用它"这回事。

    靠的是决策表 4.8：接收节点的 `layer_group` 就是消费它的那个计算节点的
    `layer_group`，`mb` 也相同，所以这里只比两个字段加一个 op，不做任何换算。
    """
    if compute is None or not node.op.is_recv():
        return False
    if forward_only and node.op is OpType.RECV_GRAD:
        # 只做前向时反向不执行，这份梯度没有人用。
        return False
    wanted = OpType.F if node.op is OpType.RECV_ACT else OpType.BW
    return (
        compute.op is wanted
        and compute.layer_group == node.layer_group
        and compute.mb == node.mb
    )
