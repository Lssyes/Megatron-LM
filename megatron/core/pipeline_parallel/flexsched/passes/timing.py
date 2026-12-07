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

时间模型（技术方案 12.3c 的性质 8 六条）
----------------------------------------

====  ======================================================================
条    内容
====  ======================================================================
1     每个节点都要有时间。
2     **计算节点**时长 = `cost_f[stage]` / `cost_b[stage]`。
3     **通信节点时长 = 0。** post 不占时间。
4     通信节点不早于本 stage 前面最近的计算节点跑完（程序序）。
5     **消费者的开始时间 >= 配对 `SEND_*` 的 `start` + `cost_comm[链路]`。**
      `RECV_*` 的 `end` 现在只是"post 完"的时刻，不是数据到达的时刻。
6     跨 stage：`start >= 前驱.end + cost_comm`。两种模型下都成立，当锚点用。
====  ======================================================================

**链路代价回到边上了**（12.3c 裁决：决策表 4.12 的后半句作废，前半句——pass 顺序、一视同仁、
只有一份计时模型——仍然对）。12.3a 把依赖边搬到"`SEND_*` → 消费那个 `RECV_*` 的计算节点"，
而**等的就是传输**，所以代价本来就在这条边上，不在节点上。

**第 5 条为什么是 `SEND.start + cost_comm`，不是 `max(SEND.start, RECV.start) + cost_comm`**：
rendezvous 协议下传输真正开始于两边都 post 之后，但 **eager 协议下发送方可以先把数据推出去**，
只要接收方在 `t_s + c` 之前 post，数据仍可能在 `t_s + c` 到。取 `max` 对 eager 协议**过强**，
会把一个物理上合法而且更快的实现判红。所以这是个**下界**：算得比它早是错（过于乐观），算得
晚是合法（保守）。本模块算的就是满足全部下界的**最早**时刻。

**post 开销定成 0，理由不是"`GraphConfig` 里没这个字段"**，而是形状不对：overlap-exp 实测的
代价不只是"每次 post 的固定开销"：overlap-exp 量到的那笔是**只要卡上有 NCCL kernel（含挂着
等数据的接收）就持续付的约 10%**，而那一笔确实不是"节点时长"的形状。

⚠️ **但"每次 post 没有固定开销"这半句现在和实测对不上了。** 实测单次 post 中位
**115.98 µs**（`gpu` 卡 019，2026-12-07，提交 `2f3986d16`，只跟踪 nvtx，
**规模 S=2 / m=4 / δ=3**；那是四个 op 的**合并**中位，逐 op 之间跨 1.30–1.48×，
详见 `runtime/marks.py` 第 1 节），约一个 `F` 的 1.7%。
**所以本模型给通信节点 0 时长，不是因为 post 不花钱，而是一个有界的简化**：对 12.7 那道
差值闸偏移 **≤0.19 个百分点**（噪声底 1σ 1.6 pp），对**绝对 makespan 系统性偏低 ≤1.05%**
（算于 `ebba9aa59`，方法和数见 `runtime/marks.py` 第 6 节）。**差值判据可以用它；
绝对 makespan 的"预测对实测"不该用它。**

于是**本 stage 的时间线只被计算节点推进**（通信节点时长 0，不推进 `stage_free`）。
⚠️ 这里原来还写着"一段连续的通信节点全部在同一时刻 post" —— **那是模型里的事，不是真机上
的事**：真机上四个连续 post 跨约 0.46 ms。而"同一批内并发（4.11）"那条性质的理由已随 12.1a
撤回，结论等一次重推（见 `tests_oracle/oracle_fixtures.py` 性质 8 第 4 条那段红窗声明）。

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
**配对 `SEND_*` 的 `start` 加链路耗时**（性质 8 第 5 条）。所以"对端迟迟不发"表现为
**消费者**排不上，不会表现为**接收**排不上。
`tests/test_add_time.py::NonBlockingPostTest` 把这条钉住。

于是**链路耗时一次都不落在节点的时长上**：通信节点时长是 0，代价全在那条边上，而且每次
传输只算一次。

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
from .errors import (
    DependencyCycleError,
    PlanValidationError,
    StallKind,
    fmt_key,
    locate,
)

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
                    # post 不阻塞、时长为 0（性质 8 第 3 条）：记下时刻就走，
                    # stage_free 不动。
                    node.start_time = stage_free[stage]
                    node.end_time = node.start_time
                    cursors[stage] += 1
                    progressed = True
                    continue
                ready = _compute_ready(
                    node, plan, config, stage, cursors[stage], scheduled, recv_for, peer_at
                )
                if ready is None:
                    break
                node.start_time = max(stage_free[stage], ready)
                node.end_time = node.start_time + _compute_cost(node, config)
                stage_free[stage] = node.end_time
                scheduled[node.key()] = node
                cursors[stage] += 1
                progressed = True
        if _all_done(cursors, plan):
            return plan
        if not progressed:
            raise _stall_error(plan, cursors, scheduled, recv_for, peer_at)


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
    """`(stage, 计算节点的下标) → (它要消费的那个 `RECV_*`, 那个接收的位置)`。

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
                    recv_for[(stage, index)] = (found[1], (stage, found[0]))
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


def _compute_ready(node, plan: Plan, config, stage, index, scheduled, recv_for, peer_at):
    """计算节点能开始的最早时刻；还等不到就返回 `None`。

    两个下界：前驱已经结束（性质 8 第 6 条的来源）；**它要消费的那个 `RECV_*` 的配对
    `SEND_*` 已经 post，再加一个链路耗时**（第 5 条）。
    """
    ready = 0.0
    prev_key = node.get_prev_key(plan.num_layer_groups)
    if prev_key is not None:
        prev = scheduled.get(prev_key)
        if prev is None:
            return None
        ready = max(ready, prev.end_time)
    found = recv_for.get((stage, index))
    if found is not None:
        recv, recv_position = found
        send_position = peer_at.get(recv_position)
        if send_position is None:
            raise PlanValidationError(
                f"add_time：{locate(stage, index, node)} 要消费的 {recv.op.name}"
                f"（comm_pair_id={recv.comm_pair_id}）配不上对端的发送：收发不配对。"
                f"详细报告由 `validate_comm` 给出"
            )
        send = plan.stages[send_position[0]][send_position[1]]
        if send.start_time is None:
            return None  # 对端还没 post，传输还没开始
        ready = max(ready, send.start_time + _comm_cost(recv, config))
    return ready


def _all_done(cursors, plan: Plan) -> bool:
    """所有节点都排完了。通信节点在 post 的那一刻就拿到了时间，没有后补这一步。"""
    return all(
        cursors[stage] >= len(nodes) for stage, nodes in enumerate(plan.stages)
    )


def _stall_error(plan: Plan, cursors, scheduled, recv_for, peer_at):
    """扫不动时抛的那个异常，**消息要说人话**。

    类型只有 `DependencyCycleError` 一个（原来那个 `CommDeadlockError` 删了：非阻塞之后
    通信死锁退化成依赖环，一个永不被抛出的异常类是陷阱）。**分类放在异常的 `kind` 字段
    上**（`StallKind`，三个值），那是接口契约、裁判断言它；**措辞是给人看的**，不是把手
    （决策表 4.21 + 4.14）。

    代码里这两件事的顺序是定死的：**先显式定 `kind`，再由 `kind` 决定措辞。** 反过来
    （先凑措辞、分类事后附会）正是卡 005 那个 bug 的形状。

    措辞这一侧的要求一条不减 —— **环的拓扑是机器的说法，死锁是人的说法**：手写流水线
    调度方案的人撞上的就是死锁。所以：

    > **只要互等的环上有至少一条通信边，消息就明说"这份计划会死锁"**，并指出环上那条
    > 通信边 —— 哪个 `comm_pair_id`、两端分别是谁。

    环怎么找出来的：卡住的 stage 只可能卡在**队首**（`post` 不阻塞，所以队首一定是计算
    节点）。队首 `H_s` 没满足的下界指向某个还没排上的节点，那个节点在 stage t 的队首或
    其后，所以 `H_s` 要等 `H_t` —— 于是"谁等谁"是一张**至多 S 个点**的小图，在它上面走
    一遍就能把环抠出来。没找出环就是"有节点不可达"（例如前驱压根不在计划里），消息照实说。
    """
    position_of = {}
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            if node.op.is_computation():
                position_of[node.key()] = (stage, index)

    waits = {}
    details = []
    for stage, nodes in enumerate(plan.stages):
        index = cursors[stage]
        if index >= len(nodes):
            details.append(f"  stage {stage}：全部排完")
            continue
        node = nodes[index]
        unmet = _unmet_bounds(
            plan, stage, index, node, scheduled, recv_for, peer_at, position_of
        )
        waits[stage] = unmet
        details.append(
            f"  {locate(stage, index, node)} "
            + ("；".join(bound["text"] for bound in unmet) or "没有未满足的下界（本不该卡住）")
        )

    cycle = _find_cycle(waits)
    comm_edges = [edge for edge in cycle if edge["kind"] == "comm"]
    stuck = sum(len(nodes) - cursors[s] for s, nodes in enumerate(plan.stages))

    # ① 先**显式**定分类（决策表 4.21 的结构化字段），② 再由分类决定措辞。
    # 顺序不许反：卡 005 那个 bug 就是"措辞由恰好先找到哪个环决定"，分类是事后附会的。
    if comm_edges:
        kind = StallKind.COMMUNICATION_DEADLOCK
    elif cycle:
        kind = StallKind.DEPENDENCY_CYCLE
    else:
        kind = StallKind.UNREACHABLE

    lines = []
    if kind is StallKind.COMMUNICATION_DEADLOCK:
        lines.append(
            f"add_time 扫不动了：还有 {stuck} 个节点排不上。"
            f"**这份计划会死锁**：有一组 stage 在互等，而且这个环上有通信边 —— "
            f"谁也等不到对端把数据发出来。"
            f"（机器的说法是「依赖图上有环」，对手写调度方案的人来说它的表现就是死锁。）"
        )
        lines.append("环上的通信边：")
        for edge in comm_edges:
            lines.append(f"  {edge['edge_text']}")
    elif kind is StallKind.DEPENDENCY_CYCLE:
        lines.append(
            f"add_time 扫不动了：还有 {stuck} 个节点排不上，说明**依赖有环**"
            f"（环上没有通信边，纯粹是计算节点之间互等）。"
        )
    else:
        lines.append(
            f"add_time 扫不动了：还有 {stuck} 个节点排不上，而且没找出互等的环，"
            f"所以是**有节点不可达**（例如前驱压根不在计划里）。"
        )
    if cycle:
        lines.append("互等的环（按 stage 走一圈）：")
        for edge in cycle:
            lines.append(f"  stage {edge['from']} → stage {edge['to']}：{edge['text']}")
    lines.append(
        "非阻塞模型下通信不会卡住游标（技术方案 12.3），所以卡住的一定是计算节点。"
        "各 stage 卡住的位置："
    )
    lines.extend(details)
    return DependencyCycleError("\n".join(lines), kind)


def _unmet_bounds(plan, stage, index, node, scheduled, recv_for, peer_at, position_of):
    """这个队首有哪些下界没满足。**所有**没满足的都列出来，不要只说第一个。

    一个节点可能同时缺前驱和缺数据（例如前驱被删了，对端也因此没 post）。只报一个会把
    人指向错误的方向。
    """
    unmet = []

    prev_key = node.get_prev_key(plan.num_layer_groups)
    if prev_key is None:
        pass
    elif prev_key in scheduled:
        unmet.append(
            {"kind": "dep", "to": None,
             "text": f"前驱 {fmt_key(prev_key)} 已经排完了（这一条本不该卡住）"}
        )
    elif prev_key in position_of:
        prev_stage, prev_index = position_of[prev_key]
        unmet.append(
            {
                "kind": "dep",
                "to": prev_stage,
                "text": (
                    f"在等前驱 {fmt_key(prev_key)}，它是 stage {prev_stage} 第 "
                    f"{prev_index} 个节点，也还没排上"
                ),
            }
        )
    else:
        unmet.append(
            {"kind": "dep", "to": None,
             "text": f"在等前驱 {fmt_key(prev_key)}，但计划里没有这个节点"}
        )

    found = recv_for.get((stage, index))
    if found is not None:
        recv, recv_position = found
        send_position = peer_at.get(recv_position)
        if send_position is not None:
            send_stage, send_index = send_position
            send = plan.stages[send_stage][send_index]
            if send.start_time is None:
                unmet.append(
                    {
                        "kind": "comm",
                        "to": send_stage,
                        "text": (
                            f"在等它要消费的那个 {recv.op.name}"
                            f"（comm_pair_id={recv.comm_pair_id}）的数据，而对端 stage "
                            f"{send_stage} 还没 post 配对的发送"
                        ),
                        "edge_text": (
                            f"comm_pair_id={recv.comm_pair_id}："
                            f"收这端是 {locate(stage, recv_position[1], recv)}，"
                            f"发那端是 {locate(send_stage, send_index, send)} —— "
                            f"发那端排不上，所以这端的数据永远不来"
                        ),
                    }
                )
    return unmet


def _find_cycle(waits):
    """在"卡住的 stage 互相等"这张小图上找一个环，返回环上的边（按顺序）。

    **优先找含通信边的环。** 同一个卡死局面里往往同时存在两个环 —— 一个全是计算节点的
    依赖边，一个经过通信边 —— 而对人有用的是后者（他撞上的是死锁）。所以：

    1. 对每条通信边 `s → t`，看能不能从 `t` 走回 `s`；能就返回这个经过通信边的环；
    2. 都不行再退回"任意环"（那就是纯计算节点互等）。

    图至多 `num_stages` 个点、每个点至多两条出边，所以第 1 步最坏是 O(S²)，够便宜。
    """
    for stage in sorted(waits):
        for bound in waits[stage]:
            if bound["kind"] != "comm" or bound["to"] is None:
                continue
            edge = dict(bound)
            edge["from"] = stage
            back = _path(waits, bound["to"], stage, [], [])
            if back is not None:
                return [edge] + back
    for stage in sorted(waits):
        found = _walk(waits, stage, [], [])
        if found:
            return found
    return []


def _path(waits, source, target, seen, edges):
    """从 `source` 沿"谁等谁"走回 `target` 的一条路径；走不到返回 `None`。"""
    if source == target:
        return edges
    if source in seen or source not in waits:
        return None
    seen = seen + [source]
    for bound in waits[source]:
        if bound["to"] is None:
            continue
        edge = dict(bound)
        edge["from"] = source
        found = _path(waits, bound["to"], target, seen, edges + [edge])
        if found is not None:
            return found
    return None


def _walk(waits, stage, path_stages, path_edges):
    if stage in path_stages:
        return path_edges[path_stages.index(stage):]
    if stage not in waits:
        return []
    path_stages = path_stages + [stage]
    for bound in waits[stage]:
        target = bound["to"]
        if target is None:
            continue
        edge = dict(bound)
        edge["from"] = stage
        found = _walk(waits, target, path_stages, path_edges + [edge])
        if found:
            return found
    return []
