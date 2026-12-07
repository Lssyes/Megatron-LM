# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""裁判套的地基：合法计划的手写构造、八条性质的**独立**判定、以及反例（mutant）清单。

这个文件是 `oracle` 写的裁判文件，**实现者不许改**（决策表 2.4）。

为什么这里要自己再写一遍八条性质的判定：裁判不能拿被测的检查器去证明被测的检查器。
本文件里的 `oracle_check_*` 八个函数只依赖 `docs/接口.md` 定义的字段语义和决策表 4.8，
一行都不调 post-processing 的 pass。它们有两个用处：

1. **自检**：证明下面那张反例清单里的每个反例确实破坏了它声称破坏的那条性质，而合法
   计划一条都不破坏。这一半不需要 `impl-a` 的代码，今天就能跑（见
   `test_oracle_fixtures_selfcheck.py`）。
2. **验收 pass 的产物**：五个 pass 跑完的计划，拿这八个函数逐条量一遍（见
   `test_oracle_pipeline_output.py`）。一个“什么都不查的检查器”骗不过这一条，因为这里
   量的是**输出本身**，不是检查器的脸色。

本文件只依赖标准库加 `flexsched.graph`。不 import torch、不 import megatron、不读全局参数。
`from __future__ import annotations` 是硬要求：本包要在 3.9 和 3.14 上都能跑
（`docs/接口.md` 第 10 节）。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from flexsched.graph import GraphConfig, Node, NodeKey, OpType

# ---------------------------------------------------------------------------
# 代价：故意取 2 的幂，于是所有求和在二进制浮点下**精确**，时间那条性质的比较不受
# 累积误差影响。容差仍留一个 1e-9，但按这组代价它永远用不上（决策表 3.3：容差一旦
# 定下就不许放宽，所以这里把它定得尽量小）。
# ---------------------------------------------------------------------------
COST_F = 4.0
COST_B = 8.0
COST_COMM = 2.0
TIME_TOL = 1e-9


def make_config(num_stages: int, num_microbatches: int, num_layer_groups: int = -1) -> GraphConfig:
    """一份和 `canonical_compute_plan` 配套的 `GraphConfig`。"""
    if num_layer_groups < 0:
        num_layer_groups = num_stages
    return GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=tuple([COST_F] * num_stages),
        cost_b=tuple([COST_B] * num_stages),
        cost_comm=tuple([COST_COMM] * (num_stages - 1)),
        num_layer_groups=num_layer_groups,
    )


# ---------------------------------------------------------------------------
# 一、手写的合法计划
# ---------------------------------------------------------------------------


def canonical_compute_plan(num_stages: int, num_microbatches: int):
    """手写一份合法的 1F1B 计划，**只有计算节点**（调度器刚交出来的样子）。

    不调任何调度器：调度器是 `impl-b` 的活，可能还不存在；而且裁判拿被测的东西造
    基准就没有独立性了。预热数按 `共用事实.md` 第 3 节的 1F1B（δ_i = 1），0-indexed
    的写法就是上游的 `num_warmup = num_stages - rank - 1`，再按微批数截断。

    第一版非交错，所以 `layer_group == stage`、`num_layer_groups == num_stages`。
    """
    from flexsched.graph import Plan

    stages = []
    for i in range(num_stages):
        warmup = min(num_stages - 1 - i, num_microbatches)
        seq = []
        for mb in range(warmup):
            seq.append(Node(op=OpType.F, stage=i, mb=mb, layer_group=i))
        for k in range(num_microbatches - warmup):
            seq.append(Node(op=OpType.F, stage=i, mb=warmup + k, layer_group=i))
            seq.append(Node(op=OpType.BW, stage=i, mb=k, layer_group=i))
        for mb in range(num_microbatches - warmup, num_microbatches):
            seq.append(Node(op=OpType.BW, stage=i, mb=mb, layer_group=i))
        stages.append(seq)
    return Plan(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        num_layer_groups=num_stages,
        produced_by="oracle_canonical_1f1b(S=%d,M=%d)" % (num_stages, num_microbatches),
        stages=stages,
    )


def _pair_ids(num_stages: int, num_microbatches: int) -> dict:
    """给每一次传输一个 id。`("ACT", l, mb)` 是链路 l（stage l ↔ l+1）上微批 mb 的激活。"""
    ids = {}
    n = 0
    for link in range(num_stages - 1):
        for mb in range(num_microbatches):
            ids[("ACT", link, mb)] = n
            n += 1
            ids[("GRAD", link, mb)] = n
            n += 1
    return ids


def canonical_comm_plan(num_stages: int, num_microbatches: int):
    """手写一份合法的、**已经带收发节点和 peer_stage** 的 1F1B 计划。

    这是 `oracle` 对“五个 pass 跑完应该长什么样”的独立预期，用来当性质 5/6/7 反例的
    底板（那三条性质说的都是 pass 4 之后的形状，拿只有计算节点的计划造不出反例）。

    收发的位置取最朴素的那种：`RECV` 紧贴在消费它的计算节点之前，`SEND` 紧贴在产出它
    的计算节点之后。通信节点的 `layer_group` 按**决策表 4.8** 取本 stage 侧，即和它紧贴
    的那个计算节点相同。同 stage 的边（最后一个层组的 F → BW）不插通信节点。
    """
    from flexsched.graph import Plan

    base = canonical_compute_plan(num_stages, num_microbatches)
    ids = _pair_ids(num_stages, num_microbatches)
    last = num_stages - 1
    stages = []
    for i, seq in enumerate(base.stages):
        out = []
        for node in seq:
            if node.op is OpType.F:
                node.recv_peer_stage = i - 1 if i > 0 else None
                node.send_peer_stage = i + 1 if i < last else None
                if i > 0:
                    out.append(
                        Node(
                            op=OpType.RECV_ACT,
                            stage=i,
                            mb=node.mb,
                            layer_group=i,
                            comm_peer_stage=i - 1,
                            comm_pair_id=ids[("ACT", i - 1, node.mb)],
                        )
                    )
                out.append(node)
                if i < last:
                    out.append(
                        Node(
                            op=OpType.SEND_ACT,
                            stage=i,
                            mb=node.mb,
                            layer_group=i,
                            comm_peer_stage=i + 1,
                            comm_pair_id=ids[("ACT", i, node.mb)],
                        )
                    )
            else:
                node.recv_peer_stage = i + 1 if i < last else None
                node.send_peer_stage = i - 1 if i > 0 else None
                if i < last:
                    out.append(
                        Node(
                            op=OpType.RECV_GRAD,
                            stage=i,
                            mb=node.mb,
                            layer_group=i,
                            comm_peer_stage=i + 1,
                            comm_pair_id=ids[("GRAD", i, node.mb)],
                        )
                    )
                out.append(node)
                if i > 0:
                    out.append(
                        Node(
                            op=OpType.SEND_GRAD,
                            stage=i,
                            mb=node.mb,
                            layer_group=i,
                            comm_peer_stage=i - 1,
                            comm_pair_id=ids[("GRAD", i - 1, node.mb)],
                        )
                    )
        stages.append(out)
    return Plan(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        num_layer_groups=num_stages,
        produced_by="oracle_canonical_1f1b_with_comm(S=%d,M=%d)" % (num_stages, num_microbatches),
        stages=stages,
    )


def expected_comm_node_count(num_stages: int, num_microbatches: int) -> int:
    """一份合法的第一版计划里**正好**有多少个通信节点。

    每条链路、每个微批有两次传输（激活下行、梯度上行），每次传输两个节点：
    `4 * (num_stages - 1) * num_microbatches`。`num_stages == 1` 时是 0。

    这个精确值能抓住两种错：给同 stage 的 F→BW 边也插了一对（多出来），或者忘了梯度
    那个方向（少一半）。
    """
    return 4 * (num_stages - 1) * num_microbatches


# ---------------------------------------------------------------------------
# 二、八条性质的独立判定。每个函数返回“问题”的列表，空列表 = 这条性质成立。
# ---------------------------------------------------------------------------


def _fmt(node: Node) -> str:
    return "%s(stage=%d, mb=%d, layer_group=%d)" % (
        node.op.name,
        node.stage,
        node.mb,
        node.layer_group,
    )


def oracle_check_p1_stage_matches_index(plan) -> list:
    """性质 1 位置一致：`plan.stages[i]` 里每个节点的 `stage` 都等于 `i`。"""
    bad = []
    for i, seq in enumerate(plan.stages):
        for k, node in enumerate(seq):
            if node.stage != i:
                bad.append("stages[%d] 第 %d 个节点的 stage 是 %d：%s" % (i, k, node.stage, _fmt(node)))
    return bad


def oracle_check_p2_complete_and_unique(plan) -> list:
    """性质 2 完备且不重复：每个 `(layer_group, mb)` 恰好一个 F 和一个 BW，下标都在范围内。"""
    bad = []
    seen = {}
    for seq in plan.stages:
        for node in seq:
            if not node.op.is_computation():
                continue
            if not 0 <= node.mb < plan.num_microbatches:
                bad.append("mb 越界（应在 [0, %d)）：%s" % (plan.num_microbatches, _fmt(node)))
            if not 0 <= node.layer_group < plan.num_layer_groups:
                bad.append(
                    "layer_group 越界（应在 [0, %d)）：%s" % (plan.num_layer_groups, _fmt(node))
                )
            key = node.key()
            seen[key] = seen.get(key, 0) + 1
    for key, count in sorted(seen.items(), key=lambda kv: (kv[0].op.name, kv[0].layer_group, kv[0].mb)):
        if count != 1:
            bad.append(
                "%s layer_group=%d mb=%d 出现了 %d 次（应当恰好 1 次）"
                % (key.op.name, key.layer_group, key.mb, count)
            )
    for op in (OpType.F, OpType.BW):
        for lg in range(plan.num_layer_groups):
            for mb in range(plan.num_microbatches):
                if NodeKey(op=op, layer_group=lg, mb=mb) not in seen:
                    bad.append("缺了 %s layer_group=%d mb=%d" % (op.name, lg, mb))
    return bad


def oracle_check_p3_local_order(plan) -> list:
    """性质 3 局部次序：同一个 stage 内，`(layer_group, mb)` 的 F 排在它的 BW 之前。"""
    bad = []
    for i, seq in enumerate(plan.stages):
        first_f = {}
        for k, node in enumerate(seq):
            if node.op is OpType.F:
                first_f.setdefault((node.layer_group, node.mb), k)
        for k, node in enumerate(seq):
            if node.op is not OpType.BW:
                continue
            pos = first_f.get((node.layer_group, node.mb))
            if pos is None:
                bad.append("stage %d 上有 BW 但本 stage 没有对应的 F：%s" % (i, _fmt(node)))
            elif pos > k:
                bad.append(
                    "stage %d 上 BW 排在 F 之前（F 在第 %d 个，BW 在第 %d 个）：%s"
                    % (i, pos, k, _fmt(node))
                )
    return bad


def _positions(plan) -> dict:
    """计算节点的 key → `(stage, index)`。重复的 key 以最后一个为准（重复由性质 2 管）。"""
    pos = {}
    for s, seq in enumerate(plan.stages):
        for k, node in enumerate(seq):
            if node.op.is_computation():
                pos[node.key()] = (s, k)
    return pos


def _pair_positions(plan) -> dict:
    """`comm_pair_id` → {"send": [(s,k)...], "recv": [(s,k)...]}。"""
    pairs = {}
    for s, seq in enumerate(plan.stages):
        for k, node in enumerate(seq):
            if not node.op.is_communication():
                continue
            slot = pairs.setdefault(node.comm_pair_id, {"send": [], "recv": []})
            slot["send" if node.op.is_send() else "recv"].append((s, k))
    return pairs


def oracle_check_p4_dependencies(plan) -> list:
    """性质 4 依赖可解：前驱存在、整张图无环、每个节点都可达。

    图的边有三种，这是“运行时是个按列表顺序执行的哑执行器”直接推出来的：

    * **程序序**：同一个 stage 里第 k 个节点必须在第 k+1 个之前跑完；
    * **数据依赖**：计算节点 → 它的前驱（`get_prev_key`）；
    * **收发**：同一个 `comm_pair_id` 的 SEND → RECV。

    光看数据依赖永远无环（`get_prev_key` 本身是一条链）；**环只会从程序序和数据依赖
    的组合里长出来**，所以这三种边必须一起算。
    """
    bad = []
    pos = _positions(plan)
    nodes = [(s, k) for s, seq in enumerate(plan.stages) for k in range(len(seq))]
    succ = {n: [] for n in nodes}
    indeg = {n: 0 for n in nodes}

    def add_edge(a, b):
        succ[a].append(b)
        indeg[b] += 1

    for s, seq in enumerate(plan.stages):
        for k in range(1, len(seq)):
            add_edge((s, k - 1), (s, k))
    for s, seq in enumerate(plan.stages):
        for k, node in enumerate(seq):
            if not node.op.is_computation():
                continue
            try:
                prev = node.get_prev_key(plan.num_layer_groups)
            except AssertionError as exc:
                bad.append("%s 的 layer_group 越界：%s" % (_fmt(node), exc))
                continue
            if prev is None:
                continue
            if prev not in pos:
                bad.append(
                    "%s 的前驱 %s layer_group=%d mb=%d 在计划里不存在"
                    % (_fmt(node), prev.op.name, prev.layer_group, prev.mb)
                )
                continue
            add_edge(pos[prev], (s, k))
    for pair_id, slot in _pair_positions(plan).items():
        if len(slot["send"]) == 1 and len(slot["recv"]) == 1:
            add_edge(slot["send"][0], slot["recv"][0])

    ready = [n for n in nodes if indeg[n] == 0]
    done = 0
    while ready:
        cur = ready.pop()
        done += 1
        for nxt in succ[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    if done != len(nodes):
        stuck = [n for n in nodes if indeg[n] > 0]
        shown = ", ".join("stages[%d][%d]=%s" % (s, k, _fmt(plan.stages[s][k])) for s, k in stuck[:6])
        bad.append("依赖成环或不可达，还挂着 %d 个节点：%s" % (len(stuck), shown))
    return bad


def oracle_check_p5_comm_pairing(plan) -> list:
    """性质 5 收发配对：一个 SEND 对一个 RECV、在对端、`comm_peer_stage` 互指；同 stage 不插通信。"""
    bad = []
    for pair_id, slot in sorted(_pair_positions(plan).items(), key=lambda kv: (kv[0] is None, kv[0])):
        sends, recvs = slot["send"], slot["recv"]
        if len(sends) != 1 or len(recvs) != 1:
            shown = [
                "stages[%d][%d]=%s" % (s, k, _fmt(plan.stages[s][k])) for s, k in sends + recvs
            ]
            bad.append(
                "comm_pair_id=%s 的收发不是一对一（%d 个 SEND、%d 个 RECV）：%s"
                % (pair_id, len(sends), len(recvs), ", ".join(shown))
            )
            continue
        (ss, sk), (rs, rk) = sends[0], recvs[0]
        send, recv = plan.stages[ss][sk], plan.stages[rs][rk]
        if send.op.peer_type() is not recv.op:
            bad.append(
                "comm_pair_id=%s 的两头 op 不配：%s 对 %s" % (pair_id, _fmt(send), _fmt(recv))
            )
        if ss == rs:
            bad.append(
                "comm_pair_id=%s 的收发都在 stage %d 上（同 stage 的边不许插通信节点）：%s"
                % (pair_id, ss, _fmt(send))
            )
        if send.comm_peer_stage != rs or recv.comm_peer_stage != ss:
            bad.append(
                "comm_pair_id=%s 的 comm_peer_stage 没有互指：SEND 在 stage %d 指 %s，"
                "RECV 在 stage %d 指 %s" % (pair_id, ss, send.comm_peer_stage, rs, recv.comm_peer_stage)
            )
        if send.mb != recv.mb:
            bad.append(
                "comm_pair_id=%s 的两头不是同一个微批：%s 对 %s" % (pair_id, _fmt(send), _fmt(recv))
            )
    return bad


def oracle_check_p6_recv_before_consumer(plan) -> list:
    """性质 6 接收早于消费：每个 RECV 排在本 stage 消费它的那个计算节点之前。

    谁消费它：按决策表 4.8，通信节点的 `layer_group` 取本 stage 侧，所以
    `RECV_ACT(lg, mb)` 的消费者就是本 stage 的 `F(lg, mb)`，`RECV_GRAD(lg, mb)` 的
    消费者就是本 stage 的 `BW(lg, mb)`。
    """
    bad = []
    wanted = {OpType.RECV_ACT: OpType.F, OpType.RECV_GRAD: OpType.BW}
    for i, seq in enumerate(plan.stages):
        for k, node in enumerate(seq):
            if node.op not in wanted:
                continue
            want = wanted[node.op]
            spot = None
            for j, other in enumerate(seq):
                if other.op is want and other.layer_group == node.layer_group and other.mb == node.mb:
                    spot = j
                    break
            if spot is None:
                bad.append(
                    "stage %d 上 %s 没有消费者（本 stage 找不到 %s layer_group=%d mb=%d）"
                    % (i, _fmt(node), want.name, node.layer_group, node.mb)
                )
            elif spot < k:
                bad.append(
                    "stage %d 上 RECV 排在消费它的计算节点之后（消费者在第 %d 个，"
                    "RECV 在第 %d 个）：%s" % (i, spot, k, _fmt(node))
                )
    return bad


def oracle_check_p7_no_deadlock(plan) -> list:
    """性质 7 不死锁：按"攒批 + 一批里每一对都配上才算过去"推进，所有 stage 都要走到底。

    攒批判据：从当前位置起**连续的一段通信节点**是一批，一起挂上（`batch_isend_irecv`
    的语义），下一个计算节点要用它们，所以在那之前必须全部完成。一对传输只要两头都挂
    上过就算消解（挂上就不会撤，所以用一个累积的 `resolved` 集合记住，不能只看当前这
    一轮——不然“对端已经走过去了”会被误判成死锁）。

    一轮下来没有任何一批能完成、而又没走完，就是死锁。
    """
    num = len(plan.stages)
    ptr = [0] * num
    pairs = _pair_positions(plan)
    resolved = set()
    while True:
        changed = False
        for s in range(num):
            seq = plan.stages[s]
            while ptr[s] < len(seq) and seq[ptr[s]].op.is_computation():
                ptr[s] += 1
                changed = True
        batches = []
        for s in range(num):
            seq = plan.stages[s]
            k = ptr[s]
            batch = []
            while k < len(seq) and seq[k].op.is_communication():
                batch.append((s, k))
                k += 1
            batches.append(batch)
        posted = set()
        for batch in batches:
            posted.update(batch)
        for pair_id, slot in pairs.items():
            if len(slot["send"]) != 1 or len(slot["recv"]) != 1:
                continue
            if slot["send"][0] in posted and slot["recv"][0] in posted:
                resolved.add(pair_id)
        for s in range(num):
            batch = batches[s]
            if not batch:
                continue
            ok = True
            for spot in batch:
                pid = plan.stages[spot[0]][spot[1]].comm_pair_id
                if pid not in resolved:
                    ok = False
                    break
            if ok:
                ptr[s] += len(batch)
                changed = True
        if not changed:
            break
    bad = []
    for s in range(num):
        if ptr[s] < len(plan.stages[s]):
            node = plan.stages[s][ptr[s]]
            bad.append(
                "死锁：stage %d 卡在第 %d 个节点 %s（comm_pair_id=%s），后面还有 %d 个没跑"
                % (s, ptr[s], _fmt(node), node.comm_pair_id, len(plan.stages[s]) - ptr[s])
            )
    return bad


def oracle_check_p8_times(plan, config: GraphConfig, check_duration: bool = True) -> list:
    """性质 8 时间自洽：`start_time` 不早于所有前驱的 `end_time`，跨 stage 还要加 `cost_comm`。

    三件事分开量：

    * 每个计算节点都得有时间，且 `end - start` 等于本 stage 的 `cost_f` / `cost_b`
      （`check_duration`）。**不量这一条的话，“所有时间一律填 0" 这种实现能骗过
      性质 8**：0 >= 0 处处成立。
    * 同一个 stage 里计算节点按程序序不重叠（哑执行器是串行的）。
    * 数据依赖：本 stage 的前驱直接比；跨 stage 的前驱要再加上那条链路的 `cost_comm`。

    通信节点的时间 pass 3 不一定填（它排在 pass 4 之前，那会儿收发节点还不存在），所以
    通信节点只在它确实有时间的时候才量。
    """
    bad = []
    pos = {}
    for s, seq in enumerate(plan.stages):
        for k, node in enumerate(seq):
            if node.op.is_computation():
                pos[node.key()] = (s, k, node)
    for s, seq in enumerate(plan.stages):
        prev = None
        for node in seq:
            if not node.op.is_computation():
                continue
            if node.start_time is None or node.end_time is None:
                bad.append("stage %d 上 %s 的时间没填（start=%r end=%r）" % (s, _fmt(node), node.start_time, node.end_time))
                prev = node
                continue
            want = config.cost_f[s] if node.op is OpType.F else config.cost_b[s]
            if check_duration and abs((node.end_time - node.start_time) - want) > TIME_TOL:
                bad.append(
                    "stage %d 上 %s 的时长是 %r，应当是本 stage 的 cost %r"
                    % (s, _fmt(node), node.end_time - node.start_time, want)
                )
            if prev is not None and prev.end_time is not None:
                if node.start_time < prev.end_time - TIME_TOL:
                    bad.append(
                        "stage %d 上 %s 的 start_time %r 早于它前一个节点 %s 的 end_time %r"
                        % (s, _fmt(node), node.start_time, _fmt(prev), prev.end_time)
                    )
            prev = node
    for s, seq in enumerate(plan.stages):
        for node in seq:
            if not node.op.is_computation() or node.start_time is None:
                continue
            key = node.get_prev_key(plan.num_layer_groups)
            if key is None or key not in pos:
                continue
            ps, _, pnode = pos[key]
            if pnode.end_time is None:
                continue
            extra = 0.0
            if ps != s:
                link = min(ps, s)
                extra = config.cost_comm[link] if 0 <= link < len(config.cost_comm) else 0.0
            if node.start_time < pnode.end_time + extra - TIME_TOL:
                bad.append(
                    "stage %d 上 %s 的 start_time %r 早于前驱 %s（在 stage %d）的 end_time %r"
                    " 加上链路耗时 %r" % (s, _fmt(node), node.start_time, _fmt(pnode), ps, pnode.end_time, extra)
                )
    return bad


def oracle_check_peer_stage_fields(plan) -> list:
    """`recv_peer_stage` / `send_peer_stage` 这两个字段填对了没有（pass 2 的产物）。

    这不在卡列的八条性质里，但它是 pass 2 唯一的产出，而且**运行时只认这两个字段**
    （决策表 4.6），填错了就是去找错的 rank 收发。独立推法只用接口文档第 3、5 节：

    * `recv_peer_stage`：本节点前驱所在的 stage；前驱不存在或就在本 stage 时是 `None`。
    * `send_peer_stage`：消费本节点的那个节点所在的 stage（谁的前驱是我）；没有消费者
      或消费者就在本 stage 时是 `None`。
    """
    bad = []
    pos = _positions(plan)
    consumer = {}
    for s, seq in enumerate(plan.stages):
        for node in seq:
            if not node.op.is_computation():
                continue
            key = node.get_prev_key(plan.num_layer_groups)
            if key is not None:
                consumer[key] = s
    for s, seq in enumerate(plan.stages):
        for node in seq:
            if not node.op.is_computation():
                continue
            key = node.get_prev_key(plan.num_layer_groups)
            want_recv = None
            if key is not None and key in pos:
                ps = pos[key][0]
                want_recv = ps if ps != s else None
            if node.recv_peer_stage != want_recv:
                bad.append(
                    "stage %d 上 %s 的 recv_peer_stage 是 %r，应当是 %r"
                    % (s, _fmt(node), node.recv_peer_stage, want_recv)
                )
            cs = consumer.get(node.key())
            want_send = cs if (cs is not None and cs != s) else None
            if node.send_peer_stage != want_send:
                bad.append(
                    "stage %d 上 %s 的 send_peer_stage 是 %r，应当是 %r"
                    % (s, _fmt(node), node.send_peer_stage, want_send)
                )
    return bad


#: 性质号 → (一句话, 判定函数)。判定函数签名统一成 `(plan, config)`。
ORACLE_PROPERTIES = {
    1: ("位置一致", lambda plan, config: oracle_check_p1_stage_matches_index(plan)),
    2: ("完备且不重复", lambda plan, config: oracle_check_p2_complete_and_unique(plan)),
    3: ("局部次序", lambda plan, config: oracle_check_p3_local_order(plan)),
    4: ("依赖可解", lambda plan, config: oracle_check_p4_dependencies(plan)),
    5: ("收发配对", lambda plan, config: oracle_check_p5_comm_pairing(plan)),
    6: ("接收早于消费", lambda plan, config: oracle_check_p6_recv_before_consumer(plan)),
    7: ("不死锁", lambda plan, config: oracle_check_p7_no_deadlock(plan)),
    8: ("时间自洽", lambda plan, config: oracle_check_p8_times(plan, config)),
}


# ---------------------------------------------------------------------------
# 三、反例清单
# ---------------------------------------------------------------------------


@dataclass
class Mutant:
    """一个反例：一份**只坏一处**的计划，加上"谁该拦住它"和"报错里必须说出什么"。

    `checker` 说该由哪个 pass 拦住，取值就是 `docs/接口.md` 第 9 节那五个 pass 的名字。
    `localize` 是报错消息里必须出现的定位信息：`where` 是 stage 号（第一版 layer_group
    和它数值相等），`mb` 是微批号，`op` 是节点的 op 名。

    `localize_alts` 是**别的也算对**的定位信息。成环和死锁这两类反例要它：环上的任何一个
    节点、互等的任何一方，说出来都算"说得出卡在哪"，裁判不该硬指定是哪一个——那是实现的
    自由。只要报错里**完整说出其中任意一个节点**（op 名 + stage 号 + 微批号）就算过。
    """

    name: str
    prop: int
    severity: str  # "明显坏" | "刚好坏一点"
    plan: object
    config: GraphConfig
    checker: str
    localize: dict
    broken: str
    catches: str
    still_clean: tuple = ()
    same_multiset_as: object = None
    localize_alts: tuple = ()

    def localize_candidates(self) -> tuple:
        """全部可接受的定位信息，报错消息对上任意一个就算过。"""
        return (self.localize,) + tuple(self.localize_alts)


def _find(seq, op: OpType, mb: int) -> int:
    for k, node in enumerate(seq):
        if node.op is op and node.mb == mb:
            return k
    raise AssertionError("反例构造出错：stage 列表里找不到 %s mb=%d" % (op.name, mb))


def _node_multiset(plan):
    out = []
    for seq in plan.stages:
        for node in seq:
            out.append((node.op.name, node.stage, node.mb, node.layer_group, node.comm_pair_id))
    return sorted(out)


def build_mutants() -> list:
    """造出全部反例。每条性质至少两个：一个"明显坏"，一个"刚好坏一点"。"""
    out = []

    # ---- 性质 1：位置一致 ----
    plan = canonical_compute_plan(2, 2)
    plan.stages[0], plan.stages[1] = plan.stages[1], plan.stages[0]
    out.append(
        Mutant(
            name="p1_明显_两个stage的列表整体对调",
            prop=1,
            severity="明显坏",
            plan=plan,
            config=make_config(2, 2),
            checker="pre_validate",
            localize={"where": 0, "mb": 1, "op": "F"},
            broken="stages[0] 里全是 stage=1 的节点，stages[1] 里全是 stage=0 的节点。",
            catches="抓住把 plan.stages 当成“任意顺序的节点桶”、从不核对外层下标的实现——"
            "这种实现在运行时会让每个 rank 执行别人的那一列。",
        )
    )

    plan = canonical_compute_plan(4, 8)
    plan.stages[2][_find(plan.stages[2], OpType.F, 5)].stage = 0
    out.append(
        Mutant(
            name="p1_刚好_一个节点的stage写错",
            prop=1,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(4, 8),
            checker="pre_validate",
            localize={"where": 2, "mb": 5, "op": "F"},
            broken="stages[2] 里 F(mb=5) 的 stage 字段是 0，其余 63 个节点都对。",
            catches="抓住“只抽查第一个节点”或“只核对 stage 的集合、不核对每一个”的实现。",
        )
    )

    # ---- 性质 2：完备且不重复 ----
    plan = canonical_compute_plan(2, 2)
    plan.stages[1] = [n for n in plan.stages[1] if n.op is not OpType.BW]
    out.append(
        Mutant(
            name="p2_明显_整个stage的BW全漏",
            prop=2,
            severity="明显坏",
            plan=plan,
            config=make_config(2, 2),
            checker="pre_validate",
            localize={"where": 1, "mb": 1, "op": "BW"},
            broken="stage 1 上一个 BW 都没有。",
            catches="抓住只数总数、不按 (layer_group, mb) 逐个点名的实现。",
        )
    )

    plan = canonical_compute_plan(4, 8)
    del plan.stages[2][_find(plan.stages[2], OpType.F, 5)]
    out.append(
        Mutant(
            name="p2_刚好_漏掉一个F",
            prop=2,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(4, 8),
            checker="pre_validate",
            localize={"where": 2, "mb": 5, "op": "F"},
            broken="stage 2 少了 F(mb=5)，别的 63 个节点都在。",
            catches="抓住“只检查有没有多、不检查有没有少”的实现（漏一个前向=那一段权重拿不到梯度，"
            "bf16 下梯度比较未必看得出来）。",
        )
    )

    plan = canonical_compute_plan(4, 8)
    spot = _find(plan.stages[2], OpType.BW, 5)
    plan.stages[2].insert(spot + 1, copy.deepcopy(plan.stages[2][spot]))
    out.append(
        Mutant(
            name="p2_刚好_一个BW做了两次",
            prop=2,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(4, 8),
            checker="pre_validate",
            localize={"where": 2, "mb": 5, "op": "BW"},
            broken="stage 2 上 BW(mb=5) 连着出现两次。",
            catches="抓住“只检查有没有少、不检查有没有多”的实现。重复反向在上游是硬错："
            "`backward_step` 是 keep_graph=False，同一个 output_tensor 不能反向两次。",
        )
    )

    plan = canonical_compute_plan(4, 8)
    plan.stages[2][_find(plan.stages[2], OpType.F, 5)].mb = 8
    out.append(
        Mutant(
            name="p2_刚好_一个节点的mb越界",
            prop=2,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(4, 8),
            checker="pre_validate",
            localize={"where": 2, "mb": 8, "op": "F"},
            broken="stage 2 上有个 F 的 mb 是 8，而 num_microbatches 是 8（合法范围 [0, 8)）。",
            catches="抓住拿节点自己报的 mb 当下标去建表、而不照 [0, num_microbatches) 点名的实现。",
        )
    )

    plan = canonical_compute_plan(4, 8)
    plan.stages[2][_find(plan.stages[2], OpType.F, 5)].layer_group = 1
    out.append(
        Mutant(
            name="p2_刚好_一个节点的layer_group写成邻居的",
            prop=2,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(4, 8),
            checker="pre_validate",
            localize={"where": 2, "mb": 5, "op": "F"},
            broken="stage 2 上 F(mb=5) 的 layer_group 是 1（该是 2）：(1,5) 的 F 多了一个、(2,5) 的少了一个。"
            "注意它的 stage 字段仍是 2，所以性质 1 还成立。",
            catches="抓住“只看 stage、不看 layer_group”的实现。第一版两者数值相等，拿 stage 顶替 "
            "layer_group 能跑通，但到了交错式就全错——这正是接口文档第 4 节要分开这两个字段的理由。",
            still_clean=(1,),
        )
    )

    # ---- 性质 3：局部次序 ----
    plan = canonical_compute_plan(2, 8)
    plan.stages[0].reverse()
    out.append(
        Mutant(
            name="p3_明显_整个stage的顺序颠倒",
            prop=3,
            severity="明显坏",
            plan=plan,
            config=make_config(2, 8),
            checker="pre_validate",
            localize={"where": 0, "mb": 7, "op": "BW"},
            broken="stage 0 的节点列表整体倒过来，于是大半微批的 BW 排在它的 F 之前。",
            catches="抓住根本不看顺序、只看集合的实现。",
            still_clean=(1, 2),
            same_multiset_as=canonical_compute_plan(2, 8),
        )
    )

    plan = canonical_compute_plan(4, 8)
    seq = plan.stages[1]
    a, b = _find(seq, OpType.F, 5), _find(seq, OpType.BW, 5)
    seq[a], seq[b] = seq[b], seq[a]
    out.append(
        Mutant(
            name="p3_刚好_只把一个微批的F和BW对调",
            prop=3,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(4, 8),
            checker="pre_validate",
            localize={"where": 1, "mb": 5, "op": "BW"},
            broken="stage 1 上只有 mb=5 的 F 和 BW 换了位置，别的 15 个节点一动没动，节点的多重集不变。",
            catches="抓住“看了顺序但只看第一个 BW 之前有没有 F”或“只比较 F 的个数和 BW 的个数”的实现。",
            still_clean=(1, 2),
            same_multiset_as=canonical_compute_plan(4, 8),
        )
    )

    # ---- 性质 4：依赖可解（前驱不存在 → pass 2；成环 → pass 3）----
    plan = canonical_compute_plan(2, 2)
    plan.num_layer_groups = 3
    out.append(
        Mutant(
            name="p4_明显_前驱不存在（num_layer_groups说有3组而只写了2组）",
            prop=4,
            severity="明显坏",
            plan=plan,
            config=make_config(2, 2, num_layer_groups=3),
            checker="add_peer_stage",
            localize={"where": 2, "mb": 1, "op": "BW"},
            localize_alts=(
                {"where": 1, "mb": 0, "op": "BW"},
                {"where": 1, "mb": 1, "op": "BW"},
                {"where": 2, "mb": 0, "op": "BW"},
            ),  # 报错的节点或缺的那个 key，说出哪个都算
            broken="计划声明 num_layer_groups=3，但只有层组 0 和 1 的节点。于是 BW(layer_group=1) 的"
            "前驱按 get_prev_key 是 BW(layer_group=2)，它不存在。",
            catches="抓住“前驱查不到就当没有前驱、静默跳过”的实现。接口文档第 9 节要求 pass 2 "
            "报错并打印缺的是哪个 key。注意：如果先过 pass 1，这份计划会先被性质 2 拦住，所以这一条"
            "直接喂给 pass 2，单独量它那条分支。",
        )
    )

    # 下标取得互不相同（stage 2、mb 5、layer_group 9），这样"报错里说出了哪个节点"才真的
    # 可判——如果都挑成 1，一条"出错了，1"的消息也能蒙对。
    plan = canonical_compute_plan(4, 8)
    plan.stages[2][_find(plan.stages[2], OpType.F, 5)].layer_group = 9
    out.append(
        Mutant(
            name="p4_刚好_一个节点的layer_group超出层组总数",
            prop=4,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(4, 8),
            checker="add_peer_stage",
            localize={"where": 2, "mb": 5, "op": "F"},
            localize_alts=({"where": 9, "mb": 5, "op": "F"},),  # 说 stage 2 或说 layer_group 9 都算
            broken="stage 2 上 F(mb=5) 的 layer_group 是 9，而 num_layer_groups 是 4。",
            catches="抓住不把 get_prev_key 的越界断言当回事的实现（接口文档第 5 节：越界是 "
            "AssertionError）。顺带要求报错里说得出是哪个节点——graph.py 自带的那句断言只说了 "
            "layer_group 和 n_layer_groups，没说 stage 和 mb，所以 pass 2 要么自己接住再补上节点信息，"
            "要么这条会不过（见回执里“报错消息的定位信息”那一段）。",
        )
    )

    # 成环：数据依赖本身永远无环，环只从“程序序 + 数据依赖”的组合里长出来。
    from flexsched.graph import Plan

    stage0 = [
        Node(op=OpType.F, stage=0, mb=0, layer_group=0),
        Node(op=OpType.BW, stage=0, mb=0, layer_group=0),
        Node(op=OpType.F, stage=0, mb=1, layer_group=0),
        Node(op=OpType.BW, stage=0, mb=1, layer_group=0),
    ]
    stage1 = [
        Node(op=OpType.F, stage=1, mb=1, layer_group=1),
        Node(op=OpType.BW, stage=1, mb=1, layer_group=1),
        Node(op=OpType.F, stage=1, mb=0, layer_group=1),
        Node(op=OpType.BW, stage=1, mb=0, layer_group=1),
    ]
    out.append(
        Mutant(
            name="p4_明显_两个stage的微批顺序相反导致成环",
            prop=4,
            severity="明显坏",
            plan=Plan(
                num_stages=2,
                num_microbatches=2,
                num_layer_groups=2,
                produced_by="oracle_mutant_cycle_obvious",
                stages=[stage0, stage1],
            ),
            config=make_config(2, 2),
            checker="add_time",
            localize={"where": 0, "mb": 0, "op": "BW"},
            localize_alts=(
                {"where": 0, "mb": 1, "op": "F"},
                {"where": 1, "mb": 1, "op": "F"},
                {"where": 1, "mb": 1, "op": "BW"},
                {"where": 1, "mb": 0, "op": "F"},
                {"where": 1, "mb": 0, "op": "BW"},
            ),  # 环上的任何一个节点
            broken="stage 0 按 mb0、mb1 的顺序串行跑，stage 1 倒过来按 mb1、mb0 跑。环是："
            "stage0 的 BW(mb0) 要等 stage1 的 BW(mb0)，它在 stage1 的列表里排在 F(mb1) 后面，"
            "而 F(mb1) 要等 stage0 的 F(mb1)，后者在 stage0 的列表里排在 BW(mb0) 后面。",
            catches="抓住只按数据依赖做拓扑排序、**不把同一个 stage 内的程序序当成边**的实现。"
            "光看数据依赖这份计划是无环的（get_prev_key 本身就是一条链），所以漏掉程序序这条边的"
            "实现会放它过去，然后在真机上死锁。这份计划过得了 pass 1（每个 stage 内 F 都在 BW 之前）。",
            still_clean=(1, 2, 3),
        )
    )

    plan = canonical_compute_plan(2, 4)
    seq = plan.stages[1]
    a, b = _find(seq, OpType.BW, 0), _find(seq, OpType.F, 2)
    seq[a], seq[b] = seq[b], seq[a]
    out.append(
        Mutant(
            name="p4_刚好_单次对调造出的环",
            prop=4,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(2, 4),
            checker="add_time",
            localize={"where": 1, "mb": 2, "op": "F"},
            localize_alts=(
                {"where": 1, "mb": 1, "op": "F"},
                {"where": 1, "mb": 1, "op": "BW"},
                {"where": 1, "mb": 0, "op": "BW"},
                {"where": 0, "mb": 0, "op": "BW"},
                {"where": 0, "mb": 2, "op": "F"},
            ),  # 环上的任何一个节点
            broken="在合法的 1F1B 上，只把 stage 1 的 BW(mb=0) 和 F(mb=2) 对调。环是：stage1 的 "
            "F(mb2) 要等 stage0 的 F(mb2)，后者排在 stage0 的 BW(mb0) 之后，而 BW(mb0) 要等 stage1 的 "
            "BW(mb0)，它现在排在 F(mb2) 之后。两个节点换一下位置，节点的多重集不变，每个 stage 内 F "
            "仍都在 BW 之前。",
            catches="抓住“看着像 1F1B 就放过”的实现，以及把检查做成“抽查几个相邻节点”的实现。",
            still_clean=(1, 2, 3),
            same_multiset_as=canonical_compute_plan(2, 4),
        )
    )

    # ---- 性质 5：收发配对（底板是已经带收发节点的计划，喂给 pass 5）----
    plan = canonical_comm_plan(2, 2)
    plan.stages[1] = [n for n in plan.stages[1] if n.op is not OpType.RECV_ACT]
    out.append(
        Mutant(
            name="p5_明显_对端的RECV_ACT全删了",
            prop=5,
            severity="明显坏",
            plan=plan,
            config=make_config(2, 2),
            checker="validate_comm",
            localize={"where": 0, "mb": 1, "op": "SEND_ACT"},
            broken="stage 1 上的 RECV_ACT 一个不留，stage 0 的每个 SEND_ACT 都没有对端。",
            catches="抓住只在本 stage 内自洽地查一遍、从不去对端核对的实现。",
        )
    )

    plan = canonical_comm_plan(4, 2)
    for node in plan.stages[2]:
        if node.op is OpType.RECV_ACT and node.mb == 1:
            node.comm_pair_id = 10000
            break
    out.append(
        Mutant(
            name="p5_刚好_一个RECV的comm_pair_id改成没人用的值",
            prop=5,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(4, 2),
            checker="validate_comm",
            localize={"where": 2, "mb": 1, "op": "RECV_ACT"},
            # 一处改动造出两个落单的节点：stage 2 上那个 RECV，和它原来的对端——stage 1 上的
            # SEND_ACT(mb=1)。说出哪一个都算「说得出卡在哪」，裁判不该规定先报哪一头。
            localize_alts=({"where": 1, "mb": 1, "op": "SEND_ACT"},),
            broken="stage 2 上 RECV_ACT(mb=1) 的 comm_pair_id 改成 10000，别的 id 一个没动。"
            "于是正好一个 SEND 落单、一个 RECV 落单，收发节点的总数不变。",
            catches="抓住只数“SEND 的个数等于 RECV 的个数”的实现——个数对得上，配对却是错的。",
        )
    )

    plan = canonical_comm_plan(4, 2)
    for node in plan.stages[2]:
        if node.op is OpType.RECV_ACT and node.mb == 1:
            node.comm_peer_stage = 3
            break
    out.append(
        Mutant(
            name="p5_刚好_一个RECV的comm_peer_stage指错了对端",
            prop=5,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(4, 2),
            checker="validate_comm",
            localize={"where": 2, "mb": 1, "op": "RECV_ACT"},
            broken="stage 2 上 RECV_ACT(mb=1) 的 comm_peer_stage 是 3（该是 1），而 comm_pair_id 没动——"
            "配对还能配上，但两边的 comm_peer_stage 不再互指。",
            catches="抓住只按 comm_pair_id 配对、不核对 comm_peer_stage 互指的实现。决策表 4.6 说运行时"
            "只认 recv_peer_stage / send_peer_stage，这个字段错了运行时就会去找错的 rank 收。",
        )
    )

    plan = canonical_comm_plan(2, 1)
    seq = plan.stages[1]
    spot = _find(seq, OpType.BW, 0)
    seq.insert(
        spot,
        Node(
            op=OpType.RECV_ACT, stage=1, mb=0, layer_group=1, comm_peer_stage=1, comm_pair_id=20000
        ),
    )
    seq.insert(
        spot,
        Node(
            op=OpType.SEND_ACT, stage=1, mb=0, layer_group=1, comm_peer_stage=1, comm_pair_id=20000
        ),
    )
    out.append(
        Mutant(
            name="p5_刚好_给同stage的F到BW那条边也插了一对收发",
            prop=5,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(2, 1),
            checker="validate_comm",
            localize={"where": 1, "mb": 0, "op": "SEND_ACT"},
            broken="最后一个层组的 F → BW 是同 stage 的边，不该有通信节点。这里在 stage 1 上给它插了"
            "一对 comm_peer_stage 都指向自己的 SEND_ACT / RECV_ACT。",
            catches="抓住“对每条依赖边都插一对收发、不判断前驱是不是在本 stage”的实现。自己给自己"
            "发在真机上就是一个 rank 和自己收发，NCCL 直接挂住。",
        )
    )

    # ---- 性质 6：接收早于消费 ----
    plan = canonical_comm_plan(2, 2)
    recvs = [n for n in plan.stages[1] if n.op is OpType.RECV_ACT]
    plan.stages[1] = [n for n in plan.stages[1] if n.op is not OpType.RECV_ACT] + recvs
    out.append(
        Mutant(
            name="p6_明显_所有RECV_ACT挪到stage列表末尾",
            prop=6,
            severity="明显坏",
            plan=plan,
            config=make_config(2, 2),
            checker="add_time_or_validate_comm",
            localize={"where": 1, "mb": 1, "op": "RECV_ACT"},
            broken="stage 1 上所有 RECV_ACT 都挪到了列表最后，排在消费它们的 F 之后。",
            catches="抓住“只要收发配得上就算过”的实现——配对是对的，位置是错的。运行时是哑执行器，"
            "按列表顺序走，F 会读到还没收到的激活。",
        )
    )

    plan = canonical_comm_plan(4, 8)
    seq = plan.stages[2]
    r = [k for k, n in enumerate(seq) if n.op is OpType.RECV_ACT and n.mb == 5][0]
    f = _find(seq, OpType.F, 5)
    seq[r], seq[f] = seq[f], seq[r]
    out.append(
        Mutant(
            name="p6_刚好_只把一个RECV_ACT和它的消费者对调",
            prop=6,
            severity="刚好坏一点",
            plan=plan,
            config=make_config(4, 8),
            checker="add_time_or_validate_comm",
            localize={"where": 2, "mb": 5, "op": "RECV_ACT"},
            broken="stage 2 上只有 mb=5 的 RECV_ACT 和它的消费者 F(mb=5) 换了位置，别的都没动。",
            catches="抓住“抽查”或“只看第一个 RECV”的实现。",
            same_multiset_as=canonical_comm_plan(4, 8),
        )
    )

    # ---- 性质 7：不死锁 ----
    stage0 = [
        Node(op=OpType.RECV_GRAD, stage=0, mb=0, layer_group=0, comm_peer_stage=1, comm_pair_id=1),
        Node(op=OpType.F, stage=0, mb=0, layer_group=0, send_peer_stage=1),
        Node(op=OpType.SEND_ACT, stage=0, mb=0, layer_group=0, comm_peer_stage=1, comm_pair_id=0),
        Node(op=OpType.BW, stage=0, mb=0, layer_group=0, recv_peer_stage=1),
    ]
    stage1 = [
        Node(op=OpType.RECV_ACT, stage=1, mb=0, layer_group=1, comm_peer_stage=0, comm_pair_id=0),
        Node(op=OpType.F, stage=1, mb=0, layer_group=1, recv_peer_stage=0),
        Node(op=OpType.BW, stage=1, mb=0, layer_group=1, send_peer_stage=0),
        Node(op=OpType.SEND_GRAD, stage=1, mb=0, layer_group=1, comm_peer_stage=0, comm_pair_id=1),
    ]
    out.append(
        Mutant(
            name="p7_明显_两个stage都从一个收开始，互等",
            prop=7,
            severity="明显坏",
            plan=Plan(
                num_stages=2,
                num_microbatches=1,
                num_layer_groups=2,
                produced_by="oracle_mutant_deadlock_obvious",
                stages=[stage0, stage1],
            ),
            config=make_config(2, 1),
            checker="validate_comm",
            localize={"where": 0, "mb": 0, "op": "RECV_GRAD"},
            localize_alts=(
                {"where": 1, "mb": 0, "op": "RECV_ACT"},
            ),  # 互等的任何一方
            broken="stage 0 的第一个节点就是 RECV_GRAD，它等 stage 1 的 SEND_GRAD；而 stage 1 的第一个"
            "节点是 RECV_ACT，它等 stage 0 的 SEND_ACT。两个 SEND 都排在对方等着的那个 RECV 后面，"
            "第一轮就谁都动不了。配对、收早于消费、F 在 BW 之前，这些都还成立。",
            catches="抓住“只静态配对、不做推进模拟”的检查器。每个 SEND 都有唯一的 RECV 对端，"
            "comm_peer_stage 也互指，所以只查性质 5 的实现会放它过去。",
            still_clean=(5, 6),
        )
    )

    stage0 = [
        Node(op=OpType.F, stage=0, mb=0, layer_group=0, send_peer_stage=1),
        Node(op=OpType.SEND_ACT, stage=0, mb=0, layer_group=0, comm_peer_stage=1, comm_pair_id=0),
        Node(op=OpType.F, stage=0, mb=1, layer_group=0, send_peer_stage=1),
        Node(op=OpType.RECV_GRAD, stage=0, mb=1, layer_group=0, comm_peer_stage=1, comm_pair_id=3),
        Node(op=OpType.BW, stage=0, mb=1, layer_group=0, recv_peer_stage=1),
        Node(op=OpType.SEND_ACT, stage=0, mb=1, layer_group=0, comm_peer_stage=1, comm_pair_id=2),
        Node(op=OpType.RECV_GRAD, stage=0, mb=0, layer_group=0, comm_peer_stage=1, comm_pair_id=1),
        Node(op=OpType.BW, stage=0, mb=0, layer_group=0, recv_peer_stage=1),
    ]
    stage1 = []
    for mb, act_id, grad_id in ((0, 0, 1), (1, 2, 3)):
        stage1.append(
            Node(
                op=OpType.RECV_ACT,
                stage=1,
                mb=mb,
                layer_group=1,
                comm_peer_stage=0,
                comm_pair_id=act_id,
            )
        )
        stage1.append(Node(op=OpType.F, stage=1, mb=mb, layer_group=1, recv_peer_stage=0))
        stage1.append(Node(op=OpType.BW, stage=1, mb=mb, layer_group=1, send_peer_stage=0))
        stage1.append(
            Node(
                op=OpType.SEND_GRAD,
                stage=1,
                mb=mb,
                layer_group=1,
                comm_peer_stage=0,
                comm_pair_id=grad_id,
            )
        )
    out.append(
        Mutant(
            name="p7_刚好_只把一个SEND_ACT挪到它后面那个RECV_GRAD之后",
            prop=7,
            severity="刚好坏一点",
            plan=Plan(
                num_stages=2,
                num_microbatches=2,
                num_layer_groups=2,
                produced_by="oracle_mutant_deadlock_subtle",
                stages=[stage0, stage1],
            ),
            config=make_config(2, 2),
            checker="validate_comm",
            localize={"where": 0, "mb": 1, "op": "RECV_GRAD"},
            localize_alts=(
                {"where": 1, "mb": 0, "op": "SEND_GRAD"},
                {"where": 1, "mb": 1, "op": "RECV_ACT"},
            ),  # 互等的任何一方
            broken="stage 0 做完 F(mb1) 之后没有马上发激活，而是先挂上 RECV_GRAD(mb1)、做 BW(mb1)，"
            "SEND_ACT(mb1) 排在它们后面。于是 stage 0 等 mb1 的梯度，而 stage 1 要算 mb1 的梯度就得先"
            "收到 mb1 的激活——那个 SEND 被 stage 0 自己挡在后面。一个节点换个位置，收发配对、收早于"
            "消费、F 在 BW 之前全都还成立。",
            catches="抓住“把攒批里每一对都当成能立刻配上”的检查器，和干脆不做推进模拟的检查器。"
            "**注意这份计划的计算节点部分（去掉收发）是无环的**，所以 pass 3 的那个模拟看不出问题："
            "死锁完全来自收发节点的位置，只有 pass 5 能抓。"
            "（卡里给的方向是“两个 stage 都先发后收”；实测在攒批语义下那样不死锁——连续的一段收发"
            "进同一批一起挂上，批内先后无关。真正死锁要的是**中间插了一个计算节点把那一批切开**，"
            "让该发的那个 SEND 落到下一批里。这一条按实测改成了现在这个构造。）",
            still_clean=(5, 6),
        )
    )

    return out


#: 全部反例。模块级只造一次。
MUTANTS = build_mutants()


# ---------------------------------------------------------------------------
# 四、性质 8 的反例：pass 3 可能算错时间的两种典型错法。
#     这两个不是“坏计划”，是“坏时间”，所以单独放，用来证明 oracle_check_p8_times 真的在量东西。
# ---------------------------------------------------------------------------


def _naive_times(plan, config: GraphConfig):
    """给一份只有计算节点的计划算一套**正确**的时间，用来当性质 8 的底板。

    这是裁判自己的那份离散事件模拟：按最长路径松弛到不动点。只在本文件内用于造“坏时间"
    反例，不是给被测代码用的参考实现——`impl-a` 的 pass 3 自己算自己的。
    """
    plan = copy.deepcopy(plan)
    pos = {}
    for s, seq in enumerate(plan.stages):
        for k, node in enumerate(seq):
            pos[node.key()] = (s, k)
    for _ in range(len(pos) + 2):
        changed = False
        for s, seq in enumerate(plan.stages):
            for k, node in enumerate(seq):
                want = config.cost_f[s] if node.op is OpType.F else config.cost_b[s]
                start = 0.0
                if k > 0:
                    start = max(start, seq[k - 1].end_time or 0.0)
                key = node.get_prev_key(plan.num_layer_groups)
                if key is not None and key in pos:
                    ps, pk = pos[key]
                    pend = plan.stages[ps][pk].end_time
                    if pend is not None:
                        extra = config.cost_comm[min(ps, s)] if ps != s else 0.0
                        start = max(start, pend + extra)
                if node.start_time is None or start > node.start_time:
                    node.start_time = start
                    node.end_time = start + want
                    changed = True
        if not changed:
            break
    return plan


def build_time_mutants() -> list:
    """性质 8 的反例：两种典型的"pass 3 算错时间"。"""
    out = []
    config = make_config(4, 4)
    base = _naive_times(canonical_compute_plan(4, 4), config)

    plan = copy.deepcopy(base)
    for seq in plan.stages:
        for node in seq:
            node.start_time = 0.0
            node.end_time = 0.0
    out.append(
        (
            "p8_明显_所有时间一律填0",
            "明显坏",
            plan,
            config,
            "每个节点的 start_time 和 end_time 都是 0。",
            "抓住“没真的做模拟、只把字段填上去”的实现。只量“start 不早于前驱的 end”是抓不住它的"
            "（0 >= 0 处处成立），所以性质 8 必须同时量时长等于本 stage 的 cost。",
        )
    )

    plan = copy.deepcopy(base)
    hit = False
    for s, seq in enumerate(plan.stages):
        for node in seq:
            key = node.get_prev_key(plan.num_layer_groups)
            if key is None:
                continue
            ps = key.layer_group  # 第一版 layer_group == stage
            if ps != s and not hit:
                node.start_time = node.start_time - COST_COMM
                node.end_time = node.end_time - COST_COMM
                hit = True
    assert hit, "反例构造出错：没找到跨 stage 的前驱"
    out.append(
        (
            "p8_刚好_跨stage的前驱没加链路耗时",
            "刚好坏一点",
            plan,
            config,
            "只有一个节点的 start_time 比它跨 stage 的前驱的 end_time 早了正好一个 cost_comm。",
            "抓住“算时间时忘了跨 stage 要加 cost_comm”的实现——这是接口文档第 9 节 pass 3 明确要求"
            "的一件事，忘了它算出来的时间会偏乐观，H-1F1B 的预热数本来就靠 cost_comm 定，时间表偏了"
            "就看不出慢链路的影响。",
        )
    )
    return out


TIME_MUTANTS = build_time_mutants()
