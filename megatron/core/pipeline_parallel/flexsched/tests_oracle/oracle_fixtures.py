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

    这是 `oracle` 对“五个 pass 跑完应该长什么样”的独立预期，用来当性质 5/6 和「通信造成
    的循环等待」那几条反例的底板（它们说的都是插完收发之后的形状）。
    """
    return attach_comm_nodes(canonical_compute_plan(num_stages, num_microbatches))


def attach_comm_nodes(base):
    """给一份**只有计算节点**的计划补上收发节点和 `peer_stage`。原地改 `base` 并返回它。

    收发的位置取最朴素的那种（也是决策表 4.11 给第一版定的那种）：`RECV` 紧贴在消费它的
    计算节点之前，`SEND` 紧贴在产出它的计算节点之后。通信节点的 `layer_group` 按
    **决策表 4.8** 取本 stage 侧，即和它紧贴的那个计算节点相同。同 stage 的边（最后一个
    层组的 F → BW）不插通信节点。

    只认 `layer_group == stage` 的第一版形状，所以 1F1B 和任意 δ 的计划都能用。
    """
    from flexsched.graph import Plan

    num_stages = base.num_stages
    num_microbatches = base.num_microbatches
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
    base.stages = stages
    base.produced_by = "%s+oracle_comm" % base.produced_by
    return base


def min_microbatches_for_delta(num_stages: int, delta: int) -> int:
    """扫 δ 时 `m` 的下限：`δ(S-1) + 1`。

    **这不是品味问题，是扫描有不有效的问题**（技术方案 12.7 第 1 条）。启动数向量的规则 4
    把每一项钳在 `m` 上，`m` 不够大时**钳位会把不同的 δ 压成同一份计划**——于是「扫了等于
    没扫」，而且会给出「全部通过」的假证据。

    最要紧的是**没有哪一层会替你拦住这件事**（决策表 4.18 的病例）：规则 3 只要求向量
    **非增**，而钳位**保持非增**，所以钳位后的向量照样通得过 `validate_launch_counts`。
    实测：`δ=5, S=4` 的原始向量 `[16,11,6,1]` 在 `m=8` 时被拦（越界），但钳位后的
    `[8,8,6,1]` **通过**，而它实际的 δ 已经是 `[0,2,5]`。

    所以这条要写成**硬断言**，不是注释；而且还要**从产出的计划反推实际 δ 再断言**
    （决策表 4.18a：输入和断言之间有变换时，权威是产出物）。
    """
    return delta * (num_stages - 1) + 1


def launch_counts_for_delta(num_stages: int, num_microbatches: int, delta: int) -> tuple:
    """δ 等差的启动数向量，按 `m` 钳位。

    定义照接口文档第 13 节：0-indexed，`launch[r]` 是 stage r 预热期启动的前向数，
    `launch[S-1] == 1`，相邻差 δ。于是 `launch[r] = δ(S-1-r) + 1`，再钳到 `m`。
    """
    return tuple(
        min(delta * (num_stages - 1 - r) + 1, num_microbatches) for r in range(num_stages)
    )


def expand_launch_counts_oracle(num_stages: int, num_microbatches: int, launch):
    """把启动数向量铺成只有计算节点的计划。**照接口文档第 14 节那张表独立写**，不调展开器。

    对 stage `r`，令 `N = launch[r]`、`w = N - 1`：预热 `F(0..w-1)`；稳态重复 `m - w` 次，
    第 k 次是 `F(w+k)` 然后 `BW(k)`；收尾 `BW(m-w .. m-1)`。
    """
    from flexsched.graph import Plan

    stages = []
    for r in range(num_stages):
        warmup = launch[r] - 1
        seq = [Node(op=OpType.F, stage=r, mb=mb, layer_group=r) for mb in range(warmup)]
        for k in range(num_microbatches - warmup):
            seq.append(Node(op=OpType.F, stage=r, mb=warmup + k, layer_group=r))
            seq.append(Node(op=OpType.BW, stage=r, mb=k, layer_group=r))
        seq.extend(
            Node(op=OpType.BW, stage=r, mb=mb, layer_group=r)
            for mb in range(num_microbatches - warmup, num_microbatches)
        )
        stages.append(seq)
    return Plan(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        num_layer_groups=num_stages,
        produced_by="oracle_delta_plan(S=%d,m=%d,launch=%s)" % (num_stages, num_microbatches, tuple(launch)),
        stages=stages,
    )


def canonical_delta_plan(num_stages: int, num_microbatches: int, delta: int):
    """δ 参数化的合法计划（只有计算节点）。`m` 不够大就**直接报错**，不悄悄降级。"""
    need = min_microbatches_for_delta(num_stages, delta)
    if num_microbatches < need:
        raise ValueError(
            "网格不合法：S=%d、δ=%d 要求 m >= δ(S-1)+1 = %d，拿到 m=%d。"
            "继续下去钳位会把 δ 悄悄改掉，扫了等于没扫（技术方案 12.7 第 1 条）。"
            % (num_stages, delta, need, num_microbatches)
        )
    return expand_launch_counts_oracle(
        num_stages, num_microbatches, launch_counts_for_delta(num_stages, num_microbatches, delta)
    )


def derive_launch_counts_from_plan(plan) -> tuple:
    """**从产出物反推**每个 stage 的启动数，不看任何人传进去的向量（决策表 4.18a）。

    按展开规则，一个 stage 的序列是「预热 w 个 F」+「稳态 (F, BW) 交替」+「收尾全是 BW」，
    所以**第一个 `BW` 之前的 `F` 个数恰好等于 `N`**（预热 w 个，再加稳态第一次那个 F）。
    边界对得上：最后一段 `N=1`，序列是 `F0 BW0 F1 BW1 …`，第一个 BW 之前只有 1 个 F。
    """
    out = []
    for seq in plan.stages:
        count = 0
        for node in seq:
            if node.op is OpType.BW:
                break
            if node.op is OpType.F:
                count += 1
        out.append(count)
    return tuple(out)


def derive_deltas_from_plan(plan) -> tuple:
    """从产出物反推相邻两级的 δ：`launch[r] - launch[r+1]`。"""
    launch = derive_launch_counts_from_plan(plan)
    return tuple(launch[r] - launch[r + 1] for r in range(len(launch) - 1))


def oracle_inflight_peak(plan) -> tuple:
    """每个 stage 的**在飞激活峰值**（第 9 条性质，技术方案 12.4）。**独立推法**。

    推法只用一句话的物理：一个 `F` 把它那份激活存下来，对应的 `BW` 把它消掉。所以在
    stage r 的列表上走一遍，`F` 加一、`BW` 减一，过程中的最大值就是峰值。

    合法的 1F1B / δ 计划上，这个值应当**恰好等于该 stage 的启动数 `launch[r]`**：预热段把
    `w = N-1` 份激活堆起来，稳态段第一个 `F` 让它到 `N`，之后每次 `F`/`BW` 成对、不再升高。
    这条等式是本函数的交叉检查，写成了测试。
    """
    out = []
    for seq in plan.stages:
        live = 0
        peak = 0
        for node in seq:
            if node.op is OpType.F:
                live += 1
                if live > peak:
                    peak = live
            elif node.op is OpType.BW:
                live -= 1
        out.append(peak)
    return tuple(out)


def retired_deadlock_plan_now_legal():
    """那个**退役**的反例：会合点模型下它死锁，非阻塞模型下它**合法**。

    两个 stage 都从一个 `RECV` 开始，而对方的 `SEND` 排在自己那个 `RECV` 后面。会合点
    语义下这是经典的互等（旧套子里它叫 `p7_明显`）。**post 不阻塞之后它活了**：两个
    `RECV` 只是挂上去，两个 stage 各自往下走到真正的消费点，两边的 `SEND` 就都 post 出去
    了，环自己解开。

    它现在的用处是**正例**，而且是一个很尖的正例：

    * 新边（`SEND → 消费者`）在它上面**不报环** —— 对的，它能跑。
    * 旧边（`SEND → RECV 节点`）在它上面**报环** —— 那就是 12.3a 要搬家的理由：
      旧边凭空多了一条依赖，会把能跑的计划判红。

    所以这份计划同时钉住两件事：反例退役是对的，边搬家是必要的。
    """
    from flexsched.graph import Plan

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
    return Plan(
        num_stages=2,
        num_microbatches=1,
        num_layer_groups=2,
        produced_by="oracle_retired_deadlock_now_legal",
        stages=[stage0, stage1],
    )


def cycle_with_old_comm_edge(plan) -> bool:
    """按**旧**规则（通信边连到 `RECV` 节点）建图，问它报不报环。

    只在自检里用，用来证明 12.3a 那次边搬家是必要的：旧边会把能跑的计划判红。
    """
    nodes = [(s, k) for s, seq in enumerate(plan.stages) for k in range(len(seq))]
    succ = {n: [] for n in nodes}
    indeg = {n: 0 for n in nodes}

    def edge(a, b):
        succ[a].append(b)
        indeg[b] += 1

    pos = _positions(plan)
    for s, seq in enumerate(plan.stages):
        for k in range(1, len(seq)):
            edge((s, k - 1), (s, k))
        for k, node in enumerate(seq):
            if not node.op.is_computation():
                continue
            key = node.get_prev_key(plan.num_layer_groups)
            if key is not None and key in pos:
                edge(pos[key], (s, k))
    for _pid, slot in _pair_positions(plan).items():
        if len(slot["send"]) == 1 and len(slot["recv"]) == 1:
            edge(slot["send"][0], slot["recv"][0])  # 旧边：连到 RECV 节点本身
    ready = [n for n in nodes if indeg[n] == 0]
    done = 0
    while ready:
        cur = ready.pop()
        done += 1
        for nxt in succ[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    return done != len(nodes)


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


#: `RECV_*` 的 op → 消费它的计算节点的 op。按决策表 4.8，通信节点的 `layer_group` 取本
#: stage 侧，所以 `RECV_ACT(lg, mb)` 的消费者就是本 stage 的 `F(lg, mb)`。
CONSUMER_OP = {OpType.RECV_ACT: OpType.F, OpType.RECV_GRAD: OpType.BW}


def _consumer_index(seq, recv):
    """`recv` 在本 stage 列表 `seq` 里的消费者下标；找不到返回 `None`。

    「谁消费这个 `RECV`」只在这里定义一次。性质 4（搬了家的那条通信边）、性质 6（接收早于
    消费）、性质 8（消费者等传输）三处都调它——三处各写一份的话，它们就会各自漂。
    """
    want = CONSUMER_OP.get(recv.op)
    if want is None:
        return None
    for j, other in enumerate(seq):
        if other.op is want and other.layer_group == recv.layer_group and other.mb == recv.mb:
            return j
    return None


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
    # 通信那条边连到**消费那个 `RECV` 的计算节点**，不连到 `RECV` 节点本身。
    #
    # 出处：12.1 表格第 3 行 + 12.3a。`RECV_*` 是「post 一个 irecv」，**post 本身根本不需要
    # 对端先 send**，所以把 `SEND → RECV 节点` 当成调度依赖，会在**其实能跑**的计划上报成环。
    # 等待发生在消费点，所以边是 `SEND → 消费者`。
    #
    # 这条边搬完之后，通信造成的循环等待本身就是这里的环，于是**性质 7 并进性质 4**，
    # 原来那个会合点模拟整个删掉了（12.3a）。
    for pair_id, slot in _pair_positions(plan).items():
        if len(slot["send"]) != 1 or len(slot["recv"]) != 1:
            continue
        rs, rk = slot["recv"][0]
        consumer = _consumer_index(plan.stages[rs], plan.stages[rs][rk])
        if consumer is not None:
            add_edge(slot["send"][0], (rs, consumer))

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
    for i, seq in enumerate(plan.stages):
        for k, node in enumerate(seq):
            if node.op not in CONSUMER_OP:
                continue
            want = CONSUMER_OP[node.op]
            spot = _consumer_index(seq, node)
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


def oracle_batch_indices(nodes, start: int) -> list:
    """裁判自己那份**切批**判据：从 `start` 起，连续的一段通信节点就是一批。

    依据只有决策表 4.11 那一句：连续的一段通信节点被攒成一批用 `batch_isend_irecv`
    提交，批的切分由节点位置决定。所以一批在「下一个节点不再是通信节点」处结束——下一个
    计算节点要用这一批的结果，那之前必须全部完成。

    `start` 指到计算节点上时返回空列表（那里不起批）。

    ⚠️ **上面那条依据的出处已经作废，而这里引的是作废前的版本。**

    原文引的是 12.1 表格第 4 行「一段连续的通信节点**仍然**攒成一批用一次
    `batch_isend_irecv` post」。**技术方案那一行现在自己带着撤回标记**：
    「⚠️ 原文写「仍然攒成一批用一次 `batch_isend_irecv` post」，**这一句已作废**，看下面
    12.1a」（第一版技术方案 12.1 表格，撤回于 12.1a）。12.1a 的结论是**逐个 `isend`/`irecv`、
    不攒批**。

    **所以本函数那条依据没了，而它的结论要不要留，这里不替它下判断。**
    `design` 只做了这一处**出处更正**（把失效的引文换成技术方案现在的说法），**没有重推**
    这份判据或性质 8 第 4 条——那两样是按 4.14 **独立再推**出来的，而独立再推的价值在于
    推它的人没读过实现。`design` 读过实现，所以它来重推只会把两份独立推导塌成一份，
    交叉对账随之失去意义（决策表 4.14，以及"一条规矩的理由里藏着事实断言"那条 3.29）。

    **要重推的那两件**（留给读过条文、没读过实现的那一侧）：

    1. 本函数（「连续的一段通信节点就是一批」）在 12.1a 之后还有没有对象；
    2. 性质 8 第 4 条后半句「批内的若干收发**不**要求彼此串行」——它的理由
       （「一段连续的通信节点是一次 `batch_isend_irecv`，一个并发操作」）**已经不成立**。

    原来还有一个用它的地方——性质 7 那个会合点模拟——**按 12.3a 已经整个删掉**（死锁退化成
    依赖环，归性质 4 的成环检测）。于是本函数现在只有对账这一个用处；「裁判这边只有一份
    切批判据」改由 `test_oracle_crosscheck_flush` 里那条 `ast` 断言把守（只许有一处 `def`）。
    """
    out = []
    k = start
    while k < len(nodes) and nodes[k].op.is_communication():
        out.append(k)
        k += 1
    return out


def oracle_check_p8_times(plan, config: GraphConfig, check_duration: bool = True) -> list:
    """性质 8 时间自洽：`start_time` 不早于所有前驱的 `end_time`，跨 stage 还要加 `cost_comm`。

    口径是**技术方案 12.3c**（非阻塞模型下的计时后果）。六条，逐条标明是等式还是下界——
    这个区分本身也是 12.3c 定的：**通则管「时间轴上的先后」，不管「模型参数」和「结构」。**

    1. **每个节点都得有时间**，通信节点也要（`add_time` 排在插收发之后，一视同仁）。
    2. **计算节点时长 = 本 stage 的 `cost_f` / `cost_b`**，**等式**。
    3. **通信节点时长 = 0**，**等式**。`SEND_*` / `RECV_*` 是「post 一个 isend/irecv，
       非阻塞、立刻返回」（12.1 表格第 1、2 行），所以它在本 stage 的时间轴上不占时间。
       **不为 post 开销留字段也不留参数**：overlap-exp 实测的代价是「只要卡上有 NCCL
       kernel 就持续付的那笔」，不是「每次 post 的固定开销」，建模成节点时长形状就不对；
       那笔账归 PR 8 的「实测对预测」。
    4. **通信节点不早于它前面最近那个计算节点跑完**，**下界**。批是在那个点挂上的。
       批内的若干收发可以共用一个时间窗，所以**不**要求它们彼此串行（决策表 4.11：
       一段连续的通信节点是一次 `batch_isend_irecv`，一个并发操作）。
    5. **消费某个 `RECV` 的计算节点，不早于「配对的那个 `SEND` 的 `start` 加上该链路的
       `cost_comm`」**，**下界**。传输在发送方 post 之后才开始流逝，而消费者等的是 handle。
       **刻意不写成 `max(SEND.start, RECV.start) + cost_comm`**：rendezvous 协议下传输
       确实要两边都 post 才开始，但 **eager 协议下发送方可以先把数据推出去**，接收方只要
       在 `t_s + c` 之前 post，数据仍可能在 `t_s + c` 到。`max(...)` 那个版本对 eager
       协议**过强，会把一个物理上合法而且更快的实现判红**。裁判的断言必须是下界——
       **裁判不许禁止正确的行为**（12.3c）。
    6. **跨 stage 的前驱：`start >= 前驱.end + cost_comm`**，**下界**。这一条
       **在会合点模型和非阻塞模型下都成立**，所以 12.3c 把它留着当「**与模型无关的锚点**」：
       `SEND.start >= 前驱.end` 是同 stage 的程序序，加上第 5 条即得。

    为什么第 2、3 条必须是等式而不是下界：时长的「乐观方向」是**更短**，所以下界形式
    `时长 >= 0` 是句废话。单 stage 上没有跨 stage 的边去兜底，「所有时间一律填 0」这种
    实现**只有量时长才抓得住**（有测试 `test_duration_check_is_what_catches_all_zero_times`
    把守）。
    """
    bad = []
    pos = {}
    for s, seq in enumerate(plan.stages):
        for k, node in enumerate(seq):
            if node.op.is_computation():
                pos[node.key()] = (s, k, node)

    def _want_duration(stage, node):
        """这个节点该有多长（第 2、3 条，都是等式）。"""
        if node.op is OpType.F:
            return config.cost_f[stage]
        if node.op is OpType.BW:
            return config.cost_b[stage]
        return 0.0  # 第 3 条：post 不占时间（12.3c）

    send_by_pair = {}
    for s, seq in enumerate(plan.stages):
        for node in seq:
            if node.op.is_send():
                send_by_pair[node.comm_pair_id] = (s, node)

    for s, seq in enumerate(plan.stages):
        prev_compute = None  # 本 stage 上一个计算节点
        for node in seq:
            if node.start_time is None or node.end_time is None:
                bad.append(
                    "stage %d 上 %s 的时间没填（start=%r end=%r）"
                    % (s, _fmt(node), node.start_time, node.end_time)
                )
                if node.op.is_computation():
                    prev_compute = node
                continue
            if node.end_time < node.start_time - TIME_TOL:
                bad.append(
                    "stage %d 上 %s 的 end_time %r 早于 start_time %r"
                    % (s, _fmt(node), node.end_time, node.start_time)
                )
            want = _want_duration(s, node)
            if check_duration and want is not None:
                if abs((node.end_time - node.start_time) - want) > TIME_TOL:
                    which = (
                        "本 stage 的 cost"
                        if node.op.is_computation()
                        else "0（post 非阻塞、不占时间，见 12.3c 第 3 条）"
                    )
                    bad.append(
                        "stage %d 上 %s 的时长是 %r，应当是%s %r"
                        % (s, _fmt(node), node.end_time - node.start_time, which, want)
                    )
            # 通信节点：不早于它前面最近那个计算节点跑完（那一批是在那个点挂上的）。
            # 批内的若干收发可以共用一个时间窗，所以**不**要求它们彼此串行。
            if prev_compute is not None and prev_compute.end_time is not None:
                if node.start_time < prev_compute.end_time - TIME_TOL:
                    bad.append(
                        "stage %d 上 %s 的 start_time %r 早于它前面最近的计算节点 %s 的 "
                        "end_time %r" % (s, _fmt(node), node.start_time, _fmt(prev_compute), prev_compute.end_time)
                    )
            if node.op.is_computation():
                prev_compute = node

    # 第 5 条：消费者不早于「配对 SEND 的 start + 该链路的 cost_comm」（下界）。
    for s, seq in enumerate(plan.stages):
        for recv in seq:
            if recv.op not in CONSUMER_OP:
                continue
            spot = _consumer_index(seq, recv)
            if spot is None:
                continue  # 没有消费者，性质 6 会报，这里不重复报
            consumer = seq[spot]
            pair = send_by_pair.get(recv.comm_pair_id)
            if pair is None or consumer.start_time is None:
                continue  # 没配上，性质 5 会报
            ss, send = pair
            if send.start_time is None:
                continue
            link = min(ss, s)
            if not 0 <= link < len(config.cost_comm):
                continue
            earliest = send.start_time + config.cost_comm[link]
            if consumer.start_time < earliest - TIME_TOL:
                bad.append(
                    "stage %d 上 %s 的 start_time %r 早于它等的那次传输最早可能到的时刻 %r"
                    "（配对 SEND %s 在 stage %d 的 start_time %r，加链路 %d 的 cost_comm %r）"
                    % (
                        s,
                        _fmt(consumer),
                        consumer.start_time,
                        earliest,
                        _fmt(send),
                        ss,
                        send.start_time,
                        link,
                        config.cost_comm[link],
                    )
                )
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
#:
#: **没有 7。** 按 12.3a，非阻塞之后通信死锁退化成依赖环，性质 7（不死锁）整个并进
#: 性质 4（依赖可解）——只要那条通信边连到**消费者**而不是 `RECV` 节点。号留空不复用，
#: 这样回执和过去的卡里提到「性质 7」时还对得上。
#:
#: 第 9 条（在飞激活峰值，12.4）在下面单独定义，不进这张表：它要 `launch` 向量当期望值，
#: 签名和这里的 `(plan, config)` 对不上。
ORACLE_PROPERTIES = {
    1: ("位置一致", lambda plan, config: oracle_check_p1_stage_matches_index(plan)),
    2: ("完备且不重复", lambda plan, config: oracle_check_p2_complete_and_unique(plan)),
    3: ("局部次序", lambda plan, config: oracle_check_p3_local_order(plan)),
    4: ("依赖可解（含通信造成的循环等待）", lambda plan, config: oracle_check_p4_dependencies(plan)),
    5: ("收发配对", lambda plan, config: oracle_check_p5_comm_pairing(plan)),
    6: ("接收早于消费", lambda plan, config: oracle_check_p6_recv_before_consumer(plan)),
    8: ("时间自洽", lambda plan, config: oracle_check_p8_times(plan, config)),
}

#: 还在用的性质号，按顺序。到处别再写 `range(1, 8)`。
ORACLE_PROPERTY_IDS = (1, 2, 3, 4, 5, 6, 8)

#: 形状类性质（不含时间那条）。合法计划在这些上必须全干净。
SHAPE_PROPERTY_IDS = (1, 2, 3, 4, 5, 6)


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
    localize_any_op_at: tuple = ()

    def localize_candidates(self) -> tuple:
        """全部可接受的定位信息，报错消息对上任意一个就算过。

        `localize_any_op_at` 里的 `(stage, mb)` 表示「说出这个 stage 上这个微批的**任何
        一个**节点都算」。成环要它：按决策表 4.12 的新顺序，`add_time` 在插收发之后才跑，
        于是它看到的图里有通信节点，**卡住的往往就是通信节点**（`SEND_ACT` 在等对端那一
        批）。裁判不该规定必须点名环上的哪一个、更不该规定必须是计算节点——那等于照着某
        一份实现的输出去写断言。要求仍然是实的：说出的 stage 和微批必须真在环上，而且得
        带一个合法的 op 名，一句「有环」是过不了的。
        """
        out = [self.localize] + list(self.localize_alts)
        for where, mb in self.localize_any_op_at:
            for op in ("F", "BW", "SEND_ACT", "RECV_ACT", "SEND_GRAD", "RECV_GRAD"):
                out.append({"where": where, "mb": mb, "op": op})
        return tuple(out)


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
            # 环上的 (stage, 微批)；op 不限。新顺序下 `add_time` 看到的图里有通信节点，
            # 卡住的往往就是通信节点（`SEND_ACT` 在等对端那一批），裁判不该规定点名环上
            # 的哪一个、也不该规定必须是计算节点。
            localize_any_op_at=((0, 0), (0, 1), (1, 0), (1, 1)),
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
            # 环上的 (stage, 微批)；op 不限，理由同上一条。
            localize_any_op_at=((1, 2), (1, 1), (1, 0), (0, 0), (0, 1), (0, 2)),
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
            # 多插的是**一对**，点名哪一头都算。另外这条反例顺带也破了性质 6：那个多出来的
            # RECV_ACT 落在它名义上的消费者 F 之后（同 stage 的 F → BW 边上，“谁消费这个
            # 多余的 RECV_ACT”本身就是说不清的）。所以检查器把它报成「接收排在消费者之后」
            # 也是实话，不算说不清——这一条不是“只坏一处”的那种反例。
            localize_alts=({"where": 1, "mb": 0, "op": "RECV_ACT"},),
            broken="最后一个层组的 F → BW 是同 stage 的边，不该有通信节点。这里在 stage 1 上给它插了"
            "一对 comm_peer_stage 都指向自己的 SEND_ACT / RECV_ACT。（它同时也破了性质 6。）",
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
            checker="validate_comm",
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
            checker="validate_comm",
            localize={"where": 2, "mb": 5, "op": "RECV_ACT"},
            broken="stage 2 上只有 mb=5 的 RECV_ACT 和它的消费者 F(mb=5) 换了位置，别的都没动。",
            catches="抓住“抽查”或“只看第一个 RECV”的实现。",
            same_multiset_as=canonical_comm_plan(4, 8),
        )
    )

    # ---- 通信造成的循环等待（原性质 7，按 12.3a 并进性质 4）----
    #
    # 这两条反例在**非阻塞语义**下重推过。旧的那个「两个 stage 都从一个 RECV 开始、互等」
    # 已经**作废**：post 不阻塞，两个 RECV 只是挂上去，两个 stage 各自走到消费点时两边的
    # SEND 都已 post，环自己解开——**它描述的坏事在新模型里不再是坏事**。
    # 作废的那个留在 002/004 回执里有记录，不再放进套子，免得在正确实现上变红。
    #
    # 新的「明显坏」：stage 0 把**所有** SEND_ACT 挪到列表最末尾（在全部 BW 之后）。
    # 于是 stage 1 一个前向都做不了（激活永远不来），stage 0 也一个反向都做不了（梯度要
    # stage 1 先算）。这在非阻塞下是真环，而且一眼看得出。
    plan = canonical_comm_plan(2, 2)
    sends = [n for n in plan.stages[0] if n.op is OpType.SEND_ACT]
    plan.stages[0] = [n for n in plan.stages[0] if n.op is not OpType.SEND_ACT] + sends
    out.append(
        Mutant(
            name="p4_明显_非阻塞下stage0的所有SEND_ACT挪到列表末尾",
            prop=4,
            severity="明显坏",
            plan=plan,
            config=make_config(2, 2),
            checker="add_time_on_comm_plan",
            localize={"where": 0, "mb": 0, "op": "BW"},
            localize_any_op_at=((0, 0), (0, 1), (1, 0), (1, 1)),
            broken="stage 0 上所有 SEND_ACT 都排在全部 BW 之后。stage 1 要算 F 就得等激活，"
            "而激活要等 stage 0 把 BW 做完；stage 0 要算 BW 就得等 stage 1 回梯度。环。"
            "收发配对、收早于消费、F 在 BW 之前**全都还成立**，所以只查结构的 pass 5 放它过去。",
            catches="抓住“把通信那条依赖边连到 RECV 节点而不是连到消费者”的实现——那种实现在"
            "非阻塞下会既放过真环、又在能跑的计划上报假环（12.3a）。也抓住干脆不建通信边的实现。",
            still_clean=(1, 2, 3, 5, 6),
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
            name="p4_刚好_非阻塞下一个SEND_ACT挪到它后面那个RECV_GRAD之后",
            prop=4,
            severity="刚好坏一点",
            plan=Plan(
                num_stages=2,
                num_microbatches=2,
                num_layer_groups=2,
                produced_by="oracle_mutant_deadlock_subtle",
                stages=[stage0, stage1],
            ),
            config=make_config(2, 2),
            checker="add_time_on_comm_plan",
            localize={"where": 0, "mb": 1, "op": "BW"},
            localize_any_op_at=((0, 1), (1, 1), (0, 0), (1, 0)),
            broken="stage 0 做完 F(mb1) 之后没有马上发激活，而是先挂上 RECV_GRAD(mb1)、做 BW(mb1)，"
            "SEND_ACT(mb1) 排在它们后面。于是 stage 0 在 BW(mb1) 的消费点上等 mb1 的梯度，而 stage 1 "
            "要算 mb1 的梯度就得先收到 mb1 的激活——那个 SEND 被 stage 0 自己挡在 BW(mb1) 后面。"
            "一个节点换个位置，收发配对、收早于消费、F 在 BW 之前全都还成立。",
            catches="抓住“通信那条边连到 RECV 节点而不是连到消费者”的实现，以及干脆不建通信边的"
            "实现。**这份计划的计算节点部分（去掉收发）是无环的**（有自检把守），所以环完全来自"
            "收发节点的位置——只有把那条边连对了才看得见。"
            "（历史：这一条原来是“性质 7 / pass 5 死锁模拟”的反例。非阻塞之后 post 不再阻塞，"
            "死锁退化成依赖环，按 12.3a 并进性质 4，拦它的变成 `add_time`。我在非阻塞语义下重验过"
            "它**仍然**卡住：stage 0 停在 BW(mb1)、stage 1 停在 F(mb1)。）",
            still_clean=(1, 2, 3, 5, 6),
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
    """给一份计划算一套**正确**的时间，用来当性质 8 的底板。只有计算节点的和带收发的都行。

    这是裁判自己的那份离散事件模拟：按最长路径松弛到不动点。只在本文件内用于造“坏时间”
    反例，**也用来证明 `oracle_check_p8_times` 那几条要求是能被满足的**——加一条谁都
    满足不了的断言，比不加更糟。不是给被测代码用的参考实现：`impl-a` 的 `add_time`
    自己算自己的。

    模型按**技术方案 12.3c**（非阻塞）：通信节点**时长为 0**（post 立刻返回），链路代价
    **回到边上**——具体是「消费那个 `RECV` 的计算节点，不早于配对 `SEND` 的 `start` 加上
    `cost_comm`」。前驱有三种：同 stage 的上一个节点（程序序）、计算节点的数据前驱、
    以及上面那条传输约束。

    这只是**一个**满足 `oracle_check_p8_times` 的赋值，不是唯一的那个：第 4、5、6 条都是
    下界，实现算得更保守（更晚）照样绿。裁判不替实现选模型。
    """
    plan = copy.deepcopy(plan)
    pos = {}
    for s, seq in enumerate(plan.stages):
        for k, node in enumerate(seq):
            if node.op.is_computation():
                pos[node.key()] = (s, k)
    sends = {}
    for s, seq in enumerate(plan.stages):
        for k, node in enumerate(seq):
            if node.op.is_send():
                sends[node.comm_pair_id] = (s, k)
    total = sum(len(seq) for seq in plan.stages)
    for _ in range(total + 2):
        changed = False
        for s, seq in enumerate(plan.stages):
            for k, node in enumerate(seq):
                if node.op is OpType.F:
                    want = config.cost_f[s]
                elif node.op is OpType.BW:
                    want = config.cost_b[s]
                else:
                    want = 0.0  # 12.3c 第 3 条：post 不占时间
                start = 0.0
                if k > 0:
                    start = max(start, seq[k - 1].end_time or 0.0)
                if node.op.is_computation():
                    key = node.get_prev_key(plan.num_layer_groups)
                    if key is not None and key in pos:
                        ps, pk = pos[key]
                        pend = plan.stages[ps][pk].end_time
                        if pend is not None:
                            # 跨 stage 时加一个 cost_comm（第 6 条那个与模型无关的锚点）。
                            # 带收发节点的计划里这条也成立且不多算：通信节点时长为 0，
                            # 链路代价是靠下面那条传输约束进来的。
                            extra = config.cost_comm[min(ps, s)] if ps != s else 0.0
                            start = max(start, pend + extra)
                    # 第 5 条：消费某个 RECV 的计算节点，等「配对 SEND 的 start + cost_comm」。
                    for recv in seq[:k]:
                        if _consumer_index(seq, recv) != k:
                            continue
                        spot = sends.get(recv.comm_pair_id)
                        if spot is None:
                            continue
                        ss, sk = spot
                        send_start = plan.stages[ss][sk].start_time
                        if send_start is None or ss == s:
                            continue
                        start = max(start, send_start + config.cost_comm[min(ss, s)])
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

    # 下面两个冲着**新顺序**来：按决策表 4.12，`add_time` 排在 `insert_comm_nodes` 之后，
    # 所以通信节点跑完也必须带着时间，时长取那条链路的 `cost_comm`。
    comm_config = make_config(4, 4)
    comm_base = _naive_times(canonical_comm_plan(4, 4), comm_config)

    plan = copy.deepcopy(comm_base)
    for seq in plan.stages:
        for node in seq:
            if node.op.is_communication():
                node.start_time = None
                node.end_time = None
    out.append(
        (
            "p8_明显_通信节点的时间没填",
            "明显坏",
            plan,
            comm_config,
            "计算节点的时间都对，但所有通信节点的 start_time / end_time 还是 None。",
            "抓住“沿用旧顺序、只给计算节点算时间”的实现。旧顺序下 `add_time` 在插收发之前跑，"
            "通信节点那会儿还不存在；新顺序下它一视同仁地处理所有节点，留 None 就是漏算。",
        )
    )

    # 「通信节点时长取 0」在 12.3c 之后是**正确**行为，所以原来那条反例作废了，换成下面
    # 这两条：一条抓「还在按老模型给通信节点算 cost_comm 时长」，一条抓「消费者没等传输」。
    plan = copy.deepcopy(comm_base)
    hit = False
    for s, seq in enumerate(plan.stages):
        for node in seq:
            if node.op.is_communication() and node.comm_peer_stage is not None and not hit:
                node.end_time = node.start_time + comm_config.cost_comm[min(s, node.comm_peer_stage)]
                hit = True
    assert hit, "反例构造出错：没找到通信节点"
    out.append(
        (
            "p8_刚好_一个通信节点还按老模型占了cost_comm的时长",
            "刚好坏一点",
            plan,
            comm_config,
            "只有一个通信节点的时长是 cost_comm 而不是 0，别的节点一个没动。",
            "抓住“还按会合点模型算时间”的实现。12.1 说 post 非阻塞、立刻返回，所以通信节点在"
            "本 stage 的时间轴上不占时间；给它算一段时长等于把一个不存在的阻塞算进了墙钟，"
            "而墙钟预测偏了，PR 8 拿它和实测对账就对不上。",
        )
    )

    plan = copy.deepcopy(comm_base)
    hit = False
    for s, seq in enumerate(plan.stages):
        for recv in seq:
            if recv.op not in CONSUMER_OP or hit:
                continue
            spot = _consumer_index(seq, recv)
            if spot is None:
                continue
            consumer = seq[spot]
            # 把消费者提前到「配对 SEND 的 start」那一刻：省掉了整个传输时间。
            consumer.start_time = consumer.start_time - COST_COMM
            consumer.end_time = consumer.end_time - COST_COMM
            hit = True
    assert hit, "反例构造出错：没找到带消费者的 RECV"
    out.append(
        (
            "p8_刚好_消费者没等传输就开始算",
            "刚好坏一点",
            plan,
            comm_config,
            "只有一个消费 RECV 的计算节点被提前了正好一个 cost_comm，于是它比「配对 SEND 的 "
            "start 加链路耗时」还早。",
            "抓住“通信节点时长改成 0 之后、忘了把链路代价挪到消费者那条约束上”的实现——那正是"
            "12.3c 的第 3 条和第 5 条必须一起改的理由。只改第 3 条不改第 5 条，整条时间线会"
            "凭空少掉每一次传输，墙钟预测全面偏乐观。",
        )
    )
    return out


TIME_MUTANTS = build_time_mutants()
