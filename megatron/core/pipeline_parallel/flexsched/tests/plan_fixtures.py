# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""测试用的手写计划。**不依赖调度器**（那是 impl-b 的 PR 4，现在还没有）。

文件名故意不叫 `test_*.py`，这样 unittest 的 discover 和 pytest 都不会把它当测试
收集，但同目录的测试能 `import plan_fixtures` 拿到它（两种跑法都会把测试目录放进
`sys.path`）。

这里只手写**1F1B 形状**的计算节点，口径照 `共用事实.md` 第 3 节：记 S 为 stage 数，
stage i（1-indexed）预热期启动的前向微批数 `N_i` 满足 `δ_i = N_i − N_{i+1} = 1`、
`N_S = 1`，于是 `N_i = S − i + 1`；换成 0-indexed 的 stage s 就是 `S − s`。对照上游
Megatron 的非交错 1F1B：`num_warmup_microbatches = pp_size − pp_rank − 1`，那是
"进入 1F1B 稳态循环之前的前向数"，比 `N` 少 1，两者一致。

第一版非交错，所以 `layer_group == stage`、`num_layer_groups == num_stages`
（`docs/接口.md` 第 4 节）。
"""

from __future__ import annotations

from flexsched.graph import GraphConfig, Node, OpType, Plan


def one_f_one_b_order(num_stages: int, num_microbatches: int, stage: int):
    """stage `stage` 上 1F1B 的计算节点次序，元素是 `(OpType, mb)`。

    预热 `w = min(S − stage, M)` 个前向，然后 1F1B 稳态（一个反向配一个前向），
    最后把剩下的反向排空。
    """
    warmup = min(num_stages - stage, num_microbatches)
    order = [(OpType.F, mb) for mb in range(warmup)]
    for mb in range(warmup, num_microbatches):
        order.append((OpType.BW, mb - warmup))
        order.append((OpType.F, mb))
    for mb in range(num_microbatches - warmup, num_microbatches):
        order.append((OpType.BW, mb))
    return order


def one_f_one_b_plan(num_stages: int, num_microbatches: int) -> Plan:
    """一份只有计算节点的 1F1B 计划，六个 pass 字段全是 `None`。"""
    stages = []
    for stage in range(num_stages):
        stages.append(
            [
                Node(op=op, stage=stage, mb=mb, layer_group=stage)
                for op, mb in one_f_one_b_order(num_stages, num_microbatches, stage)
            ]
        )
    return Plan(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        num_layer_groups=num_stages,
        produced_by=f"手写 1F1B(num_stages={num_stages}, num_microbatches={num_microbatches})",
        stages=stages,
    )


def config_for(plan: Plan, cost_f=1.0, cost_b=2.0, cost_comm=0.5) -> GraphConfig:
    """和 `plan` 同一副规模的 `GraphConfig`；三个代价都按标量铺成元组。"""
    return GraphConfig(
        num_stages=plan.num_stages,
        num_microbatches=plan.num_microbatches,
        cost_f=tuple([float(cost_f)] * plan.num_stages),
        cost_b=tuple([float(cost_b)] * plan.num_stages),
        cost_comm=tuple([float(cost_comm)] * (plan.num_stages - 1)),
        num_layer_groups=plan.num_layer_groups,
    )


def find(plan: Plan, stage: int, op: OpType, mb: int) -> Node:
    """在 `plan.stages[stage]` 里找 `(op, mb)` 那个节点，找不到就断言失败。"""
    for node in plan.stages[stage]:
        if node.op is op and node.mb == mb:
            return node
    raise AssertionError(f"stage {stage} 上没有 op={op.name}, mb={mb} 的节点")


def index_of(plan: Plan, stage: int, node: Node) -> int:
    """`node` 在 `plan.stages[stage]` 里的位置（按对象身份找）。"""
    for index, candidate in enumerate(plan.stages[stage]):
        if candidate is node:
            return index
    raise AssertionError(f"stage {stage} 上没有这个节点：{node}")


def ops_of(plan: Plan, stage: int):
    """`plan.stages[stage]` 的 `(op 名字, mb)` 列表，断言次序时好读。"""
    return [(node.op.name, node.mb) for node in plan.stages[stage]]


def cycle_plan() -> Plan:
    """一份有依赖环、但 pass 1 和 pass 2 都查不出来的计划（给 pass 3 当反例）。

    两个 stage、两个微批。stage 0 的次序是 F(mb0) BW(mb0) F(mb1) BW(mb1)，stage 1 的
    次序是 F(mb1) F(mb0) BW(mb0) BW(mb1)。于是：

    * stage 0 卡在 BW(0, mb0)：它等 stage 1 的 BW(1, mb0)；
    * stage 1 卡在 F(1, mb1)：它等 stage 0 的 F(0, mb1)，而那个排在 BW(0, mb0) 后面。

    两边互等 —— 环。pass 1 查不出来（每个 (layer_group, mb) 的 F、BW 各恰好一次，而且
    每个 stage 内 F 都在 BW 之前），pass 2 也查不出来（所有前驱都在）。

    注意 stage 0 的次序是关键：换成常规 1F1B 的 F(mb0) F(mb1) BW(mb0) BW(mb1)，
    F(0, mb1) 一早就算完了，没有环 —— 那份计划会走到 pass 5 被判通信死锁，不是 pass 3。
    """
    stages = [
        [
            Node(op=OpType.F, stage=0, mb=0, layer_group=0),
            Node(op=OpType.BW, stage=0, mb=0, layer_group=0),
            Node(op=OpType.F, stage=0, mb=1, layer_group=0),
            Node(op=OpType.BW, stage=0, mb=1, layer_group=0),
        ],
        [
            Node(op=OpType.F, stage=1, mb=1, layer_group=1),
            Node(op=OpType.F, stage=1, mb=0, layer_group=1),
            Node(op=OpType.BW, stage=1, mb=0, layer_group=1),
            Node(op=OpType.BW, stage=1, mb=1, layer_group=1),
        ],
    ]
    return Plan(
        num_stages=2,
        num_microbatches=2,
        num_layer_groups=2,
        produced_by="手造的依赖环",
        stages=stages,
    )


def comm_node(
    op: OpType, stage: int, mb: int, layer_group: int, comm_peer_stage: int, comm_pair_id: int
) -> Node:
    """手搭一个通信节点，用于直接喂给 pass 5（绕过 pass 4，单独测死锁检查）。"""
    return Node(
        op=op,
        stage=stage,
        mb=mb,
        layer_group=layer_group,
        comm_peer_stage=comm_peer_stage,
        comm_pair_id=comm_pair_id,
    )
