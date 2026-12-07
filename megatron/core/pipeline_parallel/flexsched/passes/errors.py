# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""五个 pass 抛出的异常，外加所有报错信息共用的两个定位串函数。

分两类，**类型本身就带信息**：

* `PlanValidationError`（`ValueError` 的子类）：静态检查发现计划本身写错了。
  `pre_validate`、`add_peer_stage`、`insert_comm_nodes` 用它。
* `DependencyCycleError`（`RuntimeError` 的子类）：模拟推进
  时走不动了。`add_time` 和 `validate_comm` 用它们。

为什么静态错用 `ValueError`、模拟走不动用 `RuntimeError`：本包已落地的
`graph.py` / `plan_io.py` 对"输入写错了"一律抛 `ValueError`，这里跟着它；而
"扫不动""配不上"不是某一个参数写错，是整张图的性质，`RuntimeError` 更准。

**报错信息必须说出是哪个节点。** 这是任务卡的硬要求（"不要只说计划不合法"），
所以定位串集中在这里写一次，每个 pass 都调它，格式统一：

    stage 1 第 3 个节点（op=BW, mb=0, layer_group=1, node.stage=1）

`node.stage` 也打出来，是因为 `pre_validate` 要拦的第一条恰好就是"节点的 stage 字段和它
所在的 `plan.stages` 下标不一致"，那时两个数不一样，信息里都要有。
"""

from __future__ import annotations

from ..graph import Node, NodeKey


class PlanValidationError(ValueError):
    """计划的静态检查没过：漏做、重复、次序错、越界、依赖写错。"""


class MissingDependencyError(PlanValidationError):
    """某个节点的前驱（`Node.get_prev_key` 给出的那个 key）在计划里找不到。

    单独立一个类型，是因为这是"依赖写错"的主要捕获点，测试和回执都要点到它。
    """


class DependencyCycleError(RuntimeError):
    """`add_time` 的离散事件模拟扫不动了：依赖有环，或者有节点不可达。"""


class CommDeadlockError(RuntimeError):
    """通信死锁。**非阻塞模型下本包不再抛它**（技术方案 12.3、12.3a）。

    非阻塞之后 post 永不阻塞，循环等待只可能出现在消费点，而消费点之间的先后就是依赖
    图 —— 于是通信死锁**并进依赖环**，由 `add_time` 抛 `DependencyCycleError`。原来
    `validate_comm` 那段会合点模拟和 `add_time` 里按根因分类那一段都删掉了。

    **留着这个类型只是为了不悄悄拆掉别的角色可能 import 的公开符号**；要不要删，监工裁
    （已在卡 004 的回执里报）。它当初没有写错：阻塞语义下它是真实存在的一类失败，而且
    正是它把"δ≥3 死锁"照出来，那个发现才换来决策表 1.4a。
    """


def locate(stage: int, index: int, node: Node) -> str:
    """一个节点的定位串。所有 pass 的报错信息都用它，格式统一。

    `stage` 是它所在的 `plan.stages` 的下标，`index` 是它在那一串里的位置，两个都
    从 0 数。`node.stage` 单独打出来，便于看出"字段写错"这一类问题。
    """
    return (
        f"stage {stage} 第 {index} 个节点"
        f"（op={node.op.name}, mb={node.mb}, layer_group={node.layer_group}, "
        f"node.stage={node.stage}）"
    )


def fmt_key(key: NodeKey) -> str:
    """`NodeKey` 的可读写法：``NodeKey(op=F, layer_group=0, mb=3)``。

    不用 dataclass 自带的 repr，因为它会把枚举打成 ``<OpType.F: 1>``，序号对读报错
    的人没有意义，而且序号会随枚举声明顺序变化。这里只打名字。
    """
    return f"NodeKey(op={key.op.name}, layer_group={key.layer_group}, mb={key.mb})"
