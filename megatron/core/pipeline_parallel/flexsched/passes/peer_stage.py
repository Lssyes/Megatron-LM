# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""`add_peer_stage` —— 填 `recv_peer_stage` 和 `send_peer_stage`。

做法：用 `Node.get_prev_key()` 建一张 `NodeKey → Node` 的**全局**索引（跨 stage），
再给每个计算节点填两个字段：

* `recv_peer_stage`：我的输入从哪个 stage 来。前驱在别的 stage 就填那个 stage 号；
  前驱在同一个 stage（例如最后一个层组的 `BW`，前驱是同组的 `F`）填 `None`；没有
  前驱（第一个层组的 `F`）也填 `None`。
* `send_peer_stage`：我的输出发给哪个 stage。它是**反过来推**的：谁把我当前驱、
  而且在别的 stage。没有后继（第 0 个层组的 `BW`）填 `None`。

**依赖规则只有 `get_prev_key` 一份**（`docs/接口.md` 第 5 节），所以后继不是另写一
套规则算出来的，而是把前驱关系**求逆**得到的。这样将来加交错或 V 形，改的只有
`get_prev_key`，这个 pass 一行都不用动。

前驱关系在一条链上是单射，求逆后每个节点至多一个后继：

    BW(0) → BW(1) → … → BW(n-1) → F(n-1) → … → F(1) → F(0) → None

（箭头是"前驱是"。）所以 `send_peer_stage` 是个单值字段而不是列表。万一逆像里出现
两个节点，说明有重复节点，这里会报错而不是悄悄挑一个。

**前驱找不到就报 `MissingDependencyError`，并打印缺的是哪个 `NodeKey`。** 这是
"依赖写错"的主要捕获点。
"""

from __future__ import annotations

from ..graph import Plan
from .errors import MissingDependencyError, PlanValidationError, fmt_key, locate


def add_peer_stage(plan: Plan) -> Plan:
    """给每个计算节点填 `recv_peer_stage` / `send_peer_stage`，返回同一个 `plan`。

    前驱找不到抛 `MissingDependencyError`；输入里有通信节点或有重复节点抛
    `PlanValidationError`。
    """
    index = _build_index(plan)
    prev_of, succ_of = _link(plan, index)

    for stage, nodes in enumerate(plan.stages):
        for index_in_stage, node in enumerate(nodes):
            key = node.key()
            prev_key = prev_of[key]
            node.recv_peer_stage = _other_stage(index, prev_key, stage)

            successors = succ_of.get(key, [])
            if len(successors) > 1:
                where = "、".join(
                    locate(index[k][0], index[k][1], index[k][2]) for k in successors
                )
                raise PlanValidationError(
                    f"add_peer_stage：{locate(stage, index_in_stage, node)} 有 "
                    f"{len(successors)} 个后继（{where}），但 get_prev_key 的逆像最多"
                    f"只能有一个。send_peer_stage 是单值字段，没法填"
                )
            node.send_peer_stage = _other_stage(
                index, successors[0] if successors else None, stage
            )
    return plan


def _build_index(plan: Plan):
    """`NodeKey → (stage, 在该 stage 列表里的位置, Node)`，跨 stage 的全局索引。"""
    index = {}
    for stage, nodes in enumerate(plan.stages):
        for index_in_stage, node in enumerate(nodes):
            where = locate(stage, index_in_stage, node)
            if not node.op.is_computation():
                raise PlanValidationError(
                    f"add_peer_stage：{where} 是通信节点。这个 pass 只能在插收发节点"
                    f"（`insert_comm_nodes`）之前跑，输入里只能有计算节点"
                )
            key = node.key()
            if key in index:
                first = index[key]
                raise PlanValidationError(
                    f"add_peer_stage：{fmt_key(key)} 出现了两次"
                    f"（{locate(first[0], first[1], first[2])} 和 {where}），"
                    f"没法建全局索引。先过 `pre_validate`"
                )
            index[key] = (stage, index_in_stage, node)
    return index


def _link(plan: Plan, index):
    """算出前驱表和它的逆（后继表）。前驱找不到就报错。"""
    prev_of = {}
    succ_of = {}
    for stage, nodes in enumerate(plan.stages):
        for index_in_stage, node in enumerate(nodes):
            prev_key = node.get_prev_key(plan.num_layer_groups)
            if prev_key is not None and prev_key not in index:
                raise MissingDependencyError(
                    f"add_peer_stage：{locate(stage, index_in_stage, node)} 的前驱 "
                    f"{fmt_key(prev_key)} 在计划里找不到（依赖写错）。前驱由 "
                    f"Node.get_prev_key(n_layer_groups={plan.num_layer_groups}) 给出"
                )
            prev_of[node.key()] = prev_key
            if prev_key is not None:
                succ_of.setdefault(prev_key, []).append(node.key())
    return prev_of, succ_of


def _other_stage(index, key, stage):
    """`key` 那个节点在别的 stage 就返回它的 stage 号，否则返回 `None`。

    `key is None`（没有前驱 / 没有后继）也返回 `None`。
    """
    if key is None:
        return None
    peer_stage = index[key][0]
    return None if peer_stage == stage else peer_stage
