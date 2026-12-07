# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""共用展开器：把"每级启动数"向量铺成只有 `F` 和 `BW` 的计划。

三个内置调度器各自只做一件事——算出启动数向量，剩下的铺节点、算微批号全由本模块做。
所以加一个调度器不用碰这里（见 `docs/接口.md` 第 13 节）。

向量的定义、三条规则和展开规则都在 `docs/接口.md` 第 13、14 节，那份是契约；本模块是它的
实现。两边不一致以文档为准，发现不一致写 question。

本模块只依赖标准库，也不碰通信节点：通信是 pass 4 的事。
"""

from __future__ import annotations

from collections.abc import Sequence

from .graph import GraphConfig, Node, OpType, Plan


def validate_launch_counts(config: GraphConfig, launch: Sequence[int]) -> tuple[int, ...]:
    """校验启动数向量，返回规范化成元组的那份。

    四条规则（`S = config.num_stages`，`m = config.num_microbatches`）：

    1. 长度等于 `S`。
    2. 最后一项等于 1——最后一段不预热。
    3. **非增**（允许相邻相等，**不要求严格递减**）。原因见 `docs/接口.md` 第 13 节：向量要在
       `m` 处截断，微批少、段数多时截断会合法地造出相等项。
    4. 每一项落在 `[1, m]`。

    不合法一律抛 `ValueError`，消息里带是第几项、值是多少。
    """
    counts = tuple(launch)
    num_stages = config.num_stages
    num_microbatches = config.num_microbatches

    if len(counts) != num_stages:
        raise ValueError(f"启动数向量的长度必须是 num_stages={num_stages}，拿到 {len(counts)}")

    for index, value in enumerate(counts):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"launch[{index}] 必须是 int，拿到 {value!r}（{type(value).__name__}）")
        if not 1 <= value <= num_microbatches:
            raise ValueError(
                f"launch[{index}]={value} 越界，必须落在 [1, num_microbatches={num_microbatches}]"
            )

    if counts[-1] != 1:
        raise ValueError(f"最后一段不预热，launch[{num_stages - 1}] 必须是 1，拿到 {counts[-1]}")

    for index in range(len(counts) - 1):
        if counts[index] < counts[index + 1]:
            raise ValueError(
                f"启动数向量必须非增，但 launch[{index}]={counts[index]} < "
                f"launch[{index + 1}]={counts[index + 1]}"
            )

    return counts


def expand_launch_counts(
    config: GraphConfig, launch: Sequence[int], produced_by: str
) -> Plan:
    """把启动数向量铺成只有计算节点的 `Plan`。

    对 stage r，令 `N = launch[r]`、`w = N - 1`，按三段铺（`m = num_microbatches`）：

    ======  ====================================================================
    段       内容
    ======  ====================================================================
    预热     ``F(0), F(1), …, F(w-1)``，共 w 个
    稳态     重复 ``m - w`` 次，第 k 次（k 从 0 起）是 ``F(w + k)``，然后 ``BW(k)``
    收尾     ``BW(m - w), …, BW(m - 1)``，共 w 个
    ======  ====================================================================

    于是每个 stage 的 `F` 恰好 m 个、`BW` 恰好 m 个，且 `F(j)` 一定排在 `BW(j)` 之前。

    第一版非交错，所以 `layer_group = stage`、`num_layer_groups = num_stages`。

    `produced_by` 原样写进 `Plan`，不做解析。本函数只写 `op` / `stage` / `mb` /
    `layer_group` 四个字段，其余六个留给 pass。
    """
    counts = validate_launch_counts(config, launch)
    num_microbatches = config.num_microbatches

    stages: list[list[Node]] = []
    for stage, count in enumerate(counts):
        warmup = count - 1
        nodes: list[Node] = []
        for mb in range(warmup):
            nodes.append(_computation(OpType.F, stage, mb))
        for step in range(num_microbatches - warmup):
            nodes.append(_computation(OpType.F, stage, warmup + step))
            nodes.append(_computation(OpType.BW, stage, step))
        for mb in range(num_microbatches - warmup, num_microbatches):
            nodes.append(_computation(OpType.BW, stage, mb))
        stages.append(nodes)

    return Plan(
        num_stages=config.num_stages,
        num_microbatches=num_microbatches,
        num_layer_groups=config.num_stages,
        produced_by=produced_by,
        stages=stages,
    )


def _computation(op: OpType, stage: int, mb: int) -> Node:
    """一个计算节点。非交错，所以 `layer_group` 就是 `stage`。"""
    return Node(op=op, stage=stage, mb=mb, layer_group=stage)
