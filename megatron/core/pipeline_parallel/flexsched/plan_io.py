# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""调度计划的 jsonl 落盘格式：写出去、读回来。

格式（一行一个 JSON 对象）：

* **第 1 行是 header**：``num_stages`` / ``num_microbatches`` / ``num_layer_groups``
  / ``produced_by``，不多不少。
* 之后**一行一个节点**，字段顺序固定（见 `NODE_FIELDS`），``None`` 的字段照样写出来。
* 枚举写成它的**名字字符串**（``"F"`` / ``"SEND_ACT"``），不是序号。

为什么字段顺序固定、``None`` 也照写：这样两份计划能直接 ``diff``，人眼也好读。为什么
不写序号：序号会随枚举声明顺序变化而变，名字不会。

读回来的 `Plan` 和写出去的那份相等（有 round-trip 测试把守）。节点按它自己的
``stage`` 归到 ``plan.stages[stage]`` 里，组内顺序就是文件里的先后顺序。

出错一律抛 ``ValueError``，消息里带**行号**（从 1 数，header 是第 1 行）。
"""

from __future__ import annotations

import json
import os
from typing import Any

from .graph import Node, OpType, Plan

#: header 的字段，顺序固定。
HEADER_FIELDS = ("num_stages", "num_microbatches", "num_layer_groups", "produced_by")

#: 节点的字段，顺序固定，必须和 `graph.Node` 的声明顺序一致（有测试把守）。
NODE_FIELDS = (
    "op",
    "stage",
    "mb",
    "layer_group",
    "recv_peer_stage",
    "send_peer_stage",
    "comm_peer_stage",
    "comm_pair_id",
    "start_time",
    "end_time",
)


def node_to_dict(node: Node) -> dict[str, Any]:
    """一个节点 -> 可直接 ``json.dumps`` 的 dict，字段顺序固定。"""
    out: dict[str, Any] = {}
    for name in NODE_FIELDS:
        value = getattr(node, name)
        out[name] = value.name if isinstance(value, OpType) else value
    return out


def plan_to_jsonl(plan: Plan) -> str:
    """一份 `Plan` -> jsonl 文本（末尾带换行）。"""
    header = {name: getattr(plan, name) for name in HEADER_FIELDS}
    lines = [json.dumps(header, ensure_ascii=False)]
    for stage_nodes in plan.stages:
        for node in stage_nodes:
            lines.append(json.dumps(node_to_dict(node), ensure_ascii=False))
    return "\n".join(lines) + "\n"


def plan_from_jsonl(text: str) -> Plan:
    """jsonl 文本 -> `Plan`。空白行跳过；其余不合格式一律报错。"""
    rows = [(no, line) for no, line in enumerate(text.splitlines(), start=1) if line.strip()]
    if not rows:
        raise ValueError("计划是空的：第 1 行应当是 header")

    header_lineno, header_line = rows[0]
    header = _loads_object(header_line, header_lineno)
    _check_keys(header, HEADER_FIELDS, header_lineno, "header")

    num_stages = header["num_stages"]
    if not isinstance(num_stages, int) or num_stages < 1:
        raise ValueError(f"第 {header_lineno} 行 num_stages 必须是 >= 1 的整数，拿到 {num_stages!r}")

    stages: list[list[Node]] = [[] for _ in range(num_stages)]
    for lineno, line in rows[1:]:
        node = _node_from_dict(_loads_object(line, lineno), lineno)
        if not 0 <= node.stage < num_stages:
            raise ValueError(
                f"第 {lineno} 行 stage={node.stage} 越界，header 里 num_stages={num_stages}"
            )
        stages[node.stage].append(node)

    return Plan(
        num_stages=num_stages,
        num_microbatches=header["num_microbatches"],
        num_layer_groups=header["num_layer_groups"],
        produced_by=header["produced_by"],
        stages=stages,
    )


def write_plan(plan: Plan, path: str | os.PathLike) -> None:
    """把一份 `Plan` 写成 jsonl 文件（UTF-8）。"""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(plan_to_jsonl(plan))


def read_plan(path: str | os.PathLike) -> Plan:
    """从 jsonl 文件读回一份 `Plan`。"""
    with open(path, encoding="utf-8") as handle:
        return plan_from_jsonl(handle.read())


def _loads_object(line: str, lineno: int) -> dict[str, Any]:
    """解析一行，必须是 JSON 对象。"""
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"第 {lineno} 行不是合法的 JSON：{exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"第 {lineno} 行应当是一个 JSON 对象，拿到 {type(raw).__name__}")
    return raw


def _check_keys(raw: dict[str, Any], wanted: tuple[str, ...], lineno: int, what: str) -> None:
    """字段必须不多不少，便于一眼看出手写的计划哪里写错了。"""
    missing = [name for name in wanted if name not in raw]
    if missing:
        raise ValueError(f"第 {lineno} 行 {what} 缺字段：{missing}")
    unknown = [name for name in raw if name not in wanted]
    if unknown:
        raise ValueError(f"第 {lineno} 行 {what} 有不认识的字段：{unknown}")


def _node_from_dict(raw: dict[str, Any], lineno: int) -> Node:
    """一行 JSON 对象 -> 一个 `Node`。"""
    _check_keys(raw, NODE_FIELDS, lineno, "节点")
    op_name = raw["op"]
    try:
        op = OpType[op_name]
    except (KeyError, TypeError):
        names = [member.name for member in OpType]
        raise ValueError(
            f"第 {lineno} 行 op={op_name!r} 不是 OpType 的名字，应当是 {names} 之一"
        ) from None
    rest = {name: raw[name] for name in NODE_FIELDS if name != "op"}
    return Node(op=op, **rest)
