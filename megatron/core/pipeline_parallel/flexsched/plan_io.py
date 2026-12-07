# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""调度计划的 jsonl 落盘格式：写出去、读回来。

格式（一行一个 JSON 对象）：

* **第 1 行是 header**：见 `HEADER_FIELDS`。认不出来的字段一律报错；`HEADER_REQUIRED_FIELDS`
  里的一个都不许少，`HEADER_OPTIONAL_FIELDS` 里的可以不写（见下）。
* 之后**一行一个节点**，字段顺序固定（见 `NODE_FIELDS`），``None`` 的字段照样写出来。
* 枚举写成它的**名字字符串**（``"F"`` / ``"SEND_ACT"``），不是序号。

为什么字段顺序固定、``None`` 也照写：这样两份计划能直接 ``diff``，人眼也好读。为什么
不写序号：序号会随枚举声明顺序变化而变，名字不会。

读回来的 `Plan` 和写出去的那份相等（有 round-trip 测试把守）。节点按它自己的
``stage`` 归到 ``plan.stages[stage]`` 里，组内顺序就是文件里的先后顺序。

出错一律抛 ``ValueError``，消息里带**行号**（从 1 数，header 是第 1 行）。

**``max_in_flight_activations``：整行不写和写了个不合法的值，看着像，后果相反。**

这个字段是这份计划**自己声明的在飞激活数上限**（技术方案 12.4；`graph.Plan` 的 docstring 是
它的权威说明）。它是一条**安全性声明**——声明了就强制。所以**落盘格式把它丢掉的后果，正是它
存在的理由反过来**："声明了上限"悄悄变成"没声明上限"，于是检查不拦（决策表 3.11）。
`manual_plan` 整份计划就是从 jsonl 读进来的，首当其冲。

于是读取器把下面三种情形分开。**写在这里是因为前两种和第三种看上去几乎一样**：

==================  ==============================================================
header 里的样子      读取器怎么做
==================  ==============================================================
**没有这个键**       取 ``None``，意思是这份计划**不声明上限**；老计划文件照读
**键在，值 null**    取 ``None``，同上。`plan_to_jsonl` 写出来的就是这一种
**键在，值不合法**   **报错**，不许静默退回 ``None``
==================  ==============================================================

* **"没有这个键"为什么合法**：这个字段进格式**之前**写出来的计划文件就是这样，要能照读；而
  "不声明上限"本身就是它的一个合法取值（`graph.Plan` 里它的默认值正是 ``None``）。
* **"值不合法"为什么必须报错**：静默退回 ``None`` 等于把用户**写坏了的一条安全性声明**悄悄
  改读成"他没声明"。不合法指不是 ``>= 1`` 的整数：``0`` / ``-1`` / ``"4"`` / ``4.0`` /
  ``true`` / ``[]`` 之类。
* **``true`` 为什么也算不合法**：Python 里 ``bool`` 是 ``int`` 的子类，``json.loads`` 把
  ``true`` 读成 ``True``，不单独挡掉就会变成上限 1——一个用户根本没写的数。

**和决策表 3.11 第 3 条（"认识的字段缺失要报错"）的关系**：3.11 要防的是**丢掉一条已经做出
的声明**。键不存在时没有任何声明被丢掉，所以这里的 ``None`` 是**格式写明的取值**，不是读取器
悄悄补的默认。``num_stages`` 这类字段没有这种取值，缺了就是文件坏了——所以它们在
`HEADER_REQUIRED_FIELDS` 里，缺了照旧报错。
"""

from __future__ import annotations

import json
import os
from typing import Any

from .graph import Node, OpType, Plan, is_usable_int, is_usable_number

#: header 里**一个都不许少**的字段，顺序固定。缺了就是文件坏了。
HEADER_REQUIRED_FIELDS = ("num_stages", "num_microbatches", "num_layer_groups", "produced_by")

#: header 里**可以整行不写**的字段：不写的意思是"这份计划不声明它"，读成 `graph.Plan` 的
#: 默认值。见模块 docstring——"不写"和"写了个不合法的值"后果相反。
HEADER_OPTIONAL_FIELDS = ("max_in_flight_activations",)

#: header 认得的全部字段，顺序固定，必须覆盖 `graph.Plan` 除 ``stages`` 外的全部字段
#: （有**闭合式**测试把守：`Plan` 一加字段这里不跟上就红）。写出去时一个不少，照这个顺序。
HEADER_FIELDS = HEADER_REQUIRED_FIELDS + HEADER_OPTIONAL_FIELDS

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

#: 每个节点字段收什么：``(要整数还是实数, 能不能是 null)``。``op`` 单独处理（它是枚举名）。
#:
#: **这里只管类型，不管取值范围。** 范围是按字段定的，而且已经各有归属：``stage`` 的上界在
#: `plan_from_jsonl` 里按 header 的 ``num_stages`` 查，别的交给 pass 链
#: （`passes/pre_validate.py` 等）。这一卡补的是"`true` 被当成整数"那个洞，所以不顺手往格式层
#: 加新的范围约束——那会把 pass 链已经在管的事变成两处定义，而且可能把 pass 写的某个合法取值
#: 挡在外面。
_NODE_FIELD_RULES = {
    "stage": (int, False),
    "mb": (int, False),
    "layer_group": (int, False),
    "recv_peer_stage": (int, True),
    "send_peer_stage": (int, True),
    "comm_peer_stage": (int, True),
    "comm_pair_id": (int, True),
    # 时间是实数，但 JSON 里 ``1`` 读出来是 ``int``，那也该收。
    "start_time": (float, True),
    "end_time": (float, True),
}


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
    """jsonl 文本 -> `Plan`。空白行跳过；其余不合格式一律报错。

    ``max_in_flight_activations`` 那个键有三种情形，**"整行不写"和"写了个不合法的值"
    看着像但后果相反**，详见模块 docstring 里那张表。
    """
    rows = [(no, line) for no, line in enumerate(text.splitlines(), start=1) if line.strip()]
    if not rows:
        raise ValueError("计划是空的：第 1 行应当是 header")

    header_lineno, header_line = rows[0]
    header = _loads_object(header_line, header_lineno)
    _check_keys(header, HEADER_FIELDS, header_lineno, "header", required=HEADER_REQUIRED_FIELDS)

    # 三个规模字段一起查。原来只查 `num_stages`，而且那一处**漏了 bool**
    # （`isinstance(True, int)` 为真），于是 `"num_stages": true` 静悄悄当成 1 段通过；
    # `num_microbatches` 和 `num_layer_groups` 则一点都没查过，什么值都能进 `Plan`。
    # `num_layer_groups` 尤其不能是 0：`Node.get_prev_key` 要对它取模。
    for name in ("num_stages", "num_microbatches", "num_layer_groups"):
        _require_at_least_one(header[name], name, header_lineno)
    num_stages = header["num_stages"]

    # 在读节点之前就把它校掉：header 坏了没必要再去解析几千行节点。
    max_in_flight = _read_max_in_flight_activations(header, header_lineno)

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
        max_in_flight_activations=max_in_flight,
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


def _check_keys(
    raw: dict[str, Any],
    known: tuple[str, ...],
    lineno: int,
    what: str,
    *,
    required: tuple[str, ...] | None = None,
) -> None:
    """字段不许多；``required`` 里的不许少。便于一眼看出手写的计划哪里写错了。

    ``required`` 不给就是 ``known`` 全部必填（节点就是这样，它没有可省的字段）。
    """
    if required is None:
        required = known
    missing = [name for name in required if name not in raw]
    if missing:
        raise ValueError(f"第 {lineno} 行 {what} 缺字段：{missing}")
    unknown = [name for name in raw if name not in known]
    if unknown:
        raise ValueError(f"第 {lineno} 行 {what} 有不认识的字段：{unknown}")


def _require_at_least_one(value: Any, name: str, lineno: int) -> None:
    """header 里的规模字段：必须是 ``>= 1`` 的整数，``bool`` 不算。"""
    if not is_usable_int(value) or value < 1:
        raise ValueError(
            f"第 {lineno} 行 {name} 必须是 >= 1 的整数，拿到 {value!r}"
            f"（{type(value).__name__}）。注意 bool 不算整数：true 会被当成 1"
        )


def _require_node_value(value: Any, name: str, lineno: int) -> None:
    """节点字段：按 `_NODE_FIELD_RULES` 查类型。``bool`` 一律不算数。"""
    rule = _NODE_FIELD_RULES.get(name)
    if rule is None:
        raise ValueError(
            f"节点字段 {name!r} 在 NODE_FIELDS 里，却没有取值规则。"
            f"加字段的人要同时往 _NODE_FIELD_RULES 里加一条，否则那个字段就是**不校验的**"
        )
    kind, allow_none = rule
    if value is None:
        if allow_none:
            return
        raise ValueError(f"第 {lineno} 行 {name} 不能是 null")
    ok = is_usable_int(value) if kind is int else is_usable_number(value)
    if not ok:
        want = "整数" if kind is int else "数"
        raise ValueError(
            f"第 {lineno} 行 {name} 必须是{want}"
            f"{'，或者 null' if allow_none else ''}，拿到 {value!r}"
            f"（{type(value).__name__}）。注意 bool 不算数：true 会被当成 1、false 当成 0"
        )


def _read_max_in_flight_activations(header: dict[str, Any], lineno: int) -> int | None:
    """读 header 里的在飞激活上限。**键不存在**和**键存在但值不合法**是两件相反的事。

    * 键不存在 / 值是 ``null`` -> ``None``，意思是"这份计划不声明上限"（合法，老计划
      文件要能照读）。
    * 值不是 ``>= 1`` 的整数 -> **报错**。不许静默退回 ``None``：一条写坏了的安全性
      声明被读成"没声明"，正是决策表 3.11 要防的那件事。

    ``bool`` 要单独挡掉：它是 ``int`` 的子类，``json.loads`` 把 ``true`` 读成 ``True``，
    不拦就会变成上限 1——一个用户根本没写的数。
    """
    name = "max_in_flight_activations"
    if name not in header:
        return None
    value = header[name]
    if value is None:
        return None
    if not is_usable_int(value) or value < 1:
        raise ValueError(
            f"第 {lineno} 行 {name} 必须是 >= 1 的整数，或者 null / 整行不写"
            f"（那两种都表示这份计划不声明上限），拿到 {value!r}"
        )
    return value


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
    for name, value in rest.items():
        _require_node_value(value, name, lineno)
    return Node(op=op, **rest)
