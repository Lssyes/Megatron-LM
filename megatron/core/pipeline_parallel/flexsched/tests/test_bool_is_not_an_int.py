# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`true` 不是整数：格式里**每一个**数字字段都要拒它。

**这个文件存在的理由**：`isinstance(True, int)` 在 Python 里为真，所以
`{"num_stages": true, ...}` 原来会**静悄悄当成 1 段**通过。这是决策表 3.11 的形状——字段在
格式的字段集里，但它接受了一个本不该合法的取值，而且**错得无声**。

**为什么把它写成一次扫描，而不是逐个字段写断言**：这个洞原来在 15 个字段上同时存在，而
**已经有三个人各自堵过它一次，每次只堵自己眼前那一个字段**：

* `plan_io._read_max_in_flight_activations`（卡 006，我）；
* `graph._check_costs_are_usable`（卡 004，我）；
* `passes/pre_validate.py:118`（`impl-a`）。

三处都写对了，**而谁都没有回头扫一遍同一个格式里其余的数字字段**。所以这里的字段表
**不是手写的**：它从 `HEADER_FIELDS` / `NODE_FIELDS` 和那几个 dataclass 的标注**现场推出来**，
于是**以后新加一个数字字段会自动被扫到**，不需要有人记得回来改这个文件。

读标注用的是 `dataclasses.fields(...)` 给的**原始字符串**，不是 `get_type_hints`——
本包一律 `from __future__ import annotations`，标注就是字符串，而 `get_type_hints` 会去**求值**
`int | None`，那在 Python 3.9 上会抛 `TypeError`（接口文档第 10 节：3.9 和 3.14 都要能跑）。
"""

from __future__ import annotations

import dataclasses
import json
import unittest

from flexsched.expander import validate_launch_counts
from flexsched.graph import GraphConfig, Node, Plan
from flexsched.plan_io import HEADER_FIELDS, NODE_FIELDS, plan_from_jsonl


def numeric_fields(cls) -> set:
    """`cls` 里标注含 `int` 或 `float` 的字段名（标注是字符串，不求值）。"""
    found = set()
    for field in dataclasses.fields(cls):
        annotation = field.type if isinstance(field.type, str) else str(field.type)
        if "int" in annotation or "float" in annotation:
            found.add(field.name)
    return found


def header_dict(**over) -> dict:
    base = {
        "num_stages": 2,
        "num_microbatches": 2,
        "num_layer_groups": 2,
        "produced_by": "test",
    }
    base.update(over)
    return base


def node_dict(**over) -> dict:
    base = {name: None for name in NODE_FIELDS}
    base.update(op="F", stage=0, mb=0, layer_group=0)
    base.update(over)
    return base


def jsonl(header: dict, nodes) -> str:
    return "\n".join([json.dumps(header)] + [json.dumps(n) for n in nodes])


def two_node_plan(header: dict, first: dict) -> str:
    """一份最小的合法计划，第一个节点由调用方给（用来塞坏值）。"""
    return jsonl(header, [first, node_dict(op="BW")])


class TheSweepIsNotVacuousTest(unittest.TestCase):
    """**先证这把扫帚不是空的。**

    下面那几组测试都是"对推出来的字段逐个断言"。推导要是坏了，循环就会扫 0 个字段，
    **而一个扫 0 个字段的循环是绿的**——那正是决策表 3.10 要防的"夹具停在缺陷看不见的地方"。
    所以这里先把已知的字段名钉住：推导必须至少覆盖它们。
    """

    def test_header_numeric_fields_cover_the_known_ones(self) -> None:
        derived = numeric_fields(Plan) & set(HEADER_FIELDS)
        self.assertLessEqual(
            {"num_stages", "num_microbatches", "num_layer_groups",
             "max_in_flight_activations"},
            derived,
            f"header 的数字字段推导坏了，推出来的是 {sorted(derived)}",
        )

    def test_node_numeric_fields_cover_the_known_ones(self) -> None:
        derived = numeric_fields(Node) & set(NODE_FIELDS)
        self.assertLessEqual(
            {
                "stage",
                "mb",
                "layer_group",
                "recv_peer_stage",
                "send_peer_stage",
                "comm_peer_stage",
                "comm_pair_id",
                "start_time",
                "end_time",
            },
            derived,
            f"节点的数字字段推导坏了，推出来的是 {sorted(derived)}",
        )

    def test_graph_config_numeric_fields_cover_the_known_ones(self) -> None:
        derived = numeric_fields(GraphConfig)
        self.assertLessEqual(
            {"num_stages", "num_microbatches", "num_layer_groups"}, derived
        )


class HeaderRefusesBoolTest(unittest.TestCase):
    """header 里每一个数字字段都不许接受 `true` / `false`。"""

    def test_num_stages_true_is_refused(self) -> None:
        """**这就是卡上那条**：`{"num_stages": true}` 原来静悄悄当成 1 段通过。"""
        text = two_node_plan(header_dict(num_stages=True), node_dict())
        with self.assertRaises(ValueError) as caught:
            plan_from_jsonl(text)
        self.assertIn("num_stages", str(caught.exception))

    def test_every_numeric_header_field_refuses_both_bools(self) -> None:
        names = sorted(numeric_fields(Plan) & set(HEADER_FIELDS))
        for name in names:
            for value in (True, False):
                with self.subTest(field=name, value=value):
                    text = two_node_plan(header_dict(**{name: value}), node_dict())
                    with self.assertRaises(ValueError):
                        plan_from_jsonl(text)

    def test_the_error_names_the_field_and_the_line(self) -> None:
        """坏在 header，所以报错要说第 1 行——改计划文件的人就靠这个。"""
        text = two_node_plan(header_dict(num_microbatches=True), node_dict())
        with self.assertRaises(ValueError) as caught:
            plan_from_jsonl(text)
        message = str(caught.exception)
        self.assertIn("num_microbatches", message)
        self.assertIn("第 1 行", message)


class NodeRefusesBoolTest(unittest.TestCase):
    """节点行里每一个数字字段都不许接受 `true` / `false`。"""

    def test_every_numeric_node_field_refuses_both_bools(self) -> None:
        names = sorted(numeric_fields(Node) & set(NODE_FIELDS))
        for name in names:
            for value in (True, False):
                with self.subTest(field=name, value=value):
                    text = two_node_plan(header_dict(), node_dict(**{name: value}))
                    with self.assertRaises(ValueError):
                        plan_from_jsonl(text)

    def test_stage_true_does_not_silently_become_stage_one(self) -> None:
        """`"stage": true` 原来**比看起来更坏**。

        它既不报错，也不是"被当成 1"那么简单：`plan_from_jsonl` 拿它当下标，把节点归到
        `stages[1]`，而节点自己的 `.stage` 仍然是 `True`。于是 `program.py` 里那条
        `node.stage != stage` 的自检也放它过去（`True != 1` 为假）。**两层检查都看不见它。**
        """
        text = two_node_plan(header_dict(), node_dict(stage=True))
        with self.assertRaises(ValueError) as caught:
            plan_from_jsonl(text)
        self.assertIn("stage", str(caught.exception))

    def test_the_error_names_the_line_of_the_bad_node(self) -> None:
        text = jsonl(
            header_dict(), [node_dict(), node_dict(op="BW", mb=True)]
        )
        with self.assertRaises(ValueError) as caught:
            plan_from_jsonl(text)
        self.assertIn("第 3 行", str(caught.exception))


class GraphConfigRefusesBoolTest(unittest.TestCase):
    """`GraphConfig` 的三个数字字段**走不到 jsonl**，所以只能在它自己那里拒。"""

    def base_kwargs(self, num_stages: int = 2) -> dict:
        return {
            "num_stages": num_stages,
            "num_microbatches": 2,
            "num_layer_groups": num_stages,
            "cost_f": (1.0,) * num_stages,
            "cost_b": (1.0,) * num_stages,
            "cost_comm": (1.0,) * (num_stages - 1),
        }

    def test_every_numeric_field_refuses_both_bools(self) -> None:
        for name in sorted(numeric_fields(GraphConfig)):
            for value in (True, False):
                with self.subTest(field=name, value=value):
                    kwargs = self.base_kwargs()
                    kwargs[name] = value
                    with self.assertRaises(ValueError):
                        GraphConfig(**kwargs)

    def test_cost_elements_already_refused_bool(self) -> None:
        """这一条**原来就是绿的**，留着是为了说明"同一个判据早就在这个文件里了"。"""
        kwargs = self.base_kwargs(num_stages=1)
        kwargs["cost_f"] = (True,)
        with self.assertRaises(ValueError):
            GraphConfig(**kwargs)


class AlreadyGuardedTest(unittest.TestCase):
    """三处原来就堵上了的，各留一条——它们是"判据早就有、只是没扫全"的证据。"""

    def test_max_in_flight_activations(self) -> None:
        text = two_node_plan(header_dict(max_in_flight_activations=True), node_dict())
        with self.assertRaises(ValueError):
            plan_from_jsonl(text)

    def test_launch_vector_elements(self) -> None:
        config = GraphConfig(
            num_stages=2,
            num_microbatches=2,
            num_layer_groups=2,
            cost_f=(1.0, 1.0),
            cost_b=(1.0, 1.0),
            cost_comm=(1.0,),
        )
        with self.assertRaises(ValueError):
            validate_launch_counts(config, (True, 1))


class GoodPlansStillRoundTripTest(unittest.TestCase):
    """拒 `true` 不许顺手拒掉合法的东西——特别是 `null` 和 0。"""

    def test_a_plain_plan_reads(self) -> None:
        text = two_node_plan(header_dict(), node_dict())
        plan = plan_from_jsonl(text)
        self.assertEqual(plan.num_stages, 2)
        self.assertEqual(plan.stages[0][0].stage, 0)
        self.assertEqual(plan.stages[0][0].mb, 0)

    def test_none_is_still_allowed_where_it_was(self) -> None:
        text = two_node_plan(
            header_dict(max_in_flight_activations=None),
            node_dict(comm_peer_stage=None, start_time=None),
        )
        plan = plan_from_jsonl(text)
        self.assertIsNone(plan.max_in_flight_activations)
        self.assertIsNone(plan.stages[0][0].comm_peer_stage)

    def test_zero_is_still_allowed_where_it_was(self) -> None:
        """0 是合法的 stage / mb / layer_group，而 `False == 0`——不许把 0 一起拒掉。"""
        text = two_node_plan(header_dict(), node_dict(stage=0, mb=0, layer_group=0))
        plan = plan_from_jsonl(text)
        self.assertEqual(plan.stages[0][0].mb, 0)

    def test_floats_are_still_allowed_in_the_time_fields(self) -> None:
        text = two_node_plan(
            header_dict(), node_dict(start_time=0.0, end_time=1.5)
        )
        plan = plan_from_jsonl(text)
        self.assertEqual(plan.stages[0][0].end_time, 1.5)

    def test_an_int_is_still_allowed_in_the_time_fields(self) -> None:
        """时间字段标注是 `float | None`，但 JSON 里 `1` 读出来是 `int`——那该收。"""
        text = two_node_plan(header_dict(), node_dict(start_time=0, end_time=2))
        plan = plan_from_jsonl(text)
        self.assertEqual(plan.stages[0][0].end_time, 2)


if __name__ == "__main__":
    unittest.main()
