# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""jsonl 落盘格式：固定字段顺序、枚举写名字、读回来和写出去相等。"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from flexsched.graph import Node, OpType, Plan
from flexsched.plan_io import (
    HEADER_FIELDS,
    HEADER_OPTIONAL_FIELDS,
    HEADER_REQUIRED_FIELDS,
    NODE_FIELDS,
    plan_from_jsonl,
    plan_to_jsonl,
    read_plan,
    write_plan,
)


def make_three_node_plan() -> Plan:
    """两段、两个层组、一个微批，只有计算节点——调度器交出来就是这个样子。

    这份计划和 `docs/接口.md` 里那个例子是同一份。
    """
    return Plan(
        num_stages=2,
        num_microbatches=1,
        num_layer_groups=2,
        produced_by="1f1b",
        stages=[
            [Node(op=OpType.F, stage=0, mb=0, layer_group=0)],
            [
                Node(op=OpType.F, stage=1, mb=0, layer_group=1),
                Node(op=OpType.BW, stage=1, mb=0, layer_group=1),
            ],
        ],
    )


class TestFieldOrder(unittest.TestCase):
    def test_node_fields_match_the_dataclass(self) -> None:
        """落盘顺序必须就是 `Node` 的声明顺序，不许两边各写一份。"""
        self.assertEqual(NODE_FIELDS, tuple(f.name for f in dataclasses.fields(Node)))

    def test_header_fields_cover_every_plan_field(self) -> None:
        """上面那条的**对称版**：`Plan` 的字段除 ``stages`` 外必须全在 `HEADER_FIELDS` 里。

        这条补的正是 `max_in_flight_activations` 能悄悄躲出落盘格式的那个根因（决策表
        3.11 第 1 条）：`Node` 加字段会被上面那条拦住，`Plan` 加字段原来**没有任何测试会
        说话**，于是新字段既躲过"缺字段报错"（读取器不认识它），也躲过"非默认值等值断言"
        （写测试的人想不到它）。

        为什么写成**集合相等**而不是"逐个字段都在"：枚举式的断言依赖写测试的人记得把新
        字段加进来；闭合式的是**加字段的人躲不开的**——一加就红。

        ``stages`` 不在 header 里，它是节点本体，一行一个写在 header 之后的行上。
        """
        self.assertEqual(
            set(HEADER_FIELDS), {f.name for f in dataclasses.fields(Plan)} - {"stages"}
        )

    def test_header_fields_are_in_declaration_order(self) -> None:
        """上一条管"一个不少"，这一条管"顺序一致"：固定顺序是为了两份计划能直接 diff。"""
        self.assertEqual(
            HEADER_FIELDS, tuple(f.name for f in dataclasses.fields(Plan) if f.name != "stages")
        )

    def test_header_fields(self) -> None:
        self.assertEqual(
            HEADER_FIELDS,
            (
                "num_stages",
                "num_microbatches",
                "num_layer_groups",
                "produced_by",
                "max_in_flight_activations",
            ),
        )

    def test_header_fields_is_required_plus_optional(self) -> None:
        """必填的在前、可省的在后，两份拼起来就是全部——不许第三处各写一份。"""
        self.assertEqual(HEADER_FIELDS, HEADER_REQUIRED_FIELDS + HEADER_OPTIONAL_FIELDS)
        self.assertEqual(HEADER_OPTIONAL_FIELDS, ("max_in_flight_activations",))

    def test_written_keys_are_in_that_order(self) -> None:
        lines = plan_to_jsonl(make_three_node_plan()).splitlines()
        self.assertEqual(tuple(json.loads(lines[0]).keys()), HEADER_FIELDS)
        for line in lines[1:]:
            self.assertEqual(tuple(json.loads(line).keys()), NODE_FIELDS)


class TestWrittenForm(unittest.TestCase):
    def test_header_is_the_first_line(self) -> None:
        lines = plan_to_jsonl(make_three_node_plan()).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(
            json.loads(lines[0]),
            {
                "num_stages": 2,
                "num_microbatches": 1,
                "num_layer_groups": 2,
                "produced_by": "1f1b",
                "max_in_flight_activations": None,
            },
        )

    def test_enum_is_written_as_its_name(self) -> None:
        """写名字而不是序号：序号会随声明顺序变，名字不会。"""
        lines = plan_to_jsonl(make_three_node_plan()).splitlines()
        self.assertEqual([json.loads(line)["op"] for line in lines[1:]], ["F", "F", "BW"])

    def test_none_fields_are_written_out(self) -> None:
        """None 照样写出来，这样两份计划能直接 diff。"""
        first_node = json.loads(plan_to_jsonl(make_three_node_plan()).splitlines()[1])
        for name in ("recv_peer_stage", "comm_pair_id", "start_time", "end_time"):
            self.assertIn(name, first_node)
            self.assertIsNone(first_node[name])
        self.assertIn('"start_time": null', plan_to_jsonl(make_three_node_plan()))

    def test_trailing_newline(self) -> None:
        self.assertTrue(plan_to_jsonl(make_three_node_plan()).endswith("\n"))


class TestRoundTrip(unittest.TestCase):
    def test_scheduler_output_round_trips(self) -> None:
        plan = make_three_node_plan()
        self.assertEqual(plan_from_jsonl(plan_to_jsonl(plan)), plan)

    def test_fully_filled_plan_round_trips(self) -> None:
        """pass 填完字段之后的计划也要能原样转一圈。

        本测试只核对**序列化**，不对调度语义作断言。但下面的通信节点照决策表 4.8 取值，
        免得被当成反例抄走：通信节点的 ``layer_group`` 取它在**本 stage** 上相邻的那个计算
        节点的——所以 stage 0 的 ``SEND_ACT`` 取产出它的 ``F`` 的 0，stage 1 的 ``RECV_ACT``
        取消费它的 ``F`` 的 1。一对收发靠 ``comm_pair_id`` 配对，不靠 ``NodeKey`` 相等。
        """
        plan = Plan(
            num_stages=2,
            num_microbatches=1,
            num_layer_groups=2,
            produced_by="manual_plan(plans/demo.jsonl)",
            stages=[
                [
                    Node(
                        op=OpType.F,
                        stage=0,
                        mb=0,
                        layer_group=0,
                        send_peer_stage=1,
                        start_time=0.0,
                        end_time=1.0,
                    ),
                    Node(
                        op=OpType.SEND_ACT,
                        stage=0,
                        mb=0,
                        layer_group=0,
                        comm_peer_stage=1,
                        comm_pair_id=0,
                        start_time=1.0,
                        end_time=1.5,
                    ),
                ],
                [
                    Node(
                        op=OpType.RECV_ACT,
                        stage=1,
                        mb=0,
                        layer_group=1,
                        comm_peer_stage=0,
                        comm_pair_id=0,
                        start_time=1.0,
                        end_time=1.5,
                    ),
                    Node(
                        op=OpType.F,
                        stage=1,
                        mb=0,
                        layer_group=1,
                        recv_peer_stage=0,
                        start_time=1.5,
                        end_time=2.5,
                    ),
                ],
            ],
        )
        self.assertEqual(plan_from_jsonl(plan_to_jsonl(plan)), plan)

    def test_round_trip_through_a_file(self) -> None:
        plan = make_three_node_plan()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.jsonl"
            write_plan(plan, path)
            self.assertEqual(read_plan(path), plan)

    def test_writing_twice_gives_the_same_bytes(self) -> None:
        """同一份计划写两次必须逐字节一致，否则没法 diff 两份计划。"""
        plan = make_three_node_plan()
        self.assertEqual(plan_to_jsonl(plan), plan_to_jsonl(plan_from_jsonl(plan_to_jsonl(plan))))

    def test_blank_lines_are_skipped(self) -> None:
        plan = make_three_node_plan()
        text = plan_to_jsonl(plan)
        self.assertEqual(plan_from_jsonl("\n" + text.replace("\n", "\n\n") + "  \n"), plan)

    def test_empty_stage_keeps_its_slot(self) -> None:
        """某个 stage 一个节点都没有时，它的那层列表还在，外层下标仍然是 stage。"""
        plan = Plan(
            num_stages=3,
            num_microbatches=1,
            num_layer_groups=3,
            produced_by="test",
            stages=[[], [Node(op=OpType.F, stage=1, mb=0, layer_group=1)], []],
        )
        self.assertEqual(plan_from_jsonl(plan_to_jsonl(plan)), plan)


class TestInFlightLimitRoundTrip(unittest.TestCase):
    """声明了上限的计划必须能原样转一圈，**夹具用非默认值**（决策表 3.10 第 1 条、3.11）。

    为什么夹具不能用默认值 `None`：这个洞原来就是这么躲过去的。`design` 卡 001 写的往返
    测试全用 `None`，于是字段被 jsonl 丢掉之后两份 `Plan` 仍然相等，等值断言照样绿。
    """

    #: 故意不是 `Plan` 的默认值。下面第一条测试把"它不是默认值"这件事钉在 dataclass 上。
    LIMIT = 4

    def make_plan(self, limit: int | None) -> Plan:
        return dataclasses.replace(make_three_node_plan(), max_in_flight_activations=limit)

    def test_the_fixture_is_not_the_default(self) -> None:
        """钉住夹具没坐在缺陷看不见的那个取值上，免得哪天被人改回默认值（决策表 3.10）。"""
        (field,) = [f for f in dataclasses.fields(Plan) if f.name == "max_in_flight_activations"]
        self.assertIsNone(field.default, "字段的默认值变了，本文件的非默认值夹具要跟着改")
        self.assertNotEqual(self.LIMIT, field.default)

    def test_a_declared_limit_round_trips(self) -> None:
        plan = self.make_plan(self.LIMIT)
        back = plan_from_jsonl(plan_to_jsonl(plan))
        self.assertEqual(back, plan)
        self.assertEqual(back.max_in_flight_activations, self.LIMIT)

    def test_a_declared_limit_round_trips_through_a_file(self) -> None:
        plan = self.make_plan(self.LIMIT)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.jsonl"
            write_plan(plan, path)
            back = read_plan(path)
        self.assertEqual(back, plan)
        self.assertEqual(back.max_in_flight_activations, self.LIMIT)

    def test_the_limit_really_is_in_the_written_header(self) -> None:
        """落盘的样子也要钉住：手写计划的人看到的是这一行，不是读回来的对象。"""
        header = json.loads(plan_to_jsonl(self.make_plan(self.LIMIT)).splitlines()[0])
        self.assertEqual(header["max_in_flight_activations"], self.LIMIT)

    def test_no_limit_is_written_out_as_null(self) -> None:
        """不声明上限时键照样写出来（写成 ``null``），这样两份计划能直接 diff。"""
        text = plan_to_jsonl(self.make_plan(None))
        self.assertIn('"max_in_flight_activations": null', text)
        self.assertIsNone(plan_from_jsonl(text).max_in_flight_activations)


class TestInFlightLimitKeyAbsentVersusBadValue(unittest.TestCase):
    """**"整行不写"和"写了个不合法的值"看着几乎一样，后果相反**，所以两支各自断言。

    按决策表 3.10 第 2 条，每一支要有自己的断言，而且**别的支要断言它不说那句话**。
    不然两种坏法都能绿着过：一头是"什么都报错"（老计划文件读不了），另一头是"什么都不
    报错"（一条写坏了的上限声明被静默读成"没声明"，正是 3.11 要防的）。
    """

    def setUp(self) -> None:
        self.lines = plan_to_jsonl(make_three_node_plan()).splitlines()

    def header(self) -> dict:
        return json.loads(self.lines[0])

    def text_with(self, header: dict) -> str:
        return "\n".join([json.dumps(header)] + self.lines[1:]) + "\n"

    def test_the_key_being_absent_means_no_limit_declared(self) -> None:
        """这个字段进格式**之前**写出来的计划文件要能照读，读出来是"不声明上限"。"""
        header = self.header()
        del header["max_in_flight_activations"]
        plan = plan_from_jsonl(self.text_with(header))
        self.assertIsNone(plan.max_in_flight_activations)

    def test_an_explicit_null_means_no_limit_declared(self) -> None:
        header = self.header()
        header["max_in_flight_activations"] = None
        plan = plan_from_jsonl(self.text_with(header))
        self.assertIsNone(plan.max_in_flight_activations)

    def test_a_bad_value_is_refused_instead_of_read_as_no_limit(self) -> None:
        """不是 ``>= 1`` 的整数就报错。

        ``true`` 也在内：``bool`` 是 ``int`` 的子类，不单独挡掉就会变成上限 1，一个用户
        根本没写的数。
        """
        for bad in (0, -1, "4", 4.0, True, False, [], {}, [4], "null"):
            with self.subTest(value=bad):
                header = self.header()
                header["max_in_flight_activations"] = bad
                with self.assertRaises(ValueError) as caught:
                    plan_from_jsonl(self.text_with(header))
                message = str(caught.exception)
                self.assertIn("max_in_flight_activations", message)
                self.assertIn("第 1 行", message)
                # 另一支的措辞：报成"缺字段"会让人去补一个他明明写了的键。
                self.assertNotIn("缺字段", message)

    def test_a_required_field_is_still_refused_when_missing(self) -> None:
        """把一个字段改成可省的，不许顺手把别的字段也变成可省的。"""
        for name in HEADER_REQUIRED_FIELDS:
            with self.subTest(missing=name):
                header = self.header()
                del header[name]
                with self.assertRaises(ValueError) as caught:
                    plan_from_jsonl(self.text_with(header))
                message = str(caught.exception)
                self.assertIn("缺字段", message)
                self.assertIn(name, message)


class TestReaderRejects(unittest.TestCase):
    def setUp(self) -> None:
        self.good = plan_to_jsonl(make_three_node_plan())

    def assert_rejects(self, text: str, *, needle: str) -> None:
        with self.assertRaises(ValueError) as caught:
            plan_from_jsonl(text)
        self.assertIn(needle, str(caught.exception))

    def test_empty_text(self) -> None:
        self.assert_rejects("", needle="header")
        self.assert_rejects("   \n\n", needle="header")

    def test_not_json(self) -> None:
        self.assert_rejects("not json\n", needle="第 1 行")

    def test_not_an_object(self) -> None:
        self.assert_rejects("[1, 2]\n", needle="JSON 对象")

    def test_header_missing_a_field(self) -> None:
        self.assert_rejects('{"num_stages": 2}\n', needle="缺字段")

    def test_header_with_an_unknown_field(self) -> None:
        header = json.loads(self.good.splitlines()[0])
        header["schedule_table"] = 1
        self.assert_rejects(json.dumps(header) + "\n", needle="不认识的字段")

    def test_node_missing_a_field(self) -> None:
        lines = self.good.splitlines()
        node = json.loads(lines[1])
        del node["layer_group"]
        self.assert_rejects("\n".join([lines[0], json.dumps(node)]), needle="第 2 行")

    def test_node_with_an_unknown_field(self) -> None:
        lines = self.good.splitlines()
        node = json.loads(lines[1])
        node["chunk"] = 0
        self.assert_rejects("\n".join([lines[0], json.dumps(node)]), needle="不认识的字段")

    def test_unknown_op_name(self) -> None:
        for bad in ("B", "W", "f", 1, None):
            with self.subTest(op=bad):
                lines = self.good.splitlines()
                node = json.loads(lines[1])
                node["op"] = bad
                self.assert_rejects("\n".join([lines[0], json.dumps(node)]), needle="OpType")

    def test_stage_out_of_range(self) -> None:
        for bad in (2, 9, -1):
            with self.subTest(stage=bad):
                lines = self.good.splitlines()
                node = json.loads(lines[1])
                node["stage"] = bad
                self.assert_rejects("\n".join([lines[0], json.dumps(node)]), needle="越界")

    def test_bad_num_stages_in_header(self) -> None:
        for bad in (0, -1, "2", 2.0):
            with self.subTest(num_stages=bad):
                header = json.loads(self.good.splitlines()[0])
                header["num_stages"] = bad
                self.assert_rejects(json.dumps(header) + "\n", needle="num_stages")

    def test_line_number_points_at_the_bad_line(self) -> None:
        """错误消息要指出是第几行，手写计划的人才找得到。"""
        lines = self.good.splitlines()
        broken = json.loads(lines[3])
        broken["op"] = "NOPE"
        self.assert_rejects("\n".join(lines[:3] + [json.dumps(broken)]), needle="第 4 行")


if __name__ == "__main__":
    unittest.main()
