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

    def test_header_fields(self) -> None:
        self.assertEqual(
            HEADER_FIELDS, ("num_stages", "num_microbatches", "num_layer_groups", "produced_by")
        )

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
