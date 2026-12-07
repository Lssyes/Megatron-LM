# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`Node` 的字段边界、`Node.key()` 和 `NodeKey` 的不可变、可哈希。"""

from __future__ import annotations

import dataclasses
import unittest

from flexsched.graph import Node, NodeKey, OpType, Plan

#: pass 填的六个字段，默认必须是 None。
PASS_FILLED_FIELDS = (
    "recv_peer_stage",
    "send_peer_stage",
    "comm_peer_stage",
    "comm_pair_id",
    "start_time",
    "end_time",
)


class TestNodeFields(unittest.TestCase):
    def test_declaration_order(self) -> None:
        """声明顺序是落盘顺序，改动它会动到 jsonl 格式，所以钉住。"""
        self.assertEqual(
            [f.name for f in dataclasses.fields(Node)],
            [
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
            ],
        )

    def test_scheduler_fills_only_first_four(self) -> None:
        """调度器只给前四个，其余六个默认 None。"""
        node = Node(op=OpType.F, stage=1, mb=3, layer_group=1)
        self.assertIs(node.op, OpType.F)
        self.assertEqual((node.stage, node.mb, node.layer_group), (1, 3, 1))
        for name in PASS_FILLED_FIELDS:
            self.assertIsNone(getattr(node, name), name)

    def test_is_mutable_so_passes_can_fill(self) -> None:
        """Node 必须可变：pass 要往里填字段。"""
        node = Node(op=OpType.RECV_ACT, stage=1, mb=0, layer_group=1)
        node.recv_peer_stage = 0
        node.comm_peer_stage = 0
        node.comm_pair_id = 7
        node.start_time = 1.5
        node.end_time = 2.5
        self.assertEqual(node.recv_peer_stage, 0)
        self.assertEqual(node.comm_pair_id, 7)
        self.assertEqual((node.start_time, node.end_time), (1.5, 2.5))

    def test_equality_includes_pass_filled_fields(self) -> None:
        left = Node(op=OpType.F, stage=0, mb=0, layer_group=0)
        right = Node(op=OpType.F, stage=0, mb=0, layer_group=0, start_time=1.0)
        self.assertNotEqual(left, right)


class TestPlanMaxInFlightActivations(unittest.TestCase):
    """计划自己声明的在飞激活上限（技术方案 12.4）。

    **`None` 是"不声明上限"，不是"关掉检查"**：峰值照算照报告，只是不拦。所以这两条测的是
    字段本身，而"超了要报错"是 pass 1 的事，归 `impl-a`。
    """

    def make_plan(self, **extra):
        return Plan(
            num_stages=1,
            num_microbatches=1,
            num_layer_groups=1,
            produced_by="test",
            stages=[[Node(op=OpType.F, stage=0, mb=0, layer_group=0)]],
            **extra,
        )

    def test_defaults_to_none(self) -> None:
        """不写就是不声明上限——而且**不写也能构造**，不许让它变成必填。"""
        self.assertIsNone(self.make_plan().max_in_flight_activations)

    def test_a_declared_limit_is_readable(self) -> None:
        """声明了就读得出来，pass 1 才拿得到它。"""
        self.assertEqual(self.make_plan(max_in_flight_activations=4).max_in_flight_activations, 4)


class TestNodeKey(unittest.TestCase):
    def test_key_drops_stage(self) -> None:
        """key 里没有 stage：身份由 (op, layer_group, mb) 定。"""
        self.assertEqual([f.name for f in dataclasses.fields(NodeKey)], ["op", "layer_group", "mb"])
        node = Node(op=OpType.BW, stage=2, mb=5, layer_group=3)
        self.assertEqual(node.key(), NodeKey(OpType.BW, 3, 5))

    def test_same_key_from_different_stage(self) -> None:
        """同一段计算挂在哪个 stage 上，key 不变——这是 layer_group 解耦的意义。"""
        left = Node(op=OpType.F, stage=0, mb=1, layer_group=2)
        right = Node(op=OpType.F, stage=7, mb=1, layer_group=2)
        self.assertEqual(left.key(), right.key())

    def test_frozen(self) -> None:
        key = NodeKey(OpType.F, 0, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            key.layer_group = 1

    def test_hashable_and_usable_as_dict_key(self) -> None:
        index = {NodeKey(OpType.F, 0, 0): "first", NodeKey(OpType.BW, 0, 0): "last"}
        self.assertEqual(index[NodeKey(OpType.F, 0, 0)], "first")
        self.assertEqual(len({NodeKey(OpType.F, 0, 0), NodeKey(OpType.F, 0, 0)}), 1)


if __name__ == "__main__":
    unittest.main()
