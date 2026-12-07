# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""`Node.get_prev_key` 的语义。

这是依赖推导的唯一来源，pass 2 全靠它，所以逐个节点钉住。本文件的断言编码的是借自
zero-bubble 的前驱推导语义（只保留 ``F`` 和 ``BW`` 两种 op）。
"""

from __future__ import annotations

import unittest

from flexsched.graph import Node, NodeKey, OpType

#: ``n_layer_groups = 4`` 时每个计算节点的前驱，逐个列出。
#: 这张表和 `docs/接口.md` 里那张是同一份，改一处就要改另一处。
EXPECTED_FOR_FOUR_GROUPS = {
    (OpType.F, 0): None,
    (OpType.F, 1): (OpType.F, 0),
    (OpType.F, 2): (OpType.F, 1),
    (OpType.F, 3): (OpType.F, 2),
    # 最后一个层组：前向做到头，紧接着就是同一组的反向。
    (OpType.BW, 3): (OpType.F, 3),
    # 其余层组：梯度从下游（layer_group + 1）回来。
    (OpType.BW, 2): (OpType.BW, 3),
    (OpType.BW, 1): (OpType.BW, 2),
    (OpType.BW, 0): (OpType.BW, 1),
}


class TestSingleLayerGroup(unittest.TestCase):
    """``n_layer_groups = 1``：整个模型只有一段。"""

    def test_forward_has_no_predecessor(self) -> None:
        node = Node(op=OpType.F, stage=0, mb=0, layer_group=0)
        self.assertIsNone(node.get_prev_key(1))

    def test_backward_follows_the_forward_of_the_same_group(self) -> None:
        node = Node(op=OpType.BW, stage=0, mb=0, layer_group=0)
        self.assertEqual(node.get_prev_key(1), NodeKey(OpType.F, 0, 0))


class TestFourLayerGroups(unittest.TestCase):
    """``n_layer_groups = 4``：逐个层组核对。"""

    def test_every_node(self) -> None:
        for (op, layer_group), expected in EXPECTED_FOR_FOUR_GROUPS.items():
            with self.subTest(op=op.name, layer_group=layer_group):
                node = Node(op=op, stage=layer_group, mb=0, layer_group=layer_group)
                got = node.get_prev_key(4)
                if expected is None:
                    self.assertIsNone(got)
                else:
                    self.assertEqual(got, NodeKey(expected[0], expected[1], 0))

    def test_predecessor_keeps_the_microbatch(self) -> None:
        """前驱永远是同一个微批：跨微批没有依赖。"""
        for mb in (0, 1, 7):
            for (op, layer_group), expected in EXPECTED_FOR_FOUR_GROUPS.items():
                if expected is None:
                    continue
                with self.subTest(op=op.name, layer_group=layer_group, mb=mb):
                    node = Node(op=op, stage=0, mb=mb, layer_group=layer_group)
                    self.assertEqual(node.get_prev_key(4).mb, mb)

    def test_stage_does_not_affect_the_answer(self) -> None:
        """依赖只看 layer_group，不看哪个 rank 执行。"""
        for stage in (0, 3, 11):
            node = Node(op=OpType.BW, stage=stage, mb=2, layer_group=1)
            self.assertEqual(node.get_prev_key(4), NodeKey(OpType.BW, 2, 2))

    def test_chain_from_last_backward_covers_every_group(self) -> None:
        """从最后一个 BW 一路往前走，恰好串起一个微批的 8 个节点，不成环、不漏组。"""
        chain = []
        current = Node(op=OpType.BW, stage=0, mb=0, layer_group=0).key()
        while current is not None:
            chain.append(current)
            node = Node(op=current.op, stage=0, mb=current.mb, layer_group=current.layer_group)
            current = node.get_prev_key(4)
        self.assertEqual(
            chain,
            [
                NodeKey(OpType.BW, 0, 0),
                NodeKey(OpType.BW, 1, 0),
                NodeKey(OpType.BW, 2, 0),
                NodeKey(OpType.BW, 3, 0),
                NodeKey(OpType.F, 3, 0),
                NodeKey(OpType.F, 2, 0),
                NodeKey(OpType.F, 1, 0),
                NodeKey(OpType.F, 0, 0),
            ],
        )


class TestGetPrevKeyRejects(unittest.TestCase):
    def test_layer_group_out_of_range_asserts(self) -> None:
        """``layer_group + 1 > n_layer_groups`` 要断言失败。"""
        for op in (OpType.F, OpType.BW):
            for layer_group, n_layer_groups in ((4, 4), (1, 1), (5, 4), (0, 0)):
                with self.subTest(op=op.name, layer_group=layer_group, n=n_layer_groups):
                    node = Node(op=op, stage=0, mb=0, layer_group=layer_group)
                    with self.assertRaises(AssertionError):
                        node.get_prev_key(n_layer_groups)

    def test_communication_node_raises(self) -> None:
        """通信节点的依赖由 pass 4 按 comm_pair_id 建立，不走这里。"""
        for op in (OpType.SEND_ACT, OpType.RECV_ACT, OpType.SEND_GRAD, OpType.RECV_GRAD):
            with self.subTest(op=op.name):
                node = Node(op=op, stage=0, mb=0, layer_group=0)
                with self.assertRaises(ValueError) as caught:
                    node.get_prev_key(4)
                self.assertIn(op.name, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
