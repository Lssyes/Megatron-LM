# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""pass 2 `add_peer_stage`：填对端 stage，以及"依赖写错"的捕获。"""

from __future__ import annotations

import unittest

import plan_fixtures as fx
from flexsched.graph import Node, OpType
from flexsched.passes import add_peer_stage, pre_validate
from flexsched.passes.errors import MissingDependencyError, PlanValidationError

SHAPES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


class AddPeerStageTest(unittest.TestCase):
    def test_two_stages(self):
        plan = fx.one_f_one_b_plan(2, 2)
        add_peer_stage(plan)
        for mb in (0, 1):
            with self.subTest(mb=mb):
                # 第一个层组的 F 没有前驱；它的后继是下游的 F。
                first = fx.find(plan, 0, OpType.F, mb)
                self.assertIsNone(first.recv_peer_stage)
                self.assertEqual(first.send_peer_stage, 1)
                # 最后一个层组的 F：输入来自上游，输出给同 stage 的 BW，所以是 None。
                last = fx.find(plan, 1, OpType.F, mb)
                self.assertEqual(last.recv_peer_stage, 0)
                self.assertIsNone(last.send_peer_stage)
                # 最后一个层组的 BW：前驱是同组的 F（同 stage），输出回上游。
                last_bw = fx.find(plan, 1, OpType.BW, mb)
                self.assertIsNone(last_bw.recv_peer_stage)
                self.assertEqual(last_bw.send_peer_stage, 0)
                # 第一个层组的 BW：梯度从下游来，自己没有后继。
                first_bw = fx.find(plan, 0, OpType.BW, mb)
                self.assertEqual(first_bw.recv_peer_stage, 1)
                self.assertIsNone(first_bw.send_peer_stage)

    def test_four_stages_chain(self):
        plan = fx.one_f_one_b_plan(4, 2)
        add_peer_stage(plan)
        forward_recv = [fx.find(plan, s, OpType.F, 0).recv_peer_stage for s in range(4)]
        forward_send = [fx.find(plan, s, OpType.F, 0).send_peer_stage for s in range(4)]
        backward_recv = [fx.find(plan, s, OpType.BW, 0).recv_peer_stage for s in range(4)]
        backward_send = [fx.find(plan, s, OpType.BW, 0).send_peer_stage for s in range(4)]
        self.assertEqual(forward_recv, [None, 0, 1, 2])
        self.assertEqual(forward_send, [1, 2, 3, None])
        self.assertEqual(backward_recv, [1, 2, 3, None])
        self.assertEqual(backward_send, [None, 0, 1, 2])

    def test_single_stage_has_no_peers_at_all(self):
        plan = fx.one_f_one_b_plan(1, 8)
        add_peer_stage(plan)
        for node in plan.stages[0]:
            self.assertIsNone(node.recv_peer_stage)
            self.assertIsNone(node.send_peer_stage)

    def test_all_shapes_get_both_fields_decided(self):
        for num_stages, num_microbatches in SHAPES:
            with self.subTest(num_stages=num_stages, num_microbatches=num_microbatches):
                plan = fx.one_f_one_b_plan(num_stages, num_microbatches)
                pre_validate(plan)
                self.assertIs(add_peer_stage(plan), plan)
                for stage, nodes in enumerate(plan.stages):
                    for node in nodes:
                        for peer in (node.recv_peer_stage, node.send_peer_stage):
                            # None 或者"别的 stage"，绝不会填成自己。
                            self.assertNotEqual(peer, stage)
                            if peer is not None:
                                self.assertIn(peer, range(num_stages))

    def test_runs_twice_without_changing_anything(self):
        plan = fx.one_f_one_b_plan(4, 2)
        add_peer_stage(plan)
        once = [(n.recv_peer_stage, n.send_peer_stage) for s in plan.stages for n in s]
        add_peer_stage(plan)
        twice = [(n.recv_peer_stage, n.send_peer_stage) for s in plan.stages for n in s]
        self.assertEqual(once, twice)


class AddPeerStageNegativeTest(unittest.TestCase):
    def test_missing_predecessor_names_the_key(self):
        plan = fx.one_f_one_b_plan(2, 2)
        # 把 stage 0 上 mb=1 的前向删掉：stage 1 上 mb=1 的前向就没有前驱了。
        plan.stages[0].remove(fx.find(plan, 0, OpType.F, 1))
        with self.assertRaises(MissingDependencyError) as caught:
            add_peer_stage(plan)
        message = str(caught.exception)
        self.assertIn("NodeKey(op=F, layer_group=0, mb=1)", message)
        self.assertIn("stage 1", message)
        self.assertIn("依赖写错", message)

    def test_missing_predecessor_is_a_value_error(self):
        plan = fx.one_f_one_b_plan(2, 1)
        plan.stages[0].clear()
        with self.assertRaises(ValueError):
            add_peer_stage(plan)

    def test_duplicated_node_cannot_be_indexed(self):
        plan = fx.one_f_one_b_plan(2, 1)
        plan.stages[0].append(Node(op=OpType.F, stage=0, mb=0, layer_group=0))
        with self.assertRaises(PlanValidationError) as caught:
            add_peer_stage(plan)
        self.assertIn("出现了两次", str(caught.exception))

    def test_layer_group_out_of_range_names_the_node(self):
        """`layer_group` 越界时，报错必须说得出是哪个节点。

        下层 `graph.py` 的 `get_prev_key` 只拿到 `layer_group` 和 `n_layer_groups`，
        它那条断言在自己的层次上是对的 —— 它本来就不知道 op、stage 和微批号。
        **补上下文是调用方的责任**，所以 pass 2 接住它再抛。
        """
        plan = fx.one_f_one_b_plan(4, 8)
        victim = fx.find(plan, 2, OpType.F, 5)
        victim.layer_group = 9
        with self.assertRaises(PlanValidationError) as caught:
            add_peer_stage(plan)
        message = str(caught.exception)
        # 四样定位信息：op 名、stage 号、微批号、layer_group。
        self.assertIn("F", message)
        self.assertIn("stage=2", message)
        self.assertIn("mb=5", message)
        self.assertIn("layer_group=9", message)
        # 层组总数和合法范围也说出来，人才知道该改成什么。
        self.assertIn("num_layer_groups=4", message)
        self.assertIn("[0, 4)", message)
        # 下层的原始断言原文保留，按老文本匹配的也还能对上。
        self.assertIn("layer_group 越界", message)

    def test_the_out_of_range_error_chains_the_original_assertion(self):
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[0][0].layer_group = 7
        with self.assertRaises(PlanValidationError) as caught:
            add_peer_stage(plan)
        self.assertIsInstance(caught.exception.__cause__, AssertionError)

    def test_a_bare_assertion_never_escapes(self):
        """越界的节点在任何位置、任何 op 上，都不许漏出裸 `AssertionError`。

        只验这一条。抛出来的**是哪条**报错要看越界的节点和别的节点谁先被扫到 ——
        越界改了那个节点的 `NodeKey`，所以别的节点可能先报"前驱找不到"
        （`MissingDependencyError`，也是 `PlanValidationError` 的子类，消息同样带定位
        信息）。消息内容由上面那条专门的测试把守。
        """
        for stage, op, mb in ((0, OpType.F, 0), (1, OpType.BW, 1), (3, OpType.BW, 0)):
            for bad in (4, 99):
                with self.subTest(stage=stage, op=op.name, mb=mb, layer_group=bad):
                    plan = fx.one_f_one_b_plan(4, 2)
                    fx.find(plan, stage, op, mb).layer_group = bad
                    with self.assertRaises(PlanValidationError):
                        add_peer_stage(plan)
                    # 裸 AssertionError 不是 ValueError 的子类，所以上面那句接不住它：
                    # 真漏出来的话这条测试会以 AssertionError 的形式直接失败。

    def test_communication_node_in_the_input_is_refused(self):
        plan = fx.one_f_one_b_plan(2, 1)
        plan.stages[0].append(
            fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                         comm_peer_stage=1, comm_pair_id=0)
        )
        with self.assertRaises(PlanValidationError) as caught:
            add_peer_stage(plan)
        self.assertIn("通信节点", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
