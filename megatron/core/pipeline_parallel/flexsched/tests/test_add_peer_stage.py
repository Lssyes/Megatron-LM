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
