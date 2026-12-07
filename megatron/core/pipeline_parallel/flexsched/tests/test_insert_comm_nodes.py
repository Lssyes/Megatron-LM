# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""pass 4 `insert_comm_nodes`：插收发节点、配 `comm_pair_id`、定 `layer_group`。"""

from __future__ import annotations

import unittest

import plan_fixtures as fx
from flexsched.graph import OpType
from flexsched.passes import add_peer_stage, insert_comm_nodes, pre_validate
from flexsched.passes.errors import PlanValidationError

SHAPES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


def prepared(num_stages, num_microbatches):
    plan = fx.one_f_one_b_plan(num_stages, num_microbatches)
    pre_validate(plan)
    add_peer_stage(plan)
    return plan


class InsertCommNodesTest(unittest.TestCase):
    def test_two_stages_two_microbatches_exact_lists(self):
        plan = prepared(2, 2)
        self.assertIs(insert_comm_nodes(plan), plan)
        # SEND_* 紧跟在产出它的计算节点之后；RECV_* 紧挨在消费它的计算节点之前。
        self.assertEqual(
            fx.ops_of(plan, 0),
            [
                ("F", 0),
                ("SEND_ACT", 0),
                ("F", 1),
                ("SEND_ACT", 1),
                ("RECV_GRAD", 0),
                ("BW", 0),
                ("RECV_GRAD", 1),
                ("BW", 1),
            ],
        )
        self.assertEqual(
            fx.ops_of(plan, 1),
            [
                ("RECV_ACT", 0),
                ("F", 0),
                ("BW", 0),
                ("SEND_GRAD", 0),
                ("RECV_ACT", 1),
                ("F", 1),
                ("BW", 1),
                ("SEND_GRAD", 1),
            ],
        )

    def test_pair_ids_and_peer_stages_point_at_each_other(self):
        plan = prepared(2, 2)
        insert_comm_nodes(plan)
        sends = {}
        recvs = {}
        for stage, nodes in enumerate(plan.stages):
            for node in nodes:
                if node.op.is_send():
                    sends[node.comm_pair_id] = (stage, node)
                elif node.op.is_recv():
                    recvs[node.comm_pair_id] = (stage, node)
        self.assertEqual(sorted(sends), [0, 1, 2, 3])
        self.assertEqual(sorted(sends), sorted(recvs))
        for pair_id in sends:
            send_stage, send = sends[pair_id]
            recv_stage, recv = recvs[pair_id]
            self.assertEqual(send.comm_peer_stage, recv_stage)
            self.assertEqual(recv.comm_peer_stage, send_stage)
            self.assertIs(recv.op, send.op.peer_type())
            self.assertEqual(send.mb, recv.mb)

    def test_layer_group_is_taken_from_this_stage_side(self):
        # 决策表 4.8：通信节点的 layer_group 取它在本 stage 上相邻的那个计算节点的。
        # 第一版 layer_group == stage，所以 stage s 上每个通信节点的 layer_group 都是 s。
        plan = prepared(4, 4)
        insert_comm_nodes(plan)
        for stage, nodes in enumerate(plan.stages):
            for node in nodes:
                if node.op.is_communication():
                    with self.subTest(stage=stage, op=node.op.name, mb=node.mb):
                        self.assertEqual(node.layer_group, stage)

    def test_recv_act_sits_right_before_the_forward_that_uses_it(self):
        plan = prepared(4, 8)
        insert_comm_nodes(plan)
        for stage, nodes in enumerate(plan.stages):
            for position, node in enumerate(nodes):
                if not node.op.is_recv():
                    continue
                consumer = nodes[position + 1]
                wanted = OpType.F if node.op is OpType.RECV_ACT else OpType.BW
                with self.subTest(stage=stage, position=position):
                    self.assertIs(consumer.op, wanted)
                    self.assertEqual(consumer.mb, node.mb)
                    self.assertEqual(consumer.layer_group, node.layer_group)

    def test_send_sits_right_after_the_node_that_produced_it(self):
        plan = prepared(4, 8)
        insert_comm_nodes(plan)
        for stage, nodes in enumerate(plan.stages):
            for position, node in enumerate(nodes):
                if not node.op.is_send():
                    continue
                producer = nodes[position - 1]
                wanted = OpType.F if node.op is OpType.SEND_ACT else OpType.BW
                with self.subTest(stage=stage, position=position):
                    self.assertIs(producer.op, wanted)
                    self.assertEqual(producer.mb, node.mb)
                    self.assertEqual(producer.layer_group, node.layer_group)

    def test_single_stage_gets_no_communication_at_all(self):
        plan = prepared(1, 8)
        before = fx.ops_of(plan, 0)
        insert_comm_nodes(plan)
        self.assertEqual(fx.ops_of(plan, 0), before)

    def test_counts_for_every_shape(self):
        for num_stages, num_microbatches in SHAPES:
            with self.subTest(num_stages=num_stages, num_microbatches=num_microbatches):
                plan = prepared(num_stages, num_microbatches)
                insert_comm_nodes(plan)
                comm = [n for nodes in plan.stages for n in nodes if n.op.is_communication()]
                # 每个微批在每条链路上来回各一次，一次一对收发。
                expected_pairs = (num_stages - 1) * num_microbatches * 2
                self.assertEqual(len(comm), expected_pairs * 2)
                self.assertEqual(
                    sorted({n.comm_pair_id for n in comm}), list(range(expected_pairs))
                )
                for node in comm:
                    # 本 pass 只插节点、不填时间：时间是 add_time 的活，它排在本 pass
                    # 之后（决策表 4.12）。5、6 两个字段也不是通信节点的。
                    self.assertIsNone(node.start_time)
                    self.assertIsNone(node.end_time)
                    self.assertIsNone(node.recv_peer_stage)
                    self.assertIsNone(node.send_peer_stage)

    def test_agrees_with_pass_2(self):
        # 同 stage 的边（recv_peer_stage is None）不插；跨 stage 的边一定插。
        plan = prepared(4, 4)
        wanted = [
            (stage, node.mb, node.op, node.recv_peer_stage)
            for stage, nodes in enumerate(plan.stages)
            for node in nodes
        ]
        insert_comm_nodes(plan)
        for stage, mb, op, recv_peer_stage in wanted:
            consumer = fx.find(plan, stage, op, mb)
            position = fx.index_of(plan, stage, consumer)
            previous = plan.stages[stage][position - 1] if position else None
            has_recv = previous is not None and previous.op.is_recv()
            with self.subTest(stage=stage, op=op.name, mb=mb):
                self.assertEqual(has_recv, recv_peer_stage is not None)
                if has_recv:
                    self.assertEqual(previous.comm_peer_stage, recv_peer_stage)


class InsertCommNodesNegativeTest(unittest.TestCase):
    def test_cannot_run_twice(self):
        plan = prepared(2, 2)
        insert_comm_nodes(plan)
        with self.assertRaises(PlanValidationError) as caught:
            insert_comm_nodes(plan)
        self.assertIn("只能跑一次", str(caught.exception))

    def test_missing_predecessor(self):
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[0].remove(fx.find(plan, 0, OpType.F, 1))
        with self.assertRaises(PlanValidationError) as caught:
            insert_comm_nodes(plan)
        self.assertIn("NodeKey(op=F, layer_group=0, mb=1)", str(caught.exception))

    def test_forward_and_backward_of_the_last_group_on_different_stages(self):
        # F(lg) → BW(lg) 这条边跨了 stage：既不是激活也不是梯度，定不出收发 op。
        plan = fx.one_f_one_b_plan(2, 1)
        backward = fx.find(plan, 1, OpType.BW, 0)
        plan.stages[1].remove(backward)
        backward.stage = 0
        plan.stages[0].append(backward)
        add_peer_stage(plan)
        with self.assertRaises(PlanValidationError) as caught:
            insert_comm_nodes(plan)
        message = str(caught.exception)
        self.assertIn("既不是前向激活（F→F）也不是反向梯度（BW→BW）", message)
        self.assertIn("op=F, mb=0, layer_group=1", message)


if __name__ == "__main__":
    unittest.main()
