# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""pass 1 `pre_validate`：正例 9 种形状，反例每条规则一个。

反例一律断言两件事：异常类型，以及**消息里带得出定位信息**（规则号、stage 号、
op、mb、layer_group）。只报"计划不合法"是不够的（任务卡第 2 步）。
"""

from __future__ import annotations

import unittest

import plan_fixtures as fx
from flexsched.graph import Node, OpType
from flexsched.passes import pre_validate
from flexsched.passes.errors import PlanValidationError

SHAPES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


class PreValidatePositiveTest(unittest.TestCase):
    def test_hand_written_1f1b_plans_pass(self):
        for num_stages, num_microbatches in SHAPES:
            with self.subTest(num_stages=num_stages, num_microbatches=num_microbatches):
                plan = fx.one_f_one_b_plan(num_stages, num_microbatches)
                self.assertIs(pre_validate(plan), plan)

    def test_does_not_touch_any_field(self):
        plan = fx.one_f_one_b_plan(4, 8)
        before = [
            (n.op, n.stage, n.mb, n.layer_group, n.recv_peer_stage, n.send_peer_stage,
             n.comm_peer_stage, n.comm_pair_id, n.start_time, n.end_time)
            for nodes in plan.stages for n in nodes
        ]
        pre_validate(plan)
        after = [
            (n.op, n.stage, n.mb, n.layer_group, n.recv_peer_stage, n.send_peer_stage,
             n.comm_peer_stage, n.comm_pair_id, n.start_time, n.end_time)
            for nodes in plan.stages for n in nodes
        ]
        self.assertEqual(before, after)

    def test_empty_stage_is_allowed_if_the_list_is_there(self):
        # 一个 stage 一个节点都没有时，那层空列表仍然要在（docs/接口.md 第 6 节）。
        plan = fx.one_f_one_b_plan(1, 1)
        plan.num_stages = 2
        plan.num_layer_groups = 1
        plan.stages.append([])
        self.assertIs(pre_validate(plan), plan)


class PreValidateNegativeTest(unittest.TestCase):
    def test_rule_0_stages_length_mismatch(self):
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages.pop()
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan)
        message = str(caught.exception)
        self.assertIn("规则 0", message)
        self.assertIn("num_stages=2", message)

    def test_rule_1_wrong_stage_field(self):
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[1][0].stage = 0
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan)
        message = str(caught.exception)
        self.assertIn("规则 1", message)
        self.assertIn("stage 1 第 0 个节点", message)
        self.assertIn("node.stage=0", message)

    def test_rule_2_missing_forward(self):
        plan = fx.one_f_one_b_plan(2, 2)
        victim = fx.find(plan, 1, OpType.F, 1)
        plan.stages[1].remove(victim)
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan)
        message = str(caught.exception)
        self.assertIn("规则 2", message)
        self.assertIn("(layer_group=1, mb=1) 的 F", message)
        self.assertIn("漏做", message)

    def test_rule_2_duplicated_forward(self):
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[0].append(Node(op=OpType.F, stage=0, mb=0, layer_group=0))
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan)
        message = str(caught.exception)
        self.assertIn("规则 2", message)
        self.assertIn("出现了 2 次", message)
        self.assertIn("stage 0 第 0 个节点", message)

    def test_rule_3_missing_backward(self):
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[0].remove(fx.find(plan, 0, OpType.BW, 1))
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan)
        message = str(caught.exception)
        self.assertIn("规则 3", message)
        self.assertIn("(layer_group=0, mb=1) 的 BW", message)

    def test_rule_3_duplicated_backward(self):
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[1].append(Node(op=OpType.BW, stage=1, mb=0, layer_group=1))
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan)
        self.assertIn("规则 3", str(caught.exception))
        self.assertIn("出现了 2 次", str(caught.exception))

    def test_rule_4_backward_before_its_forward(self):
        plan = fx.one_f_one_b_plan(2, 2)
        nodes = plan.stages[1]
        # stage 1 的 1F1B 次序是 F0 BW0 F1 BW1；把 BW1 挪到 F1 前面。
        backward = fx.find(plan, 1, OpType.BW, 1)
        nodes.remove(backward)
        nodes.insert(fx.index_of(plan, 1, fx.find(plan, 1, OpType.F, 1)), backward)
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan)
        message = str(caught.exception)
        self.assertIn("规则 4", message)
        self.assertIn("op=BW, mb=1", message)
        self.assertIn("op=F, mb=1", message)

    def test_rule_5_communication_node_in_the_input(self):
        plan = fx.one_f_one_b_plan(2, 1)
        plan.stages[0].append(
            fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                         comm_peer_stage=1, comm_pair_id=0)
        )
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan)
        message = str(caught.exception)
        self.assertIn("规则 5", message)
        self.assertIn("op=SEND_ACT", message)

    def test_rule_6_microbatch_out_of_range(self):
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[0][0].mb = 2
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan)
        message = str(caught.exception)
        self.assertIn("规则 6", message)
        self.assertIn("mb=2", message)
        self.assertIn("[0, 2)", message)

    def test_rule_6_layer_group_out_of_range(self):
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[0][0].layer_group = 5
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan)
        message = str(caught.exception)
        self.assertIn("规则 6", message)
        self.assertIn("layer_group=5", message)

    def test_rule_6_negative_microbatch(self):
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[0][0].mb = -1
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan)
        self.assertIn("规则 6", str(caught.exception))

    def test_is_a_value_error(self):
        # 本包已落地的 graph.py / plan_io.py 对"输入写错了"抛 ValueError，这里跟着它。
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[0][0].mb = 9
        with self.assertRaises(ValueError):
            pre_validate(plan)


if __name__ == "__main__":
    unittest.main()
