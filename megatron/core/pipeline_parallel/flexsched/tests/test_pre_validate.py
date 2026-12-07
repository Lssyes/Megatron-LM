# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""pass 1 `pre_validate`：正例 9 种形状，反例每条规则一个。

反例一律断言两件事：异常类型，以及**消息里带得出定位信息**（规则号、stage 号、
op、mb、layer_group）。只报"计划不合法"是不够的（任务卡第 2 步）。
"""

from __future__ import annotations

import unittest

import plan_fixtures as fx
from flexsched import GraphConfig, build_options, build_plan
from flexsched.graph import Node, OpType, Plan
from flexsched.passes import in_flight_activation_peaks, pre_validate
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


class InFlightActivationTest(unittest.TestCase):
    """在飞激活峰值（技术方案 12.4，第九条性质）。

    定义：在一个 stage 自己那张节点表上，**已经做完前向、但还没做反向**的微批数的峰值。
    走一遍表，`F` 加一、`BW` 减一，取最大值。只看次序，不看时间、不看通信节点。
    """

    def test_a_hand_written_plan_counted_by_hand(self):
        # stage 0 = F0 F1 BW0 BW1：计数走 1,2,1,0 → 峰值 2。
        # stage 1 = F0 BW0 F1 BW1：计数走 1,0,1,0 → 峰值 1。
        plan = fx.one_f_one_b_plan(2, 2)
        self.assertEqual(fx.ops_of(plan, 0),
                         [("F", 0), ("F", 1), ("BW", 0), ("BW", 1)])
        self.assertEqual(fx.ops_of(plan, 1),
                         [("F", 0), ("BW", 0), ("F", 1), ("BW", 1)])
        self.assertEqual(in_flight_activation_peaks(plan), (2, 1))

    def test_one_stage_holds_one_at_a_time(self):
        plan = fx.one_f_one_b_plan(1, 8)
        self.assertEqual(in_flight_activation_peaks(plan), (1,))

    def test_1f1b_peak_is_the_launch_count_on_every_stage(self):
        # 共用展开器铺出来的计划：峰值恰好等于启动数向量那一项。
        for num_stages in (1, 2, 4):
            for num_microbatches in (1, 2, 8):
                with self.subTest(S=num_stages, m=num_microbatches):
                    plan = fx.one_f_one_b_plan(num_stages, num_microbatches)
                    expected = tuple(
                        min(num_stages - stage, num_microbatches)
                        for stage in range(num_stages)
                    )
                    self.assertEqual(in_flight_activation_peaks(plan), expected)

    def test_bigger_delta_holds_more_activations(self):
        # δ 越大在飞越多 —— 这就是论文说 Eager-1F1B 的代价。
        config = GraphConfig(
            num_stages=4, num_microbatches=32, cost_f=(1.0,) * 4, cost_b=(2.0,) * 4,
            cost_comm=(0.5,) * 3, num_layer_groups=4,
        )
        peaks = {}
        for delta in (1, 2, 3, 5):
            launch = tuple(delta * (3 - index) + 1 for index in range(4))
            plan = build_plan(
                "manual_launch", config,
                build_options("manual_launch", {"launch": launch}),
            )
            peaks[delta] = in_flight_activation_peaks(plan)
            self.assertEqual(peaks[delta], launch)
        self.assertEqual(peaks[1][0], 4)
        self.assertEqual(peaks[2][0], 7)
        self.assertEqual(peaks[3][0], 10)
        self.assertEqual(peaks[5][0], 16)
        for delta in (2, 3, 5):
            self.assertGreater(peaks[delta][0], peaks[delta - 1][0] if delta - 1 in peaks else 0)

    def test_communication_nodes_do_not_change_the_count(self):
        from flexsched.passes import add_peer_stage, insert_comm_nodes

        plan = fx.one_f_one_b_plan(4, 8)
        before = in_flight_activation_peaks(plan)
        pre_validate(plan)
        add_peer_stage(plan)
        insert_comm_nodes(plan)
        self.assertEqual(in_flight_activation_peaks(plan), before)

    def test_no_limit_means_report_only(self):
        # 没声明上限就只算不拦（12.4），哪怕峰值很大。
        plan = fx.one_f_one_b_plan(4, 8)
        self.assertEqual(in_flight_activation_peaks(plan), (4, 3, 2, 1))
        self.assertIs(pre_validate(plan), plan)
        self.assertIs(pre_validate(plan, None), plan)

    def test_a_declared_limit_is_enforced(self):
        plan = fx.one_f_one_b_plan(4, 8)
        self.assertIs(pre_validate(plan, 4), plan)  # 刚好等于上限：过
        with self.assertRaises(PlanValidationError) as caught:
            pre_validate(plan, 3)
        message = str(caught.exception)
        self.assertIn("stage 0 的在飞激活峰值是 4", message)
        self.assertIn("上限 3", message)
        self.assertIn("(4, 3, 2, 1)", message)
        self.assertIn("降 δ", message)

    def test_the_limit_must_be_a_positive_integer(self):
        plan = fx.one_f_one_b_plan(2, 2)
        for bad in (0, -1, 2.5, "4", True):
            with self.subTest(limit=bad):
                with self.assertRaises(PlanValidationError) as caught:
                    pre_validate(plan, bad)
                self.assertIn("在飞激活上限", str(caught.exception))

    def test_an_empty_stage_has_a_peak_of_zero(self):
        plan = Plan(num_stages=1, num_microbatches=1, num_layer_groups=1,
                    produced_by="手写：空 stage", stages=[[]])
        self.assertEqual(in_flight_activation_peaks(plan), (0,))


if __name__ == "__main__":
    unittest.main()
