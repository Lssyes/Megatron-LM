# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""pass 3 `add_time`：离散事件模拟，以及它顺手做的依赖环检测。"""

from __future__ import annotations

import unittest

import plan_fixtures as fx
from flexsched.graph import GraphConfig, Node, OpType, Plan
from flexsched.passes import add_peer_stage, add_time, pre_validate
from flexsched.passes.errors import DependencyCycleError, PlanValidationError

SHAPES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


def _cycle_plan() -> Plan:
    """一份有依赖环、但 pass 1 和 pass 2 都查不出来的计划。

    两个 stage、两个微批。stage 1 把 mb=1 的前向排到 mb=0 的前面，于是：

    * stage 0 卡在 BW(0, mb0)：它等 stage 1 的 BW(1, mb0)；
    * stage 1 卡在 F(1, mb1)：它等 stage 0 的 F(0, mb1)，而那个排在 BW(0, mb0) 后面。

    两边互等 —— 环。pass 1 查不出来（每个 (layer_group, mb) 的 F、BW 各恰好一次，而且
    每个 stage 内 F 都在 BW 之前），pass 2 也查不出来（所有前驱都在）。
    """
    stages = [
        [
            Node(op=OpType.F, stage=0, mb=0, layer_group=0),
            Node(op=OpType.BW, stage=0, mb=0, layer_group=0),
            Node(op=OpType.F, stage=0, mb=1, layer_group=0),
            Node(op=OpType.BW, stage=0, mb=1, layer_group=0),
        ],
        [
            Node(op=OpType.F, stage=1, mb=1, layer_group=1),
            Node(op=OpType.F, stage=1, mb=0, layer_group=1),
            Node(op=OpType.BW, stage=1, mb=0, layer_group=1),
            Node(op=OpType.BW, stage=1, mb=1, layer_group=1),
        ],
    ]
    return Plan(
        num_stages=2,
        num_microbatches=2,
        num_layer_groups=2,
        produced_by="手造的依赖环",
        stages=stages,
    )


class AddTimeTest(unittest.TestCase):
    def test_two_stages_one_microbatch_exact_numbers(self):
        plan = fx.one_f_one_b_plan(2, 1)
        config = fx.config_for(plan, cost_f=1.0, cost_b=2.0, cost_comm=0.5)
        add_time(plan, config)
        # F(0) 0→1；跨链路 +0.5 后 F(1) 1.5→2.5；BW(1) 紧接着 2.5→4.5；
        # 梯度回传 +0.5 后 BW(0) 5.0→7.0。
        self.assertEqual(
            [(n.start_time, n.end_time) for n in plan.stages[0]],
            [(0.0, 1.0), (5.0, 7.0)],
        )
        self.assertEqual(
            [(n.start_time, n.end_time) for n in plan.stages[1]],
            [(1.5, 2.5), (2.5, 4.5)],
        )

    def test_per_stage_costs_are_used(self):
        plan = fx.one_f_one_b_plan(2, 1)
        config = GraphConfig(
            num_stages=2,
            num_microbatches=1,
            cost_f=(1.0, 10.0),
            cost_b=(2.0, 20.0),
            cost_comm=(0.0,),
            num_layer_groups=2,
        )
        add_time(plan, config)
        self.assertEqual(fx.find(plan, 1, OpType.F, 0).end_time, 11.0)
        self.assertEqual(fx.find(plan, 1, OpType.BW, 0).end_time, 31.0)
        self.assertEqual(fx.find(plan, 0, OpType.BW, 0).end_time, 33.0)

    def test_all_shapes_are_fully_scheduled_and_consistent(self):
        for num_stages, num_microbatches in SHAPES:
            with self.subTest(num_stages=num_stages, num_microbatches=num_microbatches):
                plan = fx.one_f_one_b_plan(num_stages, num_microbatches)
                config = fx.config_for(plan)
                pre_validate(plan)
                add_peer_stage(plan)
                self.assertIs(add_time(plan, config), plan)
                for stage, nodes in enumerate(plan.stages):
                    previous_end = 0.0
                    for node in nodes:
                        self.assertIsNotNone(node.start_time)
                        self.assertIsNotNone(node.end_time)
                        cost = (
                            config.cost_f[stage]
                            if node.op is OpType.F
                            else config.cost_b[stage]
                        )
                        self.assertAlmostEqual(node.end_time - node.start_time, cost)
                        # 本 stage 列表里排在前面的节点都已结束。
                        self.assertGreaterEqual(node.start_time, previous_end)
                        previous_end = node.end_time
                        # 前驱已结束，跨 stage 的还要加上链路耗时。
                        prev_key = node.get_prev_key(plan.num_layer_groups)
                        if prev_key is None:
                            continue
                        prev = self._find_key(plan, prev_key)
                        wait = prev.end_time
                        if prev.stage != node.stage:
                            wait += config.cost_comm[min(prev.stage, node.stage)]
                        self.assertGreaterEqual(node.start_time, wait)

    @staticmethod
    def _find_key(plan, key):
        for nodes in plan.stages:
            for node in nodes:
                if node.key() == key:
                    return node
        raise AssertionError(f"计划里没有 {key}")

    def test_single_stage_is_purely_sequential(self):
        plan = fx.one_f_one_b_plan(1, 4)
        config = fx.config_for(plan, cost_f=1.0, cost_b=2.0)
        add_time(plan, config)
        self.assertEqual(plan.stages[0][0].start_time, 0.0)
        self.assertEqual(plan.stages[0][-1].end_time, 4 * (1.0 + 2.0))


class AddTimeNegativeTest(unittest.TestCase):
    def test_dependency_cycle_is_reported_with_the_stuck_nodes(self):
        plan = _cycle_plan()
        pre_validate(plan)          # 环骗得过 pass 1
        add_peer_stage(plan)        # 也骗得过 pass 2
        config = fx.config_for(plan)
        with self.assertRaises(DependencyCycleError) as caught:
            add_time(plan, config)
        message = str(caught.exception)
        self.assertIn("依赖有环", message)
        # 8 个节点里只有 stage 0 的 F(0, mb0) 排上了，剩下 7 个全挂住。
        self.assertIn("还有 7 个节点排不上", message)
        # 两边各自卡在哪个节点、在等谁，都要说出来。
        self.assertIn("op=BW, mb=0, layer_group=0", message)
        self.assertIn("NodeKey(op=BW, layer_group=1, mb=0)", message)
        self.assertIn("op=F, mb=1, layer_group=1", message)
        self.assertIn("NodeKey(op=F, layer_group=0, mb=1)", message)

    def test_cycle_is_a_runtime_error(self):
        plan = _cycle_plan()
        with self.assertRaises(RuntimeError):
            add_time(plan, fx.config_for(plan))

    def test_unreachable_node_is_reported(self):
        # 前驱根本不在计划里：单独跑 add_time 时也要报出来（不只是 pass 2 的活）。
        plan = fx.one_f_one_b_plan(2, 1)
        plan.stages[0].clear()
        with self.assertRaises(DependencyCycleError) as caught:
            add_time(plan, fx.config_for(plan))
        self.assertIn("但计划里没有这个节点", str(caught.exception))

    def test_config_shape_mismatch(self):
        plan = fx.one_f_one_b_plan(2, 2)
        other = fx.config_for(fx.one_f_one_b_plan(2, 4))
        with self.assertRaises(PlanValidationError) as caught:
            add_time(plan, other)
        self.assertIn("num_microbatches", str(caught.exception))

    def test_communication_node_in_the_input_is_refused(self):
        plan = fx.one_f_one_b_plan(2, 1)
        plan.stages[0].append(
            fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                         comm_peer_stage=1, comm_pair_id=0)
        )
        with self.assertRaises(PlanValidationError) as caught:
            add_time(plan, fx.config_for(plan))
        self.assertIn("通信节点", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
