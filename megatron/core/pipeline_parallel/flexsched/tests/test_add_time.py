# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`add_time`：离散事件模拟，以及它顺手做的依赖环检测。

它跑在 `insert_comm_nodes` **之后**（决策表 4.12），所以这里的正例都是"先插收发节点、
再算时间"。通信节点有自己的时长，链路代价不再是边上的权重。
"""

from __future__ import annotations

import unittest

import plan_fixtures as fx
from flexsched import comm_flush
from flexsched.graph import GraphConfig, OpType
from flexsched.passes import add_peer_stage, add_time, insert_comm_nodes, pre_validate
from flexsched.passes.errors import DependencyCycleError, PlanValidationError

SHAPES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


def prepared(num_stages, num_microbatches):
    """跑完 pass 1、2、3（插收发节点），等着 `add_time` 的计划。"""
    plan = fx.one_f_one_b_plan(num_stages, num_microbatches)
    pre_validate(plan)
    add_peer_stage(plan)
    insert_comm_nodes(plan)
    return plan


def _groups(nodes):
    """把一个 stage 的节点表切成"组"：一个计算节点自己是一组，一批通信节点是一组。

    批的切分用的就是生产代码那一份判据（`comm_flush.collect_batch`）—— 时间就是按批
    算出来的，所以检查时间的不变量也得按同一批来分组。
    """
    groups = []
    index = 0
    while index < len(nodes):
        if nodes[index].op.is_communication():
            members = comm_flush.collect_batch(nodes, index, False)
        else:
            members = [index]
        groups.append(members)
        index += len(members)
    return groups


class AddTimeTest(unittest.TestCase):
    def test_two_stages_one_microbatch_exact_numbers(self):
        plan = prepared(2, 1)
        config = fx.config_for(plan, cost_f=1.0, cost_b=2.0, cost_comm=0.5)
        add_time(plan, config)
        # stage 0 = [F, SEND_ACT, RECV_GRAD, BW]，stage 1 = [RECV_ACT, F, BW, SEND_GRAD]。
        #
        # F(0) 0→1 → stage 0 的那一批 {SEND_ACT, RECV_GRAD} 提交时刻是 1.0；
        # stage 1 的 {RECV_ACT} 排在队首，提交时刻 0.0 → 这一对取两者的较大者 1.0，
        # 耗时 0.5 → 1.0→1.5（两边同一个数）。
        # 于是 F(1) 1.5→2.5、BW(1) 2.5→4.5 → {SEND_GRAD} 提交时刻 4.5；
        # 它和 stage 0 的 RECV_GRAD 配对，取 max(4.5, 1.0)=4.5 → 4.5→5.0。
        # stage 0 那一批全部结束要到 max(1.5, 5.0)=5.0，所以 BW(0) 5.0→7.0。
        self.assertEqual(
            [(n.op.name, n.start_time, n.end_time) for n in plan.stages[0]],
            [
                ("F", 0.0, 1.0),
                ("SEND_ACT", 1.0, 1.5),
                ("RECV_GRAD", 4.5, 5.0),
                ("BW", 5.0, 7.0),
            ],
        )
        self.assertEqual(
            [(n.op.name, n.start_time, n.end_time) for n in plan.stages[1]],
            [
                ("RECV_ACT", 1.0, 1.5),
                ("F", 1.5, 2.5),
                ("BW", 2.5, 4.5),
                ("SEND_GRAD", 4.5, 5.0),
            ],
        )

    def test_the_compute_nodes_keep_the_times_the_edge_weight_model_gave(self):
        # 换模型不是换结果：这一副规模上，计算节点的时间和"链路代价加在边上"那版一样，
        # 区别只在于通信节点现在也有时间了。
        plan = prepared(2, 1)
        add_time(plan, fx.config_for(plan, cost_f=1.0, cost_b=2.0, cost_comm=0.5))
        self.assertEqual(
            [(n.start_time, n.end_time) for n in plan.stages[0] if n.op.is_computation()],
            [(0.0, 1.0), (5.0, 7.0)],
        )
        self.assertEqual(
            [(n.start_time, n.end_time) for n in plan.stages[1] if n.op.is_computation()],
            [(1.5, 2.5), (2.5, 4.5)],
        )

    def test_a_pair_gets_the_same_start_and_end_on_both_sides(self):
        plan = prepared(4, 4)
        add_time(plan, fx.config_for(plan))
        times = {}
        for nodes in plan.stages:
            for node in nodes:
                if node.op.is_communication():
                    times.setdefault(node.comm_pair_id, []).append(
                        (node.start_time, node.end_time)
                    )
        self.assertTrue(times)
        for pair_id, both in times.items():
            with self.subTest(comm_pair_id=pair_id):
                self.assertEqual(len(both), 2)
                self.assertEqual(both[0], both[1])

    def test_per_stage_costs_are_used(self):
        plan = prepared(2, 1)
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

    def test_communication_nodes_take_the_link_cost(self):
        plan = prepared(4, 4)
        config = GraphConfig(
            num_stages=4,
            num_microbatches=4,
            cost_f=(1.0,) * 4,
            cost_b=(2.0,) * 4,
            cost_comm=(0.5, 7.0, 0.25),  # 中间那条链路很慢
            num_layer_groups=4,
        )
        add_time(plan, config)
        for stage, nodes in enumerate(plan.stages):
            for node in nodes:
                if not node.op.is_communication():
                    continue
                link = min(stage, node.comm_peer_stage)
                with self.subTest(stage=stage, op=node.op.name, mb=node.mb):
                    self.assertAlmostEqual(
                        node.end_time - node.start_time, config.cost_comm[link]
                    )

    def test_all_shapes_are_fully_scheduled_and_consistent(self):
        for num_stages, num_microbatches in SHAPES:
            with self.subTest(num_stages=num_stages, num_microbatches=num_microbatches):
                plan = prepared(num_stages, num_microbatches)
                config = fx.config_for(plan)
                self.assertIs(add_time(plan, config), plan)
                for stage, nodes in enumerate(plan.stages):
                    # 按"组"走：一个计算节点自己是一组，一批通信节点是一组。组和组之间
                    # 是顺序的；**同一批里的节点是并发的**（一次 batch_isend_irecv 一起
                    # 提交），所以批内不能要求按列表先后排时间。
                    previous_end = 0.0
                    for group in _groups(nodes):
                        starts = [nodes[i].start_time for i in group]
                        ends = [nodes[i].end_time for i in group]
                        self.assertGreaterEqual(min(starts), previous_end)
                        previous_end = max(ends)
                for stage, nodes in enumerate(plan.stages):
                    for node in nodes:
                        self.assertIsNotNone(node.start_time)
                        self.assertIsNotNone(node.end_time)
                        if node.op.is_computation():
                            cost = (
                                config.cost_f[stage]
                                if node.op is OpType.F
                                else config.cost_b[stage]
                            )
                        else:
                            cost = config.cost_comm[min(stage, node.comm_peer_stage)]
                        self.assertAlmostEqual(node.end_time - node.start_time, cost)
                        if not node.op.is_computation():
                            continue
                        # 前驱已结束；跨 stage 的那段时间由中间的 RECV_* 节点占着，所以
                        # 这里仍然该比"前驱结束 + 链路耗时"晚。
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
                if node.op.is_computation() and node.key() == key:
                    return node
        raise AssertionError(f"计划里没有 {key}")

    def test_single_stage_is_purely_sequential(self):
        plan = prepared(1, 4)
        config = fx.config_for(plan, cost_f=1.0, cost_b=2.0)
        add_time(plan, config)
        self.assertEqual(plan.stages[0][0].start_time, 0.0)
        self.assertEqual(plan.stages[0][-1].end_time, 4 * (1.0 + 2.0))

    def test_a_compute_only_plan_still_works_but_without_link_cost(self):
        # 单独调 add_time（没插收发节点）时，链路代价没人占，算出来偏乐观。
        # 这是文档里写明的边界；run_passes 的顺序保证正常路径上不会这样。
        plan = fx.one_f_one_b_plan(2, 1)
        add_time(plan, fx.config_for(plan, cost_f=1.0, cost_b=2.0, cost_comm=0.5))
        self.assertEqual(
            [(n.start_time, n.end_time) for n in plan.stages[1]],
            [(1.0, 2.0), (2.0, 4.0)],
        )


class AddTimeNegativeTest(unittest.TestCase):
    def test_dependency_cycle_is_reported_with_the_stuck_nodes(self):
        plan = fx.cycle_plan()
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
        plan = fx.cycle_plan()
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

    def test_a_communication_node_without_a_pair_id(self):
        plan = fx.one_f_one_b_plan(2, 1)
        orphan = fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                              comm_peer_stage=1, comm_pair_id=0)
        orphan.comm_pair_id = None
        plan.stages[0].append(orphan)
        with self.assertRaises(PlanValidationError) as caught:
            add_time(plan, fx.config_for(plan))
        self.assertIn("comm_pair_id=None", str(caught.exception))

    def test_a_communication_node_pointing_at_its_own_stage(self):
        plan = fx.one_f_one_b_plan(2, 1)
        plan.stages[0].append(
            fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                         comm_peer_stage=0, comm_pair_id=0)
        )
        with self.assertRaises(PlanValidationError) as caught:
            add_time(plan, fx.config_for(plan))
        self.assertIn("指着自己", str(caught.exception))

    def test_a_send_whose_recv_was_deleted(self):
        # 对端不在计划里：add_time 现在排在 pass 5 前面，所以它先撞上，要说得清楚。
        plan = prepared(2, 1)
        victim = next(n for n in plan.stages[1] if n.op is OpType.RECV_ACT)
        plan.stages[1].remove(victim)
        with self.assertRaises(PlanValidationError) as caught:
            add_time(plan, fx.config_for(plan))
        message = str(caught.exception)
        self.assertIn("收发不配对", message)
        self.assertIn(f"comm_pair_id={victim.comm_pair_id}", message)
        self.assertIn("validate_comm", message)


if __name__ == "__main__":
    unittest.main()
