# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`validate_comm`：收发的纯结构检查三条（技术方案 12.3b）。

**会合点模拟删掉之后，这个 pass 不再判死锁。** 非阻塞之后通信死锁退化成依赖环，由
`add_time` 的离散事件模拟负责（12.3、12.3a）。本文件因此分三类：

* 正例：九种形状的 1F1B 过三条检查；
* 反例：配对坏了、接收挂晚了、接收没人用；
* **语义变更的见证**：原来判死锁的那几份计划现在**应当通过** —— 它们当初是阻塞模型
  的证据，现在是非阻塞模型的证据，留在这里当对照。
"""

from __future__ import annotations

import unittest

import plan_fixtures as fx
from flexsched.graph import Node, OpType, Plan
from flexsched.passes import (
    add_peer_stage,
    insert_comm_nodes,
    pre_validate,
    run_passes,
    validate_comm,
)
from flexsched.passes.errors import PlanValidationError

SHAPES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


def _computation(op, stage, mb, layer_group):
    return Node(op=op, stage=stage, mb=mb, layer_group=layer_group)


def _full_plan(num_stages, num_microbatches):
    """跑完前三个 pass、等着 `validate_comm` 的计划。"""
    plan = fx.one_f_one_b_plan(num_stages, num_microbatches)
    pre_validate(plan)
    add_peer_stage(plan)
    insert_comm_nodes(plan)
    return plan


class ValidateCommPositiveTest(unittest.TestCase):
    def test_every_shape_passes_the_three_checks(self):
        for num_stages, num_microbatches in SHAPES:
            with self.subTest(num_stages=num_stages, num_microbatches=num_microbatches):
                plan = _full_plan(num_stages, num_microbatches)
                self.assertIs(validate_comm(plan), plan)

    def test_does_not_change_the_plan(self):
        plan = _full_plan(4, 4)
        before = [fx.ops_of(plan, s) for s in range(4)]
        validate_comm(plan)
        self.assertEqual([fx.ops_of(plan, s) for s in range(4)], before)

    def test_single_stage_plan_without_any_communication(self):
        plan = _full_plan(1, 8)
        self.assertIs(validate_comm(plan), plan)


class PairingTest(unittest.TestCase):
    """检查 1 和 3 的一半：每个 `comm_pair_id` 恰好一对，两边互指。"""

    def test_a_deleted_recv_is_caught(self):
        plan = _full_plan(2, 2)
        victim = next(n for n in plan.stages[1] if n.op is OpType.RECV_ACT)
        plan.stages[1].remove(victim)
        with self.assertRaises(PlanValidationError) as caught:
            validate_comm(plan)
        message = str(caught.exception)
        self.assertIn(f"comm_pair_id={victim.comm_pair_id}", message)
        self.assertIn("有 1 个节点", message)
        self.assertIn("收发不配对", message)
        self.assertIn("RECV_ACT", message)

    def test_a_deleted_send_is_caught(self):
        plan = _full_plan(2, 2)
        victim = next(n for n in plan.stages[1] if n.op is OpType.SEND_GRAD)
        plan.stages[1].remove(victim)
        with self.assertRaises(PlanValidationError) as caught:
            validate_comm(plan)
        message = str(caught.exception)
        self.assertIn(f"comm_pair_id={victim.comm_pair_id}", message)
        self.assertIn("SEND_GRAD", message)

    def test_three_nodes_sharing_a_pair_id(self):
        plan = _full_plan(2, 2)
        extra = fx.comm_node(OpType.RECV_ACT, stage=1, mb=0, layer_group=1,
                             comm_peer_stage=0, comm_pair_id=0)
        plan.stages[1].insert(0, extra)
        with self.assertRaises(PlanValidationError) as caught:
            validate_comm(plan)
        self.assertIn("有 3 个节点", str(caught.exception))

    def test_peer_stage_that_does_not_point_back(self):
        plan = _full_plan(2, 1)
        victim = next(n for n in plan.stages[1] if n.op is OpType.RECV_ACT)
        victim.comm_peer_stage = 1
        with self.assertRaises(PlanValidationError) as caught:
            validate_comm(plan)
        message = str(caught.exception)
        self.assertIn("没有互指", message)
        self.assertIn("comm_peer_stage=1", message)

    def test_both_ends_on_the_same_stage(self):
        plan = Plan(
            num_stages=2, num_microbatches=1, num_layer_groups=2,
            produced_by="手写：一对收发都在 stage 0 上",
            stages=[
                [
                    fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                                 comm_peer_stage=0, comm_pair_id=0),
                    fx.comm_node(OpType.RECV_ACT, stage=0, mb=0, layer_group=0,
                                 comm_peer_stage=0, comm_pair_id=0),
                    _computation(OpType.F, 0, 0, 0),
                ],
                [],
            ],
        )
        with self.assertRaises(PlanValidationError) as caught:
            validate_comm(plan)
        self.assertIn("都在 stage 0 上", str(caught.exception))

    def test_mismatched_ops_under_one_pair_id(self):
        plan = _full_plan(2, 1)
        recv = next(n for n in plan.stages[1] if n.op is OpType.RECV_ACT)
        recv.op = OpType.RECV_GRAD
        with self.assertRaises(PlanValidationError) as caught:
            validate_comm(plan)
        self.assertIn("配不上", str(caught.exception))

    def test_is_a_value_error(self):
        plan = _full_plan(2, 1)
        plan.stages[1].pop(0)
        with self.assertRaises(ValueError):
            validate_comm(plan)


class RecvPositionTest(unittest.TestCase):
    """检查 2 和 3 的另一半（决策表 4.13）。"""

    def test_a_recv_after_its_consumer_is_caught(self):
        plan = _full_plan(2, 2)
        nodes = plan.stages[1]
        recv = next(n for n in nodes if n.op is OpType.RECV_ACT and n.mb == 0)
        consumer = fx.find(plan, 1, OpType.F, 0)
        nodes.remove(recv)
        nodes.insert(fx.index_of(plan, 1, consumer) + 1, recv)
        with self.assertRaises(PlanValidationError) as caught:
            validate_comm(plan)
        message = str(caught.exception)
        self.assertIn("op=RECV_ACT, mb=0", message)
        self.assertIn("之后", message)
        self.assertIn(f"comm_pair_id={recv.comm_pair_id}", message)
        self.assertIn("哑执行器", message)

    def test_a_recv_nobody_consumes_is_caught(self):
        plan = _full_plan(2, 2)
        recv = next(n for n in plan.stages[1] if n.op is OpType.RECV_ACT and n.mb == 1)
        plan.stages[1].remove(fx.find(plan, 1, OpType.F, 1))
        with self.assertRaises(PlanValidationError) as caught:
            validate_comm(plan)
        message = str(caught.exception)
        self.assertIn("没有人用", message)
        self.assertIn("op=F, layer_group=1, mb=1", message)
        self.assertIn(f"comm_pair_id={recv.comm_pair_id}", message)

    def test_a_recv_grad_without_its_backward_is_caught(self):
        plan = _full_plan(2, 2)
        plan.stages[0].remove(fx.find(plan, 0, OpType.BW, 0))
        with self.assertRaises(PlanValidationError) as caught:
            validate_comm(plan)
        self.assertIn("op=BW, layer_group=0, mb=0", str(caught.exception))

    def test_every_shape_passes_the_position_check(self):
        for num_stages, num_microbatches in SHAPES:
            with self.subTest(num_stages=num_stages, num_microbatches=num_microbatches):
                plan = _full_plan(num_stages, num_microbatches)
                self.assertIs(validate_comm(plan), plan)


class WasADeadlockNowIsNotTest(unittest.TestCase):
    """非阻塞之前判死锁、现在应当通过的那几份计划（12.3、12.3a）。

    这几份计划是上一版检查器的证据：它们当初**真的**会死锁，因为那时一批是个会合点。
    非阻塞之后 post 不阻塞，接收只是挂上去，所以它们都能跑 —— 这正是决策表 1.4a 买到的
    东西。留在这里当对照：谁把会合点语义改回来，这几条会立刻变红。
    """

    @staticmethod
    def _swapped_send_and_recv():
        """正确的 1F1B(2,1) 里 stage 0 是 `F SEND_ACT RECV_GRAD BW`；这里把发和收调反。

        阻塞模型下（那个模型和它的切批判据模块都已作废，这里只是解释这份计划当年为什么
        死锁）：这一批在 `RECV_GRAD` 处被切开，于是 stage 0 先阻塞在"等梯度"上，
        而那份梯度要 stage 1 做完 `BW` 才有，
        stage 1 又卡在"等激活"——死锁。非阻塞模型下：两个 post 都不阻塞，stage 0 直接
        走到 `BW` 才等，而那时激活早已发出。
        """
        return Plan(
            num_stages=2, num_microbatches=1, num_layer_groups=2,
            produced_by="手写：stage 0 的发和收调了个顺序",
            stages=[
                [
                    _computation(OpType.F, 0, 0, 0),
                    fx.comm_node(OpType.RECV_GRAD, stage=0, mb=0, layer_group=0,
                                 comm_peer_stage=1, comm_pair_id=0),
                    fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                                 comm_peer_stage=1, comm_pair_id=1),
                    _computation(OpType.BW, 0, 0, 0),
                ],
                [
                    fx.comm_node(OpType.RECV_ACT, stage=1, mb=0, layer_group=1,
                                 comm_peer_stage=0, comm_pair_id=1),
                    _computation(OpType.F, 1, 0, 1),
                    _computation(OpType.BW, 1, 0, 1),
                    fx.comm_node(OpType.SEND_GRAD, stage=1, mb=0, layer_group=1,
                                 comm_peer_stage=0, comm_pair_id=0),
                ],
            ],
        )

    def test_swapped_send_and_recv_passes_the_structural_checks(self):
        plan = self._swapped_send_and_recv()
        self.assertIs(validate_comm(plan), plan)

    def test_swapped_send_and_recv_has_no_dependency_cycle_either(self):
        # 死锁判定搬到了成环检测上，所以也要确认 add_time 排得出来。
        plan = self._swapped_send_and_recv()
        from flexsched.passes import add_time

        config = fx.config_for(plan)
        self.assertIs(add_time(plan, config), plan)

    def test_both_stages_sending_before_receiving_is_fine(self):
        """两个 stage 都"先发后收"。

        这个构造 `oracle` 独立证明过在阻塞模型下也不死锁（连续的收发进同一批，一起挂
        上）。非阻塞下更不可能死锁，但它仍然是一份合法计划，该过。
        """
        plan = Plan(
            num_stages=2, num_microbatches=1, num_layer_groups=2,
            produced_by="手写：两个 stage 都先发后收",
            stages=[
                [
                    fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                                 comm_peer_stage=1, comm_pair_id=1),
                    fx.comm_node(OpType.RECV_GRAD, stage=0, mb=0, layer_group=0,
                                 comm_peer_stage=1, comm_pair_id=0),
                    _computation(OpType.BW, 0, 0, 0),
                ],
                [
                    fx.comm_node(OpType.SEND_GRAD, stage=1, mb=0, layer_group=1,
                                 comm_peer_stage=0, comm_pair_id=0),
                    fx.comm_node(OpType.RECV_ACT, stage=1, mb=0, layer_group=1,
                                 comm_peer_stage=0, comm_pair_id=1),
                    _computation(OpType.F, 1, 0, 1),
                ],
            ],
        )
        self.assertIs(validate_comm(plan), plan)


class EagerRecvPlacementTest(unittest.TestCase):
    """"尽量早"插接收的那份计划：阻塞下真死锁，非阻塞下**通过**。

    这份计划是卡 001 的产物：它是"把每个 `RECV_*` 挪到最早位置"对 1F1B(2, 2) 的结果，
    当初用它证明了"尽量早"在阻塞语义下会让最朴素的 1F1B 死锁（决策表 4.11）。

    非阻塞之后它不再死锁：提前 post 接收只是提前挂上一个 irecv，不挡任何人。这正是
    12.6 说的"提前 post 从**做不到**变成了**可调的旋钮**"——旋钮归 PR 8，但"能不能"
    这一问，这条测试就是答案。
    """

    @staticmethod
    def _eager_plan():
        def key(op, stage, mb, layer_group, peer, pair_id):
            return fx.comm_node(
                op, stage=stage, mb=mb, layer_group=layer_group,
                comm_peer_stage=peer, comm_pair_id=pair_id,
            )

        return Plan(
            num_stages=2, num_microbatches=2, num_layer_groups=2,
            produced_by='手写："尽量早"规则对 1F1B(num_stages=2, num_microbatches=2) 的产物',
            stages=[
                [
                    _computation(OpType.F, 0, 0, 0),
                    key(OpType.SEND_ACT, 0, 0, 0, 1, 2),
                    key(OpType.RECV_GRAD, 0, 0, 0, 1, 0),
                    _computation(OpType.F, 0, 1, 0),
                    key(OpType.SEND_ACT, 0, 1, 0, 1, 3),
                    key(OpType.RECV_GRAD, 0, 1, 0, 1, 1),
                    _computation(OpType.BW, 0, 0, 0),
                    _computation(OpType.BW, 0, 1, 0),
                ],
                [
                    key(OpType.RECV_ACT, 1, 0, 1, 0, 2),
                    key(OpType.RECV_ACT, 1, 1, 1, 0, 3),
                    _computation(OpType.F, 1, 0, 1),
                    _computation(OpType.BW, 1, 0, 1),
                    key(OpType.SEND_GRAD, 1, 0, 1, 0, 0),
                    _computation(OpType.F, 1, 1, 1),
                    _computation(OpType.BW, 1, 1, 1),
                    key(OpType.SEND_GRAD, 1, 1, 1, 0, 1),
                ],
            ],
        )

    def test_eager_placement_passes_the_structural_checks(self):
        plan = self._eager_plan()
        self.assertIs(validate_comm(plan), plan)

    def test_eager_placement_has_no_dependency_cycle(self):
        from flexsched.passes import add_time

        plan = self._eager_plan()
        self.assertIs(add_time(plan, fx.config_for(plan)), plan)

    def test_the_rule_pass_4_actually_uses_still_works_end_to_end(self):
        plan = fx.one_f_one_b_plan(2, 2)
        self.assertIs(run_passes(plan, fx.config_for(plan)), plan)


if __name__ == "__main__":
    unittest.main()
