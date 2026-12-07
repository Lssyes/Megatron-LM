# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""pass 5 `validate_comm`：死锁检查器。

反例三种：收发不配对（手动删掉一个 `RECV_*`）、两个 stage 的收发顺序相反、以及
"接收挂得太早"（`EagerRecvPlacementTest`，就是任务卡第 5 步建议的"尽量早"规则对最朴素
的 1F1B 产出的计划 —— 它是真死锁，见 `passes/comm_insert.py` 的模块说明和回执）。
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
from flexsched.passes.errors import CommDeadlockError, PlanValidationError

SHAPES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


def _computation(op, stage, mb, layer_group):
    return Node(op=op, stage=stage, mb=mb, layer_group=layer_group)


def _full_plan(num_stages, num_microbatches):
    """跑完前四个 pass、等着 pass 5 的计划。"""
    plan = fx.one_f_one_b_plan(num_stages, num_microbatches)
    pre_validate(plan)
    add_peer_stage(plan)
    insert_comm_nodes(plan)
    return plan


class ValidateCommPositiveTest(unittest.TestCase):
    def test_every_shape_of_hand_written_1f1b_is_deadlock_free(self):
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


class ValidateCommNegativeTest(unittest.TestCase):
    def test_a_deleted_recv_is_caught(self):
        plan = _full_plan(2, 2)
        victim = next(n for n in plan.stages[1] if n.op is OpType.RECV_ACT)
        plan.stages[1].remove(victim)
        with self.assertRaises(CommDeadlockError) as caught:
            validate_comm(plan)
        message = str(caught.exception)
        self.assertIn("通信死锁", message)
        self.assertIn(f"找不到 comm_pair_id={victim.comm_pair_id} 的对端", message)
        self.assertIn("收发不配对", message)

    def test_a_deleted_send_is_caught(self):
        plan = _full_plan(2, 2)
        victim = next(n for n in plan.stages[1] if n.op is OpType.SEND_GRAD)
        plan.stages[1].remove(victim)
        with self.assertRaises(CommDeadlockError) as caught:
            validate_comm(plan)
        self.assertIn(f"找不到 comm_pair_id={victim.comm_pair_id} 的对端", str(caught.exception))

    def test_deadlock_is_a_runtime_error(self):
        plan = _full_plan(2, 2)
        plan.stages[1].pop(0)
        with self.assertRaises(RuntimeError):
            validate_comm(plan)

    def test_swapping_send_and_recv_on_one_stage_deadlocks(self):
        """把 stage 0 的 `SEND_ACT` 和 `RECV_GRAD` 调个顺序就死锁。

        正确的 1F1B(2, 1) 里 stage 0 是 `F SEND_ACT RECV_GRAD BW`：那两个通信节点进
        **同一批**，一起挂上就都配上了（见下一条测试）。调成 `F RECV_GRAD SEND_ACT BW`
        之后，`should_flush` 在 `RECV_GRAD` 处就切开了这一批 —— 因为下一个计算节点
        `BW` 正要用它 —— 于是 stage 0 先阻塞在"等梯度"上，而那份梯度要 stage 1 做完
        `BW` 才有；stage 1 却卡在"等激活"，正是 stage 0 还没发出的东西。

        这正是决策表 4.11 说的：**批内的先后不影响结果，改变批的切分才会死锁。**
        """
        stages = [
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
        ]
        plan = Plan(
            num_stages=2,
            num_microbatches=1,
            num_layer_groups=2,
            produced_by="手写：stage 0 的发和收调了个顺序",
            stages=stages,
        )
        with self.assertRaises(CommDeadlockError) as caught:
            validate_comm(plan)
        message = str(caught.exception)
        self.assertIn("comm_pair_id=0（本端 op=RECV_GRAD", message)
        self.assertIn("comm_pair_id=1（本端 op=RECV_ACT", message)
        self.assertIn("对端还没发出", message)

    def test_both_stages_sending_before_receiving_is_not_a_deadlock(self):
        """两个 stage 都"先发后收"**不**死锁 —— 这条是 `oracle` 独立证明的。

        两个通信节点连在一起，`should_flush` 把它们攒进同一批；一批是一次
        `batch_isend_irecv`，**批内的先后与结果无关**，所以两边一起挂上就都配上了。
        监工原来给 `oracle` 那张卡里拿这个构造当死锁例子，是错的（决策表 4.11）。
        """
        stages = [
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
        ]
        plan = Plan(
            num_stages=2,
            num_microbatches=1,
            num_layer_groups=2,
            produced_by="手写：两个 stage 都先发后收",
            stages=stages,
        )
        self.assertIs(validate_comm(plan), plan)

    def test_a_recv_after_its_consumer_is_caught(self):
        # 决策表 4.13：把接收挪到消费它的计算节点之后 —— 运行时会去读一份还没到的激活。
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
        # 没人用的接收同样是 bug：这里把消费它的那个前向删掉。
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

    def test_the_position_check_is_a_value_error_not_a_deadlock(self):
        # 位置错是静态问题，不该报成死锁：类型要分得清。
        plan = _full_plan(2, 1)
        plan.stages[1].remove(fx.find(plan, 1, OpType.F, 0))
        with self.assertRaises(ValueError):
            validate_comm(plan)
        with self.assertRaises(PlanValidationError):
            validate_comm(plan)

    def test_every_shape_passes_the_position_check(self):
        for num_stages, num_microbatches in SHAPES:
            with self.subTest(num_stages=num_stages, num_microbatches=num_microbatches):
                plan = _full_plan(num_stages, num_microbatches)
                self.assertIs(validate_comm(plan), plan)

    def test_peer_stage_that_does_not_point_back(self):
        plan = _full_plan(2, 1)
        victim = next(n for n in plan.stages[1] if n.op is OpType.RECV_ACT)
        victim.comm_peer_stage = 1
        with self.assertRaises(CommDeadlockError) as caught:
            validate_comm(plan)
        self.assertIn("没有指回", str(caught.exception))


class EagerRecvPlacementTest(unittest.TestCase):
    """任务卡第 5 步建议的"尽量早"插接收规则会让最朴素的 1F1B 死锁。

    下面这份计划就是那条规则对手写 1F1B（2 个 stage、2 个微批）的产物：每个
    `RECV_*` 都挪到"本 stage 列表中、消费它的计算节点之前、且不早于产生这次接收所依赖
    的那个节点"的最早位置。stage 0 上 mb0 的梯度接收因此挪到了 `F(mb1)` 之前
    （它只依赖本 stage 的 `F(mb0)`），stage 1 上两个激活接收都挪到了队首。

    于是：stage 0 要先等 mb0 的梯度才肯算 `F(mb1)`，而那份梯度要等 stage 1 做完
    `BW(mb0)`；stage 1 却卡在等 mb1 的激活 —— 正是 stage 0 还没发出的东西。真死锁。

    所以 pass 4 用的是"最早安全位置"规则（`RECV_*` 紧挨在消费它的计算节点之前），
    理由和这条证据写在 `passes/comm_insert.py` 的模块说明里。这条测试把它钉住：谁把
    pass 4 改回"尽量早"，它会立刻变红。
    """

    @staticmethod
    def _eager_plan():
        def key(op, stage, mb, layer_group, peer, pair_id):
            return fx.comm_node(
                op, stage=stage, mb=mb, layer_group=layer_group,
                comm_peer_stage=peer, comm_pair_id=pair_id,
            )

        stages = [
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
        ]
        return Plan(
            num_stages=2,
            num_microbatches=2,
            num_layer_groups=2,
            produced_by='手写："尽量早"规则对 1F1B(num_stages=2, num_microbatches=2) 的产物',
            stages=stages,
        )

    def test_eager_placement_deadlocks(self):
        with self.assertRaises(CommDeadlockError) as caught:
            validate_comm(self._eager_plan())
        message = str(caught.exception)
        self.assertIn("comm_pair_id=0（本端 op=RECV_GRAD", message)
        self.assertIn("comm_pair_id=3（本端 op=RECV_ACT", message)
        self.assertIn("对端还没发出", message)

    def test_the_same_schedule_is_fine_with_the_rule_pass_4_uses(self):
        # 同一份 1F1B 计算次序，照 pass 4 的"最早安全位置"插收发 → 不死锁。
        plan = fx.one_f_one_b_plan(2, 2)
        self.assertIs(run_passes(plan, fx.config_for(plan)), plan)


if __name__ == "__main__":
    unittest.main()
