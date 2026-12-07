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
from flexsched.passes.errors import CommDeadlockError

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

    def test_opposite_order_on_the_two_stages_deadlocks(self):
        """两个 stage 把两次传输的次序排反了，各自卡在对方还没发出的那一个上。

        stage 0 先挂 pair 1 的接收，而 pair 1 的发送在 stage 1 的最后；
        stage 1 先挂 pair 0 的接收，而 pair 0 的发送在 stage 0 的最后。两边互等。

        中间那个计算节点是必须的：没有它，两个通信节点会被 `should_flush` 攒进同一批，
        一起发出去就配上了 —— 攒批本身就是为了救这种次序。
        """
        stages = [
            [
                fx.comm_node(OpType.RECV_GRAD, stage=0, mb=0, layer_group=0,
                             comm_peer_stage=1, comm_pair_id=1),
                _computation(OpType.F, 0, 0, 0),
                fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                             comm_peer_stage=1, comm_pair_id=0),
            ],
            [
                fx.comm_node(OpType.RECV_ACT, stage=1, mb=0, layer_group=1,
                             comm_peer_stage=0, comm_pair_id=0),
                _computation(OpType.F, 1, 0, 1),
                fx.comm_node(OpType.SEND_GRAD, stage=1, mb=0, layer_group=1,
                             comm_peer_stage=0, comm_pair_id=1),
            ],
        ]
        plan = Plan(
            num_stages=2,
            num_microbatches=1,
            num_layer_groups=2,
            produced_by="手写：两个 stage 的收发顺序相反",
            stages=stages,
        )
        with self.assertRaises(CommDeadlockError) as caught:
            validate_comm(plan)
        message = str(caught.exception)
        self.assertIn("comm_pair_id=1（本端 op=RECV_GRAD", message)
        self.assertIn("comm_pair_id=0（本端 op=RECV_ACT", message)
        self.assertIn("对端还没发出", message)

    def test_batching_rescues_the_same_two_transfers_when_they_are_adjacent(self):
        # 和上一条同样两次传输，只是中间没有计算节点：攒成一批就配上了，不死锁。
        stages = [
            [
                fx.comm_node(OpType.RECV_GRAD, stage=0, mb=0, layer_group=0,
                             comm_peer_stage=1, comm_pair_id=1),
                fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                             comm_peer_stage=1, comm_pair_id=0),
            ],
            [
                fx.comm_node(OpType.RECV_ACT, stage=1, mb=0, layer_group=1,
                             comm_peer_stage=0, comm_pair_id=0),
                fx.comm_node(OpType.SEND_GRAD, stage=1, mb=0, layer_group=1,
                             comm_peer_stage=0, comm_pair_id=1),
            ],
        ]
        plan = Plan(
            num_stages=2,
            num_microbatches=1,
            num_layer_groups=2,
            produced_by="手写：同样两次传输，攒进同一批",
            stages=stages,
        )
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
