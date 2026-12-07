# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""「δ 改了也该逐位相同」这条判据的**前提**，钉成测试。

技术方案 12.7 第 3 条要在真机上比 δ=3 和原生 1F1B 的 loss。判据定成**逐位相同**
（而不是给容差），靠的是下面这个结构事实：

> **δ 只改变 F 和 BW 的交错方式，从不改变 F 之间的相对次序，也不改变 BW 之间的相对次序。**

为什么它能推出逐位相同（完整论证在 `from-oracle/005-report.md`，这里只记要点）：

* 每个 stage 上，梯度累加是**每个微批的反向各做一次** `main_grad.add_(param.grad)`
  （上游 `distributed/distributed_data_parallel.py:652`）。所以**累加顺序 = 该 stage 上
  BW 的次序**。
* 数据并行那次规约按 `is_last_microbatch` 把闸（上游
  `distributed/param_and_grad_buffer.py:903`），**最后一个微批才放**，所以它规约的是已经
  累加完的那个和——什么时候放不改变被规约的值。
* loss 的累加跟 F 的次序走。

于是：F 的次序没变、BW 的次序没变 ⇒ 累加顺序没变 ⇒ 浮点结果应当**逐位相同**。

**这条测试是那个前提的看门人。** 哪天有人改了展开规则、让 BW 不再按微批号升序，
这里会红——而那时 12.7 第 3 条的「逐位相同」就**不再成立**，必须回去改判据而不是改这条
测试。所以红了要去读 005 回执第 2 节，不是来放宽这里。
"""

from __future__ import annotations

import unittest

import oracle_fixtures as F
import oracle_passes as P
from flexsched.graph import OpType

DELTAS = (1, 2, 3, 4, 5, 8)
STAGES = (2, 3, 4, 8)


def mb_order_per_kind(plan):
    """每个 stage 上 `F` 的微批序列和 `BW` 的微批序列。"""
    return [
        (
            [n.mb for n in seq if n.op is OpType.F],
            [n.mb for n in seq if n.op is OpType.BW],
        )
        for seq in plan.stages
    ]


class TestAccumulationOrderIsIndependentOfDelta(unittest.TestCase):
    def test_both_kinds_run_in_ascending_microbatch_order(self):
        """每个 stage 上，F 按 0..m-1 升序，BW 也按 0..m-1 升序。对每个 δ。"""
        for num_stages in STAGES:
            for delta in DELTAS:
                num_microbatches = F.min_microbatches_for_delta(num_stages, delta) + 2
                plan = F.canonical_delta_plan(num_stages, num_microbatches, delta)
                want = list(range(num_microbatches))
                for stage, (forwards, backwards) in enumerate(mb_order_per_kind(plan)):
                    with self.subTest(S=num_stages, delta=delta, stage=stage):
                        self.assertEqual(want, forwards)
                        self.assertEqual(want, backwards)

    def test_the_order_survives_the_five_passes(self):
        """插完收发、算完时间之后也不许变 —— 运行时拿到的是这一份。"""
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())
        for num_stages in (2, 4):
            for delta in (1, 3, 8):
                num_microbatches = F.min_microbatches_for_delta(num_stages, delta) + 2
                config = F.make_config(num_stages, num_microbatches)
                before = mb_order_per_kind(
                    F.canonical_delta_plan(num_stages, num_microbatches, delta)
                )
                after = mb_order_per_kind(
                    P.run_pipeline(
                        F.canonical_delta_plan(num_stages, num_microbatches, delta), config
                    )
                )
                with self.subTest(S=num_stages, delta=delta):
                    self.assertEqual(before, after)

    def test_every_delta_gives_the_same_two_orders(self):
        """同一个 `(S, m)` 下，所有 δ 的 F 次序彼此相同、BW 次序彼此相同。

        **这一条就是判据的前提本身。** δ 变的只是两种节点怎么交错。
        """
        for num_stages in STAGES:
            num_microbatches = F.min_microbatches_for_delta(num_stages, max(DELTAS)) + 2
            reference = mb_order_per_kind(
                F.canonical_delta_plan(num_stages, num_microbatches, DELTAS[0])
            )
            for delta in DELTAS[1:]:
                got = mb_order_per_kind(
                    F.canonical_delta_plan(num_stages, num_microbatches, delta)
                )
                with self.subTest(S=num_stages, M=num_microbatches, delta=delta):
                    self.assertEqual(reference, got)

    def test_delta_really_does_change_the_interleaving(self):
        """反面：δ 必须**确实**改变了交错，否则上面那条是句空话。

        少了这一条，一个「所有 δ 都铺成同一份计划」的 bug（正是钳位那个坑）会让上面三条
        全绿，而它们什么都没证明。
        """
        num_stages, num_microbatches = 4, 27
        shapes = {
            delta: tuple(
                n.op.name for n in F.canonical_delta_plan(num_stages, num_microbatches, delta).stages[0]
            )
            for delta in DELTAS
        }
        self.assertEqual(
            len(set(shapes.values())), len(DELTAS), "不同 δ 的交错应当互不相同"
        )

    def test_the_premise_check_goes_red_when_the_order_is_broken(self):
        """变异证据：把一个 stage 上两个 BW 换个位置，上面那条必须红。

        不证明这一步，「F/BW 各自升序」就只是一句恰好成立的话，而不是一道闸。
        """
        plan = F.canonical_delta_plan(4, 12, 3)
        seq = plan.stages[0]
        spots = [k for k, n in enumerate(seq) if n.op is OpType.BW]
        seq[spots[0]], seq[spots[1]] = seq[spots[1]], seq[spots[0]]
        backwards = mb_order_per_kind(plan)[0][1]
        self.assertNotEqual(
            sorted(backwards), backwards, "换了位置之后 BW 的次序应当不再升序"
        )


if __name__ == "__main__":
    unittest.main()
