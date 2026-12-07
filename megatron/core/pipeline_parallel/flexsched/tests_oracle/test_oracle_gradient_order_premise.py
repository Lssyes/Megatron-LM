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


class TestTheUpstreamCitationsStillPointAtTheRightLines(unittest.TestCase):
    """把本文件引的两处**上游行号**钉住 —— 不然上游一动，论证就指错了地方。

    为什么这条必须存在（决策表 3.17）：第 2、3 环的论证**全靠这两行**
    （「累加顺序 = 该 stage 的 BW 次序」和「DP 规约按 `is_last_microbatch` 把闸」）。
    而我们**会 rebase 到新的上游**，上游一改，行号就飘，而**飘掉的行号看起来和好的一模
    一样**——读的人跟过去只会看到一行无关的代码，然后以为论证是编的。

    这正是我在卡 008 上犯过的那个毛病的同一类：散文里的一个具体标识，世界会动而它不会。
    那次是门槛，这次是行号；**区别只在于行号连「当时是对的」都留不下痕迹**。

    读上游源码是允许的（4.14 只禁读**我们自己**的实现，上游是参照物），而且这里读的是
    「那一行是不是还是那句话」，不是去看它怎么实现的。
    """

    #: 引的行 → 那一行必须包含的片段。片段取**语义承重**的那一小段，不取整行，
    #: 这样上游改了缩进或格式不会假报。
    CITATIONS = (
        ("distributed/distributed_data_parallel.py", 652, "main_grad.add_"),
        ("distributed/param_and_grad_buffer.py", 903, "is_last_microbatch"),
    )

    def _core_root(self):
        import pathlib

        # 本文件在 .../megatron/core/pipeline_parallel/flexsched/tests_oracle/
        return pathlib.Path(__file__).resolve().parents[3]

    def test_each_cited_line_still_contains_what_it_is_cited_for(self):
        root = self._core_root()
        for relative, lineno, fragment in self.CITATIONS:
            path = root / relative
            with self.subTest(file=relative, line=lineno, fragment=fragment):
                self.assertTrue(path.is_file(), "引的上游文件不在了：%s" % path)
                lines = path.read_text(encoding="utf-8").split("\n")
                self.assertGreaterEqual(
                    len(lines), lineno, "上游文件只有 %d 行，引的是第 %d 行" % (len(lines), lineno)
                )
                self.assertIn(
                    fragment,
                    lines[lineno - 1],
                    "上游 %s 第 %d 行已经不含 %r 了（现在是 %r）。\n"
                    "**这不是把行号改掉就完事**：先确认那段逻辑还在、语义没变，"
                    "再更新行号和 `test_oracle_gradient_order_premise` 的论证；"
                    "要是语义变了，12.7 第 3 条那条「逐位相同」的判据可能不再成立。"
                    % (relative, lineno, fragment, lines[lineno - 1].strip()[:80]),
                )

    def test_the_cited_fragments_are_unique_enough_to_relocate(self):
        """每个片段在它那个文件里出现的次数要少 —— 这样行号飘了也能找回去。

        没有这一条，上面那条红了之后人只能手工翻文件；片段若唯一，`grep` 一下就定位到了。
        """
        root = self._core_root()
        for relative, _lineno, fragment in self.CITATIONS:
            text = (root / relative).read_text(encoding="utf-8")
            with self.subTest(file=relative, fragment=fragment):
                self.assertLessEqual(
                    text.count(fragment),
                    8,
                    "%r 在 %s 里出现 %d 次，太多了，飘了之后不好定位——换一个更specific的片段"
                    % (fragment, relative, text.count(fragment)),
                )
