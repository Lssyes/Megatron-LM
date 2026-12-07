# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""裁判套的自检：证明反例真的是反例，合法计划真的合法。

这个文件**不碰五个 pass**，所以 `impl-a` 还没落地也能跑。它要证的是三件事，少一件整套
裁判就没有说服力：

1. 手写的那些合法计划，八条性质一条都不破——不然反例测试就是在拿一份本来就坏的计划去
   试检查器，检查器报错也说明不了什么。
2. 每个反例确实破坏了它声称破坏的那条性质。
3. 标成「刚好坏一点」的那些，节点的多重集和合法计划**完全一样**（只是位置不同），或者
   只差声称的那一处——不然它就不是「刚好坏一点」，而是「坏得到处都是」。

第 1 条和第 2 条合在一起，还顺带挡住一类坏裁判：如果 `oracle_check_*` 写成了「永远返回
有问题」，第 1 条会炸；写成「永远返回没问题」，第 2 条会炸。
"""

from __future__ import annotations

import unittest

import oracle_fixtures as F

SIZES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


class TestCanonicalPlansAreLegal(unittest.TestCase):
    """手写的合法计划，性质 1 到 7 一条都不许破。"""

    def test_compute_only_plan_satisfies_properties_1_to_7(self):
        for num_stages, num_microbatches in SIZES:
            plan = F.canonical_compute_plan(num_stages, num_microbatches)
            config = F.make_config(num_stages, num_microbatches)
            for prop in F.SHAPE_PROPERTY_IDS:
                label, check = F.ORACLE_PROPERTIES[prop]
                with self.subTest(S=num_stages, M=num_microbatches, prop=prop, label=label):
                    self.assertEqual([], check(plan, config))

    def test_comm_plan_satisfies_properties_1_to_7(self):
        for num_stages, num_microbatches in SIZES:
            plan = F.canonical_comm_plan(num_stages, num_microbatches)
            config = F.make_config(num_stages, num_microbatches)
            for prop in F.SHAPE_PROPERTY_IDS:
                label, check = F.ORACLE_PROPERTIES[prop]
                with self.subTest(S=num_stages, M=num_microbatches, prop=prop, label=label):
                    self.assertEqual([], check(plan, config))

    def test_comm_plan_has_exactly_the_expected_peer_stage_fields(self):
        for num_stages, num_microbatches in SIZES:
            plan = F.canonical_comm_plan(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual([], F.oracle_check_peer_stage_fields(plan))

    def test_comm_plan_has_exactly_the_expected_number_of_comm_nodes(self):
        for num_stages, num_microbatches in SIZES:
            plan = F.canonical_comm_plan(num_stages, num_microbatches)
            found = sum(1 for seq in plan.stages for n in seq if n.op.is_communication())
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual(
                    F.expected_comm_node_count(num_stages, num_microbatches), found
                )

    def test_single_stage_plan_has_no_comm_nodes_at_all(self):
        # num_stages == 1 时整个模型只有一段，F → BW 是同 stage 的边，一个通信节点都不该有。
        for num_microbatches in (1, 2, 8):
            plan = F.canonical_comm_plan(1, num_microbatches)
            with self.subTest(M=num_microbatches):
                self.assertEqual(
                    [], [n for seq in plan.stages for n in seq if n.op.is_communication()]
                )

    def test_timed_plan_satisfies_property_8(self):
        for num_stages, num_microbatches in SIZES:
            config = F.make_config(num_stages, num_microbatches)
            plan = F._naive_times(
                F.canonical_compute_plan(num_stages, num_microbatches), config
            )
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual([], F.oracle_check_p8_times(plan, config))

    def test_timed_comm_plan_satisfies_property_8(self):
        """性质 8 对通信节点的那几条要求**是能被满足的**。

        这一条不是走形式。按决策表 4.12，我在性质 8 里新加了「通信节点也必须有时间、
        时长取 `cost_comm`」。加一条谁都满足不了的断言，比不加更糟——那会把 `impl-a`
        永远钉在红的上面，而它怎么改都没用。所以这里拿一份**带收发节点的**合法计划、
        配上裁判自己算的时间，证明这几条凑在一起是自洽的。
        """
        for num_stages, num_microbatches in SIZES:
            config = F.make_config(num_stages, num_microbatches)
            plan = F._naive_times(
                F.canonical_comm_plan(num_stages, num_microbatches), config
            )
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual([], F.oracle_check_p8_times(plan, config))


class TestEveryMutantReallyBreaksItsProperty(unittest.TestCase):
    """每个反例都要真的破坏它声称的那条性质，而且只坏在声称的地方。"""

    def test_mutant_breaks_the_property_it_claims(self):
        for mutant in F.MUTANTS:
            label, check = F.ORACLE_PROPERTIES[mutant.prop]
            with self.subTest(mutant=mutant.name, prop=mutant.prop, label=label):
                problems = check(mutant.plan, mutant.config)
                self.assertNotEqual(
                    [],
                    problems,
                    "反例 %s 声称破坏性质 %d（%s），但裁判自己的判定说它没坏。"
                    "这条反例是废的，要么改构造，要么改判定。" % (mutant.name, mutant.prop, label),
                )

    def test_mutant_leaves_the_properties_it_claims_clean(self):
        for mutant in F.MUTANTS:
            for prop in mutant.still_clean:
                label, check = F.ORACLE_PROPERTIES[prop]
                with self.subTest(mutant=mutant.name, clean_prop=prop, label=label):
                    self.assertEqual(
                        [],
                        check(mutant.plan, mutant.config),
                        "反例 %s 说性质 %d（%s）还成立，实际上它也破了。"
                        "那这条反例就不是只坏一处。" % (mutant.name, prop, label),
                    )

    def test_subtle_mutants_only_moved_nodes_around(self):
        for mutant in F.MUTANTS:
            if mutant.same_multiset_as is None:
                continue
            with self.subTest(mutant=mutant.name):
                self.assertEqual(
                    F._node_multiset(mutant.same_multiset_as),
                    F._node_multiset(mutant.plan),
                    "反例 %s 说自己只是把节点换了位置，但节点的多重集变了。" % mutant.name,
                )

    def test_every_property_has_an_obvious_and_a_subtle_mutant(self):
        # 卡要求「每条性质至少两个反例：一个明显坏的，一个刚好坏一点的」。
        # 性质 8 是 pass 3 算出来的时间，不是输入的形状，它的两个反例在 TIME_MUTANTS 里。
        for prop in F.SHAPE_PROPERTY_IDS:
            kinds = {m.severity for m in F.MUTANTS if m.prop == prop}
            with self.subTest(prop=prop):
                self.assertIn("明显坏", kinds)
                self.assertIn("刚好坏一点", kinds)

    def test_property_8_has_an_obvious_and_a_subtle_mutant(self):
        kinds = {row[1] for row in F.TIME_MUTANTS}
        self.assertIn("明显坏", kinds)
        self.assertIn("刚好坏一点", kinds)


class TestTimeMutants(unittest.TestCase):
    """性质 8 的两个反例：pass 3 算错时间的两种典型错法，裁判都要量得出来。"""

    def test_time_mutants_are_caught(self):
        for name, severity, plan, config, broken, catches in F.TIME_MUTANTS:
            with self.subTest(mutant=name, severity=severity):
                self.assertNotEqual([], F.oracle_check_p8_times(plan, config), broken)

    def test_duration_check_is_what_catches_all_zero_times(self):
        """性质 8 为什么必须连时长一起量。

        单 stage 的时候整张图没有跨 stage 的边，`start >= 前驱的 end` 在「时间一律填 0」
        下处处成立（0 >= 0），**只有**量时长才抓得住。多 stage 的时候 `cost_comm` 非零，
        次序那一侧顺带就能抓到，所以这个洞只在单 stage 上露出来——但单 stage 正是
        `num_stages == 1` 这个必须支持的边界，漏不起。
        """
        config = F.make_config(1, 8)
        plan = F.canonical_compute_plan(1, 8)
        for seq in plan.stages:
            for node in seq:
                node.start_time = 0.0
                node.end_time = 0.0
        # 不量时长：次序这一侧全都成立，所以放它过去。
        self.assertEqual([], F.oracle_check_p8_times(plan, config, check_duration=False))
        # 量时长：当场抓住。
        self.assertNotEqual([], F.oracle_check_p8_times(plan, config, check_duration=True))


class TestCommDeadlockMutants(unittest.TestCase):
    """通信造成的循环等待那两个反例（原性质 7，按 12.3a 并进性质 4）。"""

    def _stripped(self, plan):
        from flexsched.graph import Plan

        return Plan(
            num_stages=plan.num_stages,
            num_microbatches=plan.num_microbatches,
            num_layer_groups=plan.num_layer_groups,
            produced_by="oracle_selfcheck_stripped",
            stages=[[n for n in seq if n.op.is_computation()] for seq in plan.stages],
        )

    def test_they_are_acyclic_without_comm_nodes(self):
        """去掉收发之后无环 —— 所以环**完全来自收发节点的位置**。

        这一条是那两个反例的全部意义：只有把通信那条边连到**消费者**（12.3a）才看得见
        它们。连到 `RECV` 节点、或者干脆不建通信边的实现，都会放它们过去。
        """
        for mutant in F.MUTANTS:
            if "非阻塞下" not in mutant.name:
                continue
            with self.subTest(mutant=mutant.name):
                self.assertEqual(
                    [],
                    F.oracle_check_p4_dependencies(self._stripped(mutant.plan)),
                    "这条反例去掉收发之后还成环，那它证明不了通信那条边连对了没有。",
                )

    def test_the_retired_counterexample_is_now_a_legal_plan(self):
        """那个**退役**的反例现在是正例，而且旧边会把它判红 —— 一条测试钉两件事。

        1. 新边（`SEND → 消费者`）在它上面**不报环**：它在非阻塞下真的能跑，所以当初那条
           「检查器必须拦住它」的断言会在**正确**实现上变红——退役是对的。
        2. 旧边（`SEND → RECV 节点`）在它上面**报环**：这就是 12.3a 要搬家的理由。旧边凭空
           多一条依赖（`RECV` 只是 post，根本不需要对端先 send，12.1 表第 2 行），于是把
           能跑的计划判红。

        第一次尝试写这条时我用的是合法底板 `canonical_comm_plan(2,2)`，它在旧边下**也**
        不报环——因为底板把 `RECV` 紧贴消费者、`SEND` 紧贴生产者，两种边恰好一致。
        误报只在「`RECV` 离消费者很远」的形状上露出来，而退役的那个反例正是这种形状。
        """
        plan = F.retired_deadlock_plan_now_legal()
        self.assertEqual(
            [],
            F.oracle_check_p4_dependencies(plan),
            "新边在这份计划上报了环，但它在非阻塞下是能跑的。",
        )
        self.assertTrue(
            F.cycle_with_old_comm_edge(plan),
            "旧边在这份计划上没有报环，那 12.3a 那次边搬家就少了一个存在理由；"
            "请回头核对 12.1 表第 2 行和 12.3a。",
        )

    def test_the_retired_plan_also_passes_every_other_shape_property(self):
        """退役那份计划是**全面**合法的，不只是无环——不然上面那条说明不了什么。"""
        plan = F.retired_deadlock_plan_now_legal()
        config = F.make_config(2, 1)
        for prop in F.SHAPE_PROPERTY_IDS:
            label, check = F.ORACLE_PROPERTIES[prop]
            with self.subTest(prop=prop, label=label):
                self.assertEqual([], check(plan, config))


class TestDeltaFixture(unittest.TestCase):
    """δ 参数化 fixture 的自检（卡 004 第 5 件）。不碰被测代码。"""

    #: 卡要扫的 δ。每个 δ 的 `m` 必须跟着走，见 `min_microbatches_for_delta`。
    DELTAS = (1, 2, 3, 4, 5, 8)
    STAGES = (2, 3, 4, 8)

    def test_grid_condition_is_a_hard_assertion_not_a_comment(self):
        """`m < δ(S-1)+1` 必须当场报错。

        理由不是「怕忘了检查」，是**没有哪一层会替你检查**：规则 3 只要求向量非增，而钳位
        **保持非增**，所以钳位后的向量照样通得过 `validate_launch_counts`——而它的 δ 已经
        不是你要的那个了（决策表 4.18 的病例，技术方案 12.7 第 1 条）。
        """
        for num_stages in self.STAGES:
            for delta in self.DELTAS:
                need = F.min_microbatches_for_delta(num_stages, delta)
                if need <= 1:
                    continue
                with self.subTest(S=num_stages, delta=delta, m=need - 1):
                    with self.assertRaises(ValueError):
                        F.canonical_delta_plan(num_stages, need - 1, delta)

    def test_clamping_really_does_pass_validation_silently(self):
        """把上面那条的理由钉成事实：钳位后的向量**真的**能过校验。

        这一条调的是主干的 `validate_launch_counts`（跑它可以，读它不行）。它绿，就说明
        「校验层拦不住」不是我的推测。
        """
        from flexsched import validate_launch_counts

        num_stages, delta, m = 4, 5, 8
        raw = [delta * (num_stages - 1 - r) + 1 for r in range(num_stages)]
        clamped = tuple(min(x, m) for x in raw)
        config = F.make_config(num_stages, m)
        self.assertEqual([16, 11, 6, 1], raw)
        self.assertEqual((8, 8, 6, 1), clamped)
        # 原始向量越界，会被拦
        with self.assertRaises(ValueError):
            validate_launch_counts(config, tuple(raw))
        # 钳位后的通过了 —— 而它的实际 δ 是 [0, 2, 5]，不是 5
        validate_launch_counts(config, clamped)
        self.assertEqual(
            [0, 2, 5], [clamped[r] - clamped[r + 1] for r in range(num_stages - 1)]
        )

    def test_the_plan_really_has_the_delta_we_asked_for(self):
        """**从产出物反推** δ 再断言（决策表 4.18a：中间有变换时，权威是产出物）。"""
        for num_stages in self.STAGES:
            for delta in self.DELTAS:
                m = F.min_microbatches_for_delta(num_stages, delta)
                for num_microbatches in (m, m + 3):
                    plan = F.canonical_delta_plan(num_stages, num_microbatches, delta)
                    with self.subTest(S=num_stages, delta=delta, M=num_microbatches):
                        self.assertEqual(
                            F.launch_counts_for_delta(num_stages, num_microbatches, delta),
                            F.derive_launch_counts_from_plan(plan),
                        )
                        self.assertEqual(
                            tuple([delta] * (num_stages - 1)),
                            F.derive_deltas_from_plan(plan),
                        )

    def test_delta_plans_satisfy_the_shape_properties(self):
        for num_stages in self.STAGES:
            for delta in self.DELTAS:
                m = F.min_microbatches_for_delta(num_stages, delta)
                plan = F.canonical_delta_plan(num_stages, m, delta)
                config = F.make_config(num_stages, m)
                for prop in F.SHAPE_PROPERTY_IDS:
                    label, check = F.ORACLE_PROPERTIES[prop]
                    with self.subTest(S=num_stages, delta=delta, prop=prop, label=label):
                        self.assertEqual([], check(plan, config))

    def test_delta_1_agrees_with_the_hand_written_1f1b(self):
        """δ=1 必须和卡 001 手写的那份 1F1B 逐节点一致 —— 两份独立推导对账。

        `canonical_compute_plan` 用的是上游口径 `min(S-1-r, m)`；这里用的是启动数向量
        `min(δ(S-1-r)+1, m) - 1`。`m >= S` 时两者逐项相等（卡 003 验过），而这条测试的
        网格由 `min_microbatches_for_delta(S, 1) = S` 保证 `m >= S`。
        """
        for num_stages in self.STAGES:
            for num_microbatches in (num_stages, num_stages + 4):
                mine = F.canonical_compute_plan(num_stages, num_microbatches)
                delta = F.canonical_delta_plan(num_stages, num_microbatches, 1)
                with self.subTest(S=num_stages, M=num_microbatches):
                    self.assertEqual(F._node_multiset(mine), F._node_multiset(delta))
                    self.assertEqual(
                        [[(n.op.name, n.mb) for n in seq] for seq in mine.stages],
                        [[(n.op.name, n.mb) for n in seq] for seq in delta.stages],
                    )


class TestInflightPeak(unittest.TestCase):
    """第 9 条性质：在飞激活峰值（技术方案 12.4）。这里只自检裁判自己那份推法。"""

    def test_peak_equals_the_launch_count(self):
        """峰值应当恰好等于该 stage 的启动数。

        独立推法：一个 `F` 存下一份激活、对应的 `BW` 消掉一份，所以走一遍列表取最大值。
        而按展开规则，预热段堆到 `w = N-1`，稳态段第一个 `F` 让它到 `N`，之后 `F`/`BW`
        成对、不再升高 —— 所以峰值 = `N`。**这正是 δ 越大越吃显存的原因**（12.4：新的
        约束是显存，不是死锁）。
        """
        for num_stages in (2, 3, 4, 8):
            for delta in (1, 2, 3, 5):
                m = F.min_microbatches_for_delta(num_stages, delta)
                for num_microbatches in (m, m + 2):
                    plan = F.canonical_delta_plan(num_stages, num_microbatches, delta)
                    launch = F.launch_counts_for_delta(num_stages, num_microbatches, delta)
                    with self.subTest(S=num_stages, delta=delta, M=num_microbatches):
                        self.assertEqual(launch, F.oracle_inflight_peak(plan))

    def test_bigger_delta_costs_more_activation_memory(self):
        """δ 越大峰值越高 —— 12.4 那句「新的约束是显存」的可验证形式。"""
        num_stages, num_microbatches = 4, 30
        peaks = [
            F.oracle_inflight_peak(F.canonical_delta_plan(num_stages, num_microbatches, d))[0]
            for d in (1, 2, 3, 5, 8)
        ]
        self.assertEqual(sorted(peaks), peaks)
        self.assertEqual(len(set(peaks)), len(peaks), "不同的 δ 应当给出不同的峰值")


if __name__ == "__main__":
    unittest.main()
