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
            for prop in range(1, 8):
                label, check = F.ORACLE_PROPERTIES[prop]
                with self.subTest(S=num_stages, M=num_microbatches, prop=prop, label=label):
                    self.assertEqual([], check(plan, config))

    def test_comm_plan_satisfies_properties_1_to_7(self):
        for num_stages, num_microbatches in SIZES:
            plan = F.canonical_comm_plan(num_stages, num_microbatches)
            config = F.make_config(num_stages, num_microbatches)
            for prop in range(1, 8):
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
        for prop in range(1, 8):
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


class TestDeadlockMutantsNeedPass5(unittest.TestCase):
    """死锁那两个反例，去掉收发节点之后计算部分是无环的——所以只有 pass 5 能抓。"""

    def test_deadlock_mutants_are_acyclic_without_comm_nodes(self):
        from flexsched.graph import Plan

        for mutant in F.MUTANTS:
            if mutant.prop != 7:
                continue
            stripped = Plan(
                num_stages=mutant.plan.num_stages,
                num_microbatches=mutant.plan.num_microbatches,
                num_layer_groups=mutant.plan.num_layer_groups,
                produced_by="oracle_selfcheck_stripped",
                stages=[
                    [n for n in seq if n.op.is_computation()] for seq in mutant.plan.stages
                ],
            )
            with self.subTest(mutant=mutant.name):
                self.assertEqual(
                    [],
                    F.oracle_check_p4_dependencies(stripped),
                    "这条死锁反例去掉收发之后还成环，那 pass 3 就能抓它，"
                    "它证明不了 pass 5 有没有在干活。",
                )


if __name__ == "__main__":
    unittest.main()
