# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""正例回归：手写的合法计划，五个 pass 必须全过、一个都不许抛。

形状是卡要求的 `num_stages ∈ {1, 2, 4}` × `num_microbatches ∈ {1, 2, 8}` 的 1F1B。
**计划是手写的，不调调度器**：调度器是 `impl-b` 的活，可能还不存在；而且拿被测的东西
造正例，正例就跟着实现一起错。

这个文件和反例套是一对，缺一不可：

* 只有反例套 → 一个「见谁都报错」的检查器全过。
* 只有正例套 → 一个「什么都不查」的检查器全过。

还有两条是冲着「假阳性」去的。接口文档第 9 节记着 zero-bubble 栽的那一跤：检查器和运行
时的 flush 判据不一致，检查器误报，于是他们在 7 个调用点里关掉了 3 个——**包括最朴素的
1F1B**。所以最朴素的 1F1B 必须过，而且 `num_stages == 1`（压根没有通信）和
`num_microbatches == 1`（压根没有流水）这两个边界也必须过。
"""

from __future__ import annotations

import copy
import unittest

import oracle_fixtures as F
import oracle_passes as P

SIZES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


class TestLegalPlansPassAllFivePasses(unittest.TestCase):
    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def test_all_five_passes_accept_a_hand_written_1f1b_plan(self):
        for num_stages, num_microbatches in SIZES:
            with self.subTest(S=num_stages, M=num_microbatches):
                plan = F.canonical_compute_plan(num_stages, num_microbatches)
                config = F.make_config(num_stages, num_microbatches)
                P.run_pipeline(plan, config)

    def test_each_pass_accepts_it_one_at_a_time(self):
        """一个一个跑，这样哪个 pass 不干了一眼看得出，不用从一条长链里猜。"""
        for num_stages, num_microbatches in SIZES:
            config = F.make_config(num_stages, num_microbatches)
            plan = F.canonical_compute_plan(num_stages, num_microbatches)
            for name in P.PASS_NAMES:
                with self.subTest(S=num_stages, M=num_microbatches, pass_name=name):
                    plan = P.run_pass(name, plan, config)

    def test_the_plainest_1f1b_is_not_a_false_positive(self):
        # 单独点名：num_stages == 1（没有通信）、num_microbatches == 1（没有流水）。
        for num_stages, num_microbatches in ((1, 1), (1, 8), (4, 1)):
            with self.subTest(S=num_stages, M=num_microbatches):
                P.run_pipeline(
                    F.canonical_compute_plan(num_stages, num_microbatches),
                    F.make_config(num_stages, num_microbatches),
                )

    def test_passes_do_not_depend_on_being_run_twice_or_on_shared_state(self):
        """同一份计划跑两遍，第二遍也得过。

        抓住把状态存在模块级变量里的实现（例如 `comm_pair_id` 的计数器不复位），
        那种实现在一个进程里连着处理两份计划就会串味。
        """
        for num_stages, num_microbatches in ((2, 2), (4, 8)):
            config = F.make_config(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches):
                first = P.run_pipeline(
                    F.canonical_compute_plan(num_stages, num_microbatches), config
                )
                second = P.run_pipeline(
                    F.canonical_compute_plan(num_stages, num_microbatches), config
                )
                self.assertEqual(
                    [len(s) for s in first.stages], [len(s) for s in second.stages]
                )
                for prop in F.SHAPE_PROPERTY_IDS:
                    label, check = F.ORACLE_PROPERTIES[prop]
                    self.assertEqual([], check(second, config), label)

    def test_passes_do_not_mutate_the_config(self):
        """`GraphConfig` 是 frozen 的，但元组里的东西和字段值还是该原样不动。"""
        for num_stages, num_microbatches in ((2, 2), (4, 8)):
            config = F.make_config(num_stages, num_microbatches)
            before = copy.deepcopy(config)
            with self.subTest(S=num_stages, M=num_microbatches):
                P.run_pipeline(
                    F.canonical_compute_plan(num_stages, num_microbatches), config
                )
                self.assertEqual(before, config)


if __name__ == "__main__":
    unittest.main()
