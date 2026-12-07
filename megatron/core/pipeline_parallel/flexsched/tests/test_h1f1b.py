# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`h1f1b` 的启动数向量，论文式 (11)。

    δ_i = N_i − N_{i+1} = 1 + ⌈2·c_i / (f + b)⌉

**本文件最重要的一条断言是 `TestPaperExample.test_paper_example_five_two_one`**：论文
§2.3.1 的算例 ``{5, 2, 1}``。它证明我们实现的是论文里那个 H-1F1B，不是别的东西。

构造（卡 001 第二节给的）：`S = 3`；`c_1`（0-indexed 的 `cost_comm[0]`）落在
``((f+b)/2, f+b]``、`c_2`（`cost_comm[1]`）接近 0。推导：

    N_3 = 1
    δ_2 = 1 + ⌈2·0/(f+b)⌉ = 1                   → N_2 = 2
    2c_1/(f+b) ∈ (1, 2] → ⌈·⌉ = 2 → δ_1 = 3     → N_1 = 5

本文件取 `cost_f = 1.0`、`cost_b = 2.0`，所以 `f + b = 3.0`，那个区间就是 ``(1.5, 3.0]``，
取 `c_1 = 2.0`。`TestPaperExample` 还把区间的两个端点和两侧邻域都试了一遍，这样"落在哪个
区间就得哪个 δ"这件事本身也被把守住，而不是只碰巧对了一个点。
"""

from __future__ import annotations

import unittest

from flexsched.expander import validate_launch_counts
from flexsched.graph import GraphConfig, OpType
from flexsched.registry import build_options, build_plan, get_options_cls, get_scheduler
from flexsched.schedulers.h1f1b import H1F1B, H1F1BOptions, _bottleneck_fb
from flexsched.schedulers.one_f_one_b import OneFOneB, OneFOneBOptions

#: 卡上点名要跑的矩阵。
STAGE_COUNTS = (1, 2, 4, 8)
MICROBATCH_COUNTS = (1, 2, 4, 16)

#: 本文件统一的计算耗时，于是 `f + b == 3.0`。
COST_F = 1.0
COST_B = 2.0
FB = COST_F + COST_B


def make_config(
    num_stages: int,
    num_microbatches: int,
    cost_comm: tuple = None,
    cost_f: tuple = None,
    cost_b: tuple = None,
) -> GraphConfig:
    """`cost_comm` 不给就是全 0（于是 δ 恒为 1，退化成 `1f1b`）。"""
    if cost_comm is None:
        cost_comm = (0.0,) * (num_stages - 1)
    if cost_f is None:
        cost_f = (COST_F,) * num_stages
    if cost_b is None:
        cost_b = (COST_B,) * num_stages
    return GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=cost_f,
        cost_b=cost_b,
        cost_comm=cost_comm,
        num_layer_groups=num_stages,
    )


def launch_for(config: GraphConfig) -> tuple[int, ...]:
    return tuple(H1F1B().launch_counts(config, H1F1BOptions()))


def deltas_of(launch: tuple) -> list:
    return [launch[r] - launch[r + 1] for r in range(len(launch) - 1)]


class TestPaperExample(unittest.TestCase):
    """论文 §2.3.1 的算例。**这一类是本张卡最硬的断言。**"""

    def test_paper_example_five_two_one(self) -> None:
        """`S=3`、`c_1 ∈ ((f+b)/2, f+b]`、`c_2 = 0` → ``{5, 2, 1}``。

        `f + b = 3.0`，所以区间是 `(1.5, 3.0]`，取 `c_1 = 2.0`：
        `2·2.0/3.0 = 1.333…` → `⌈·⌉ = 2` → `δ_1 = 3`；`c_2 = 0` → `δ_2 = 1`。
        """
        config = make_config(3, 16, cost_comm=(2.0, 0.0))
        launch = launch_for(config)
        self.assertEqual(launch, (5, 2, 1))
        # 逐级差就是论文的 δ_1、δ_2。
        self.assertEqual(deltas_of(launch), [3, 1])

    def test_paper_example_holds_across_the_whole_interval(self) -> None:
        """`c_1` 取遍 ``(1.5, 3.0]`` 里好几个值，都得 ``{5, 2, 1}``。

        不是只对一个点成立，而是整条区间——这就是式 (11) 那个 `⌈·⌉` 的含义。
        """
        for c1 in (1.5000001, 1.75, 2.0, 2.5, 2.9999999, 3.0):
            with self.subTest(c1=c1):
                config = make_config(3, 16, cost_comm=(c1, 0.0))
                self.assertEqual(launch_for(config), (5, 2, 1))

    def test_just_outside_the_interval_gives_the_next_delta(self) -> None:
        """区间两侧各差一个 δ，说明实现的是 `⌈2c/(f+b)⌉` 而不是别的近似。

        - `c_1 = 1.5`（下端点，`2c/(f+b) = 1.0` 整好）→ `⌈·⌉ = 1` → `δ_1 = 2` → ``{4,2,1}``
        - `c_1 = 3.1`（略高于上端点，比值 `2.0667`）→ `⌈·⌉ = 3` → `δ_1 = 4` → ``{6,2,1}``
        """
        self.assertEqual(launch_for(make_config(3, 16, cost_comm=(1.5, 0.0))), (4, 2, 1))
        self.assertEqual(launch_for(make_config(3, 16, cost_comm=(3.1, 0.0))), (6, 2, 1))

    def test_paper_example_through_the_registry(self) -> None:
        """同一个算例走注册表再过一遍，顺手核对 `produced_by`。"""
        config = make_config(3, 16, cost_comm=(2.0, 0.0))
        plan = build_plan("h1f1b", config, H1F1BOptions())
        self.assertEqual(plan.produced_by, "h1f1b(H1F1BOptions())")
        # stage 0 的 launch 是 5，所以预热段有 4 个 F，第 5 个 F 之后才轮到第一个 BW。
        head = [node.op for node in plan.stages[0][:6]]
        self.assertEqual(head, [OpType.F] * 5 + [OpType.BW])
        # stage 1 的 launch 是 2，所以只有 1 个 F 预热。
        self.assertEqual(
            [node.op for node in plan.stages[1][:3]], [OpType.F, OpType.F, OpType.BW]
        )


class TestDegeneratesToOneFOneB(unittest.TestCase):
    """`cost_comm` 全 0 时 δ 恒为 1，向量就是 ``{S, S-1, …, 1}``——和 `1f1b` 一模一样。"""

    def test_zero_comm_gives_the_1f1b_vector(self) -> None:
        for num_stages in STAGE_COUNTS:
            for num_microbatches in MICROBATCH_COUNTS:
                with self.subTest(S=num_stages, m=num_microbatches):
                    config = make_config(num_stages, num_microbatches)
                    launch = launch_for(config)
                    self.assertEqual(
                        launch,
                        tuple(
                            min(num_stages - stage, num_microbatches)
                            for stage in range(num_stages)
                        ),
                    )

    def test_zero_comm_equals_the_1f1b_scheduler_itself(self) -> None:
        """不只是"公式一样"，是和 `1f1b` 调度器的实际输出逐项相等。"""
        for num_stages in STAGE_COUNTS:
            for num_microbatches in MICROBATCH_COUNTS:
                with self.subTest(S=num_stages, m=num_microbatches):
                    config = make_config(num_stages, num_microbatches)
                    self.assertEqual(
                        launch_for(config),
                        tuple(OneFOneB().launch_counts(config, OneFOneBOptions())),
                    )

    def test_zero_comm_delta_is_one(self) -> None:
        for num_stages in STAGE_COUNTS:
            with self.subTest(S=num_stages):
                launch = launch_for(make_config(num_stages, 1000))
                self.assertEqual(deltas_of(launch), [1] * (num_stages - 1))


class TestCommCostDrivesDelta(unittest.TestCase):
    def test_bigger_comm_cost_gives_bigger_delta(self) -> None:
        """`c` 越大 δ 越大，而且就是 `1 + ⌈2c/(f+b)⌉`。`f + b = 3.0`。"""
        cases = (
            (0.0, 1),  # ⌈0⌉ = 0
            (0.5, 2),  # ⌈0.333⌉ = 1
            (1.5, 2),  # ⌈1.0⌉ = 1
            (2.0, 3),  # ⌈1.333⌉ = 2
            (3.0, 3),  # ⌈2.0⌉ = 2
            (15.0, 11),  # ⌈10.0⌉ = 10
            (150.0, 101),  # ⌈100.0⌉ = 100
        )
        for cost_comm, expected_delta in cases:
            with self.subTest(c=cost_comm):
                config = make_config(2, 1000, cost_comm=(cost_comm,))
                launch = launch_for(config)
                self.assertEqual(launch, (1 + expected_delta, 1))
                self.assertEqual(deltas_of(launch), [expected_delta])

    def test_delta_is_monotone_in_the_comm_cost(self) -> None:
        previous = 0
        for cost_comm in (0.0, 0.1, 1.0, 2.0, 5.0, 10.0, 100.0):
            with self.subTest(c=cost_comm):
                launch = launch_for(make_config(2, 10000, cost_comm=(cost_comm,)))
                delta = launch[0] - launch[1]
                self.assertGreaterEqual(delta, previous)
                previous = delta

    def test_per_link_comm_costs_give_per_link_deltas(self) -> None:
        """**逐链路**：三条链路三个不同的 `c`，得出三个不同的 δ。

        这条证明我们真的是按 `cost_comm[r]` 一条一条算的，不是拿一个数糊的。
        `f + b = 3.0`，`cost_comm = (0.0, 2.0, 15.0)`：

            δ_0 = 1 + ⌈0⌉      = 1
            δ_1 = 1 + ⌈1.333⌉  = 3
            δ_2 = 1 + ⌈10.0⌉   = 11

        从后往前：`launch[3] = 1`、`launch[2] = 12`、`launch[1] = 15`、`launch[0] = 16`。
        """
        config = make_config(4, 32, cost_comm=(0.0, 2.0, 15.0))
        launch = launch_for(config)
        self.assertEqual(launch, (16, 15, 12, 1))
        self.assertEqual(deltas_of(launch), [1, 3, 11])
        # 三个 δ 互不相同——拿单个 float 糊的实现不可能通过这一条。
        self.assertEqual(len(set(deltas_of(launch))), 3)

    def test_a_slow_link_only_moves_its_own_level(self) -> None:
        """把一条链路改慢，只有它那一级的 δ 变，别的级一字不动。"""
        base = launch_for(make_config(4, 1000, cost_comm=(0.0, 0.0, 0.0)))
        self.assertEqual(deltas_of(base), [1, 1, 1])
        slowed = launch_for(make_config(4, 1000, cost_comm=(0.0, 30.0, 0.0)))
        self.assertEqual(deltas_of(slowed), [1, 21, 1])


class TestBottleneckDenominator(unittest.TestCase):
    """分母取"各 stage 中 `cost_f[s] + cost_b[s]` 的最大值"（论文 §4.2.4 的读法）。"""

    def test_picks_the_maximum_over_stages(self) -> None:
        config = make_config(
            3, 16, cost_f=(1.0, 5.0, 1.0), cost_b=(2.0, 5.0, 2.0)
        )
        self.assertEqual(_bottleneck_fb(config), 10.0)

    def test_denominator_is_the_bottleneck_not_the_first_stage(self) -> None:
        """同一个 `cost_comm`，换个瓶颈段就换一个 δ——证明分母真的是全局最大值。

        `cost_f = (1,5,1)`、`cost_b = (2,5,2)` → `f + b = 10.0`；`c_1 = 2.0` →
        `2·2/10 = 0.4` → `⌈·⌉ = 1` → `δ_1 = 2` → ``{4, 2, 1}``。
        若分母误取 stage 0 自己的 `1+2 = 3`，就会得 ``{5, 2, 1}``。
        """
        heterogeneous = make_config(
            3, 16, cost_comm=(2.0, 0.0), cost_f=(1.0, 5.0, 1.0), cost_b=(2.0, 5.0, 2.0)
        )
        self.assertEqual(launch_for(heterogeneous), (4, 2, 1))
        homogeneous = make_config(3, 16, cost_comm=(2.0, 0.0))
        self.assertEqual(launch_for(homogeneous), (5, 2, 1))

    def test_non_positive_denominator_is_rejected(self) -> None:
        """`f + b <= 0` 时式 (11) 的分母没有意义，报错而不是硬算。

        `GraphConfig` 只校验长度、不校验取值（接口文档第 6 节），所以这一关在这里把。
        """
        config = make_config(
            2, 4, cost_comm=(1.0,), cost_f=(0.0, 0.0), cost_b=(0.0, 0.0)
        )
        with self.assertRaises(ValueError) as caught:
            launch_for(config)
        self.assertIn("cost_f", str(caught.exception))

    def test_single_stage_needs_no_denominator(self) -> None:
        """`S = 1` 没有链路，所以也不需要分母：全 0 的计算耗时也照样给 ``(1,)``。"""
        config = make_config(1, 4, cost_f=(0.0,), cost_b=(0.0,))
        self.assertEqual(launch_for(config), (1,))


class TestVectorRules(unittest.TestCase):
    def test_vector_is_always_valid(self) -> None:
        """一堆 `cost_comm` 形状 × 整个 `S`/`m` 矩阵，向量都要过得了那三条规则。"""
        for num_stages in STAGE_COUNTS:
            for num_microbatches in MICROBATCH_COUNTS:
                for name, maker in (
                    ("zero", lambda n: (0.0,) * n),
                    ("small", lambda n: (0.3,) * n),
                    ("big", lambda n: (12.0,) * n),
                    ("ramp", lambda n: tuple(1.7 * i for i in range(n))),
                ):
                    with self.subTest(S=num_stages, m=num_microbatches, comm=name):
                        config = make_config(
                            num_stages,
                            num_microbatches,
                            cost_comm=maker(num_stages - 1),
                        )
                        launch = launch_for(config)
                        validate_launch_counts(config, launch)
                        self.assertEqual(len(launch), num_stages)
                        self.assertEqual(launch[-1], 1)
                        for value in launch:
                            self.assertIsInstance(value, int)
                            self.assertGreaterEqual(value, 1)
                            self.assertLessEqual(value, num_microbatches)
                        for r in range(num_stages - 1):
                            self.assertGreaterEqual(launch[r], launch[r + 1])

    def test_truncation_at_m(self) -> None:
        """`m` 小于原始向量时逐项钳在 `m`。原始向量是 ``{16, 15, 12, 1}``。"""
        raw = launch_for(make_config(4, 1000, cost_comm=(0.0, 2.0, 15.0)))
        self.assertEqual(raw, (16, 15, 12, 1))
        self.assertEqual(
            launch_for(make_config(4, 12, cost_comm=(0.0, 2.0, 15.0))), (12, 12, 12, 1)
        )
        self.assertEqual(
            launch_for(make_config(4, 4, cost_comm=(0.0, 2.0, 15.0))), (4, 4, 4, 1)
        )
        self.assertEqual(
            launch_for(make_config(4, 1, cost_comm=(0.0, 2.0, 15.0))), (1, 1, 1, 1)
        )


class TestThroughTheRegistry(unittest.TestCase):
    def test_registered_under_h1f1b(self) -> None:
        self.assertEqual(get_scheduler("h1f1b").name, "h1f1b")

    def test_options_cls_is_reachable_by_name(self) -> None:
        self.assertIs(get_options_cls("h1f1b"), H1F1BOptions)
        self.assertEqual(tuple(H1F1BOptions.field_names()), ())
        self.assertEqual(build_options("h1f1b", {}), H1F1BOptions())

    def test_build_plan_produces_a_full_plan(self) -> None:
        config = make_config(3, 16, cost_comm=(2.0, 0.0))
        plan = build_plan("h1f1b", config, H1F1BOptions())
        self.assertEqual(plan.num_stages, 3)
        self.assertEqual(plan.num_microbatches, 16)
        self.assertEqual(plan.num_layer_groups, 3)
        for stage, nodes in enumerate(plan.stages):
            self.assertEqual(len([n for n in nodes if n.op is OpType.F]), 16)
            self.assertEqual(len([n for n in nodes if n.op is OpType.BW]), 16)
            self.assertTrue(all(n.layer_group == stage for n in nodes))

    def test_is_a_pure_function(self) -> None:
        config = make_config(4, 32, cost_comm=(0.0, 2.0, 15.0))
        first = build_plan("h1f1b", config, H1F1BOptions())
        second = build_plan("h1f1b", config, H1F1BOptions())
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
