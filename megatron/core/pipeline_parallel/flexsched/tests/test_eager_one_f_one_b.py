# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`eager_1f1b` 的启动数向量。

论文 §2.3.1：stage i（**1-indexed**）在预热期启动 ``2 × (S − i) + 1`` 个前向微批。本项目的
向量 0-indexed（``launch[r]`` 就是论文的 ``N_{r+1}``，见 `../docs/接口.md` 第 13 节），代进
`i = r + 1` 得 ``launch[r] = min(2 * (S - r - 1) + 1, m)``。

最硬的一条断言是 `test_three_stages_is_five_three_one`：`S = 3` 得 ``{5, 3, 1}``、`δ = 2`。
"""

from __future__ import annotations

import unittest

from flexsched.expander import validate_launch_counts
from flexsched.graph import GraphConfig, OpType
from flexsched.registry import build_options, build_plan, get_options_cls, get_scheduler
from flexsched.schedulers.eager_one_f_one_b import EagerOneFOneB, EagerOneFOneBOptions

#: 卡上点名要跑的矩阵。
STAGE_COUNTS = (1, 2, 4, 8)
MICROBATCH_COUNTS = (1, 2, 4, 16)


def make_config(num_stages: int, num_microbatches: int) -> GraphConfig:
    return GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=(1.0,) * num_stages,
        cost_b=(2.0,) * num_stages,
        cost_comm=(0.5,) * (num_stages - 1),
        num_layer_groups=num_stages,
    )


def launch_for(num_stages: int, num_microbatches: int) -> tuple[int, ...]:
    config = make_config(num_stages, num_microbatches)
    return tuple(EagerOneFOneB().launch_counts(config, EagerOneFOneBOptions()))


class TestLaunchCounts(unittest.TestCase):
    def test_three_stages_is_five_three_one(self) -> None:
        """论文 §2.3.1 的 Eager-1F1B：`S = 3` 得 ``{5, 3, 1}``，逐级差 `δ = 2`。"""
        launch = launch_for(3, 16)
        self.assertEqual(launch, (5, 3, 1))
        deltas = [launch[r] - launch[r + 1] for r in range(len(launch) - 1)]
        self.assertEqual(deltas, [2, 2])

    def test_matches_the_definition(self) -> None:
        """整个矩阵逐项核对 ``min(2 * (S - r - 1) + 1, m)``。"""
        for num_stages in STAGE_COUNTS:
            for num_microbatches in MICROBATCH_COUNTS:
                with self.subTest(S=num_stages, m=num_microbatches):
                    self.assertEqual(
                        launch_for(num_stages, num_microbatches),
                        tuple(
                            min(2 * (num_stages - stage - 1) + 1, num_microbatches)
                            for stage in range(num_stages)
                        ),
                    )

    def test_vector_is_always_valid(self) -> None:
        """整个矩阵里算出来的向量都要过得了展开器那三条规则。"""
        for num_stages in STAGE_COUNTS:
            for num_microbatches in MICROBATCH_COUNTS:
                with self.subTest(S=num_stages, m=num_microbatches):
                    config = make_config(num_stages, num_microbatches)
                    validate_launch_counts(
                        config, launch_for(num_stages, num_microbatches)
                    )

    def test_shape_rules_hold_item_by_item(self) -> None:
        """不借展开器，自己把三条规则再核对一遍：末项 1、非增、每项在 `[1, m]`。"""
        for num_stages in STAGE_COUNTS:
            for num_microbatches in MICROBATCH_COUNTS:
                with self.subTest(S=num_stages, m=num_microbatches):
                    launch = launch_for(num_stages, num_microbatches)
                    self.assertEqual(len(launch), num_stages)
                    self.assertEqual(launch[-1], 1)
                    for r in range(num_stages - 1):
                        self.assertGreaterEqual(launch[r], launch[r + 1])
                    for value in launch:
                        self.assertIsInstance(value, int)
                        self.assertGreaterEqual(value, 1)
                        self.assertLessEqual(value, num_microbatches)

    def test_delta_is_two_whenever_nothing_is_truncated(self) -> None:
        """`m` 足够大时逐级差恒为 2。"""
        for num_stages in STAGE_COUNTS:
            launch = launch_for(num_stages, 1000)
            with self.subTest(S=num_stages):
                deltas = [launch[r] - launch[r + 1] for r in range(len(launch) - 1)]
                self.assertEqual(deltas, [2] * (num_stages - 1))

    def test_truncation_at_m(self) -> None:
        """`m` 小于原始向量时，逐项钳在 `m`，并**合法地**造出相邻相等项。"""
        # S=4 的原始向量是 {7,5,3,1}。
        self.assertEqual(launch_for(4, 1000), (7, 5, 3, 1))
        self.assertEqual(launch_for(4, 4), (4, 4, 3, 1))
        self.assertEqual(launch_for(4, 2), (2, 2, 2, 1))
        self.assertEqual(launch_for(4, 1), (1, 1, 1, 1))
        # S=8 的原始向量是 {15,13,11,9,7,5,3,1}。
        self.assertEqual(launch_for(8, 1000), (15, 13, 11, 9, 7, 5, 3, 1))
        self.assertEqual(launch_for(8, 4), (4, 4, 4, 4, 4, 4, 3, 1))

    def test_single_stage(self) -> None:
        """`S = 1`：只有一段，不预热。"""
        for num_microbatches in MICROBATCH_COUNTS:
            with self.subTest(m=num_microbatches):
                self.assertEqual(launch_for(1, num_microbatches), (1,))

    def test_warms_up_twice_as_deep_as_1f1b(self) -> None:
        """同一个 `config` 下，每一级的预热段 `launch[r] - 1` 恰好是 `1f1b` 的两倍。

        `1f1b` 的向量是 ``min(S - r, m)``，预热段 ``S - r - 1``；本调度器预热段
        ``2 * (S - r - 1)``。这是 Eager 这个名字的由来：提前把两倍的前向压进流水线。
        """
        for num_stages in STAGE_COUNTS:
            with self.subTest(S=num_stages):
                ours = launch_for(num_stages, 1000)
                for stage in range(num_stages):
                    self.assertEqual(
                        ours[stage] - 1, 2 * ((num_stages - stage) - 1)
                    )


class TestThroughTheRegistry(unittest.TestCase):
    def test_registered_under_eager_1f1b(self) -> None:
        self.assertEqual(get_scheduler("eager_1f1b").name, "eager_1f1b")

    def test_options_cls_is_reachable_by_name(self) -> None:
        """读计划文件的那一层只有名字字符串，靠这条拿到 options 类。"""
        self.assertIs(get_options_cls("eager_1f1b"), EagerOneFOneBOptions)
        self.assertEqual(tuple(EagerOneFOneBOptions.field_names()), ())
        self.assertEqual(build_options("eager_1f1b", {}), EagerOneFOneBOptions())

    def test_build_plan_produces_a_full_plan(self) -> None:
        config = make_config(3, 16)
        plan = build_plan("eager_1f1b", config, EagerOneFOneBOptions())
        self.assertEqual(plan.num_stages, 3)
        self.assertEqual(plan.num_microbatches, 16)
        self.assertEqual(plan.num_layer_groups, 3)
        self.assertEqual(plan.produced_by, "eager_1f1b(EagerOneFOneBOptions())")
        for stage, nodes in enumerate(plan.stages):
            self.assertEqual(len([n for n in nodes if n.op is OpType.F]), 16)
            self.assertEqual(len([n for n in nodes if n.op is OpType.BW]), 16)
            self.assertTrue(all(n.layer_group == stage for n in nodes))

    def test_warmup_segment_matches_the_vector(self) -> None:
        """stage 0 的前 `launch[0] - 1` 个节点必须都是 `F`，第 `launch[0]` 个才轮到稳态。

        这条把"向量"和"铺出来的节点"接上：`S = 3`、`m = 16` 时 `launch[0] = 5`，所以
        stage 0 开头是 4 个 `F`（预热），然后才是 `F`/`BW` 交替。
        """
        plan = build_plan("eager_1f1b", make_config(3, 16), EagerOneFOneBOptions())
        head = [node.op for node in plan.stages[0][:6]]
        self.assertEqual(
            head,
            [OpType.F, OpType.F, OpType.F, OpType.F, OpType.F, OpType.BW],
        )

    def test_is_a_pure_function(self) -> None:
        """同样的输入调两次，结果相等。"""
        config = make_config(4, 8)
        first = build_plan("eager_1f1b", config, EagerOneFOneBOptions())
        second = build_plan("eager_1f1b", config, EagerOneFOneBOptions())
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
