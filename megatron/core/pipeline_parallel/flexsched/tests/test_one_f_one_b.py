# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`1f1b` 的启动数向量，以及它和上游 `num_warmup_microbatches` 的关系。

上游那条公式在基点提交的 `megatron/core/pipeline_parallel/schedules.py:2353-2354`：

    num_warmup_microbatches = p2p_communicator.total_stages - p2p_communicator.current_stage - 1
    num_warmup_microbatches = min(num_warmup_microbatches, num_microbatches)

`total_stages` 就是 `pp_size`，`current_stage` 就是 `pp_rank`，所以第一行就是
`pp_size - pp_rank - 1`。第二行是钳位，`m < S` 时两边会差 1，见下面那条测试。
"""

from __future__ import annotations

import unittest

from flexsched.expander import validate_launch_counts
from flexsched.graph import GraphConfig, OpType
from flexsched.registry import build_plan, get_scheduler
from flexsched.schedulers.one_f_one_b import OneFOneB, OneFOneBOptions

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
    return tuple(OneFOneB().launch_counts(config, OneFOneBOptions()))


class TestLaunchCounts(unittest.TestCase):
    def test_matches_the_definition(self) -> None:
        """``launch[r] = min(S - r, m)``，整个矩阵逐项核对。"""
        for num_stages in STAGE_COUNTS:
            for num_microbatches in MICROBATCH_COUNTS:
                with self.subTest(S=num_stages, m=num_microbatches):
                    self.assertEqual(
                        launch_for(num_stages, num_microbatches),
                        tuple(
                            min(num_stages - stage, num_microbatches)
                            for stage in range(num_stages)
                        ),
                    )

    def test_vector_is_always_valid(self) -> None:
        """整个矩阵里算出来的向量都要过得了那三条规则。"""
        for num_stages in STAGE_COUNTS:
            for num_microbatches in MICROBATCH_COUNTS:
                with self.subTest(S=num_stages, m=num_microbatches):
                    config = make_config(num_stages, num_microbatches)
                    validate_launch_counts(config, launch_for(num_stages, num_microbatches))

    def test_three_stages_is_three_two_one(self) -> None:
        """S=3 时是 {3,2,1}，逐级差 δ=1——这就是 1F1B 的定义。"""
        launch = launch_for(3, 8)
        self.assertEqual(launch, (3, 2, 1))
        deltas = [launch[r] - launch[r + 1] for r in range(len(launch) - 1)]
        self.assertEqual(deltas, [1, 1])

    def test_delta_is_one_whenever_nothing_is_truncated(self) -> None:
        for num_stages in STAGE_COUNTS:
            launch = launch_for(num_stages, 16)
            with self.subTest(S=num_stages):
                deltas = [launch[r] - launch[r + 1] for r in range(len(launch) - 1)]
                self.assertEqual(deltas, [1] * (num_stages - 1))

    def test_last_stage_never_warms_up(self) -> None:
        for num_stages in STAGE_COUNTS:
            for num_microbatches in MICROBATCH_COUNTS:
                with self.subTest(S=num_stages, m=num_microbatches):
                    self.assertEqual(launch_for(num_stages, num_microbatches)[-1], 1)

    def test_truncated_boundary(self) -> None:
        """S=4、m=2：截断造出相邻相等项 {2,2,2,1}。"""
        self.assertEqual(launch_for(4, 2), (2, 2, 2, 1))


class TestAgainstUpstream(unittest.TestCase):
    """和上游非交错 1F1B 的 `num_warmup_microbatches` 对照。"""

    @staticmethod
    def upstream_unclamped(num_stages: int, stage: int) -> int:
        """上游 schedules.py:2353：`pp_size - pp_rank - 1`。"""
        return num_stages - stage - 1

    @staticmethod
    def upstream_clamped(num_stages: int, stage: int, num_microbatches: int) -> int:
        """上游 schedules.py:2354 再钳一次：`min(上面那个, m)`。"""
        return min(num_stages - stage - 1, num_microbatches)

    def test_vector_minus_one_equals_upstream_when_nothing_is_truncated(self) -> None:
        """`m >= S` 时，向量减 1 和上游那条公式**逐项相等**。

        `m >= S` 就是"m 足够大"：最大的 `S - r` 出现在 r=0 处，等于 S。
        """
        for num_stages in STAGE_COUNTS:
            for num_microbatches in MICROBATCH_COUNTS:
                if num_microbatches < num_stages:
                    continue
                launch = launch_for(num_stages, num_microbatches)
                with self.subTest(S=num_stages, m=num_microbatches):
                    self.assertEqual(
                        [value - 1 for value in launch],
                        [self.upstream_unclamped(num_stages, r) for r in range(num_stages)],
                    )
                    self.assertEqual(
                        [value - 1 for value in launch],
                        [
                            self.upstream_clamped(num_stages, r, num_microbatches)
                            for r in range(num_stages)
                        ],
                    )

    def test_known_case_three_stages(self) -> None:
        """S=3：向量 {3,2,1}，减 1 得 {2,1,0}。"""
        self.assertEqual([value - 1 for value in launch_for(3, 8)], [2, 1, 0])
        self.assertEqual([self.upstream_unclamped(3, r) for r in range(3)], [2, 1, 0])

    def test_differs_from_the_upstream_clamp_when_microbatches_are_scarce(self) -> None:
        """`m < S - r` 时我们比上游**少预热一个**，这是本项目口径使然，不是 bug。

        我们的规则把向量本身钳在 `m`（`launch[r] <= m`），于是预热段 `w = launch[r] - 1`
        最多 `m - 1`；上游是先算完再把**预热数**钳在 `m`，所以能到 `m`。差别只在"最后一个
        前向跟不跟第一个反向配成一次 1F1B"，F 和 BW 的总数、次序约束两边都一样。
        """
        num_stages, num_microbatches = 4, 2
        launch = launch_for(num_stages, num_microbatches)
        ours = [value - 1 for value in launch]
        upstream = [
            self.upstream_clamped(num_stages, r, num_microbatches) for r in range(num_stages)
        ]
        self.assertEqual(ours, [1, 1, 1, 0])
        self.assertEqual(upstream, [2, 2, 1, 0])
        for stage in range(num_stages):
            if num_microbatches < num_stages - stage:
                self.assertEqual(ours[stage], upstream[stage] - 1)
            else:
                self.assertEqual(ours[stage], upstream[stage])


class TestThroughTheRegistry(unittest.TestCase):
    def test_registered_under_1f1b(self) -> None:
        self.assertEqual(get_scheduler("1f1b").name, "1f1b")

    def test_build_plan_produces_a_full_plan(self) -> None:
        config = make_config(3, 8)
        plan = build_plan("1f1b", config, OneFOneBOptions())
        self.assertEqual(plan.num_stages, 3)
        self.assertEqual(plan.num_microbatches, 8)
        self.assertEqual(plan.num_layer_groups, 3)
        self.assertEqual(plan.produced_by, "1f1b(OneFOneBOptions())")
        for stage, nodes in enumerate(plan.stages):
            self.assertEqual(len([n for n in nodes if n.op is OpType.F]), 8)
            self.assertEqual(len([n for n in nodes if n.op is OpType.BW]), 8)
            self.assertTrue(all(n.layer_group == stage for n in nodes))

    def test_options_is_a_frozen_dataclass_and_not_a_dict(self) -> None:
        """`options` 是每个调度器自己的 dataclass，不是 `**kwargs`、不是字典。"""
        options = OneFOneBOptions()
        self.assertEqual(repr(options), "OneFOneBOptions()")
        self.assertNotIsInstance(options, dict)
        self.assertEqual(options, OneFOneBOptions())

    def test_is_a_pure_function(self) -> None:
        """同样的输入调两次，结果相等。"""
        config = make_config(4, 4)
        first = build_plan("1f1b", config, OneFOneBOptions())
        second = build_plan("1f1b", config, OneFOneBOptions())
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
