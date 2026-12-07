# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""δ 扫描：非阻塞改造的首要验收（技术方案 12.7 第 1 条）。

δ 是相邻两段启动数之差（`共用事实.md` 第 3 节）。**改造前 δ≥3 一律死锁**（阻塞模型下
一批是会合点）；非阻塞之后应当全部通过。这个文件就是那条验收，**真的扫，不假定**。

网格：δ∈{1,2,3,4,5,8} × S∈{2,3,4} × m∈{8,16,32}。

两条断言把"我以为在测 δ=5，其实不是"这个坑钉死（决策表 4.18）
--------------------------------------------------------------

启动数向量是 `N_i = δ·(S-1-i) + 1`，所以最大那一项是 `δ·(S-1) + 1`，于是**网格条件是
`m >= δ·(S-1) + 1`**，不满足就跳过。为什么必须显式断言而不是写个注释：

* 原始向量越界会被 `validate_launch_counts` 拦住（规则 4）；
* **但钳到 `m` 以内的那一份会静默通过**，因为规则 3 只要求**非增**，而钳位保持非增
  （"非增而不是严格递减"是为了支持 `S>m` 做的放宽，见 `docs/接口.md` 第 13 节）；
* 于是 δ 被悄悄改掉，扫了等于没扫，还会给出"全部通过"的假证据。
  实测：`[16,11,6,1]` 配 `m=8` 被拦，而钳位后的 `[8,8,6,1]` 通过，它的实际 δ 是
  `(0, 2, 5)` —— 见 `ClampingTrapTest`。

所以除了网格条件，还要**从产出的计划反推实际 δ 再断言**：每个 stage 的在飞激活峰值
恰好等于它的启动数（见 `in_flight_activation_peaks` 的说明），所以
`δ_i = 峰值_i − 峰值_{i+1}`。**这是从产出物反推，不是相信自己传进去的那个向量。**
"""

from __future__ import annotations

import unittest

from flexsched import GraphConfig, build_options, build_plan, validate_launch_counts
from flexsched.passes import in_flight_activation_peaks, run_passes

DELTAS = (1, 2, 3, 4, 5, 8)
STAGES = (2, 3, 4)
MICROBATCHES = (8, 16, 32)


def launch_for(delta: int, num_stages: int):
    """`N_i = δ·(S-1-i) + 1`：最后一段是 1，往上每段多 δ 个。"""
    return tuple(delta * (num_stages - 1 - index) + 1 for index in range(num_stages))


def min_microbatches(delta: int, num_stages: int) -> int:
    """要让向量不被钳位，`m` 至少得这么大：`δ·(S-1) + 1`。"""
    return delta * (num_stages - 1) + 1


def config_for(num_stages: int, num_microbatches: int) -> GraphConfig:
    return GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=(1.0,) * num_stages,
        cost_b=(2.0,) * num_stages,
        cost_comm=(0.5,) * (num_stages - 1),
        num_layer_groups=num_stages,
    )


def derived_deltas(plan):
    """从产出的计划反推实际的 δ（决策表 4.18）。

    靠的是"在飞激活峰值 == 启动数"这条性质：峰值只看节点次序，和我传进去的向量无关。
    """
    peaks = in_flight_activation_peaks(plan)
    return tuple(peaks[index] - peaks[index + 1] for index in range(len(peaks) - 1))


class DeltaSweepTest(unittest.TestCase):
    def test_every_delta_passes_the_whole_pass_chain(self):
        swept = 0
        skipped = 0
        for delta in DELTAS:
            for num_stages in STAGES:
                for num_microbatches in MICROBATCHES:
                    needed = min_microbatches(delta, num_stages)
                    if num_microbatches < needed:
                        skipped += 1
                        continue
                    with self.subTest(
                        delta=delta, num_stages=num_stages, num_microbatches=num_microbatches
                    ):
                        self._one(delta, num_stages, num_microbatches, needed)
                        swept += 1
        # 网格别悄悄塌掉：δ≥3 必须真的被扫到（改造前它们一律死锁）。
        self.assertGreaterEqual(swept, 40)
        self.assertEqual(swept + skipped, len(DELTAS) * len(STAGES) * len(MICROBATCHES))

    def _one(self, delta, num_stages, num_microbatches, needed):
        # 断言 1：网格条件。
        self.assertGreaterEqual(num_microbatches, needed)
        launch = launch_for(delta, num_stages)
        self.assertEqual(max(launch), needed)
        self.assertLessEqual(max(launch), num_microbatches)

        config = config_for(num_stages, num_microbatches)
        # 向量本身合法（没被钳位，所以校验层原样接受）。
        self.assertEqual(validate_launch_counts(config, launch), launch)

        options = build_options("manual_launch", {"launch": launch})
        plan = build_plan("manual_launch", config, options)

        # 断言 2：从产出物反推实际 δ，必须就是想测的那个。
        self.assertEqual(in_flight_activation_peaks(plan), launch)
        self.assertEqual(set(derived_deltas(plan)), {delta})

        # 首要验收：整条 pass 链通过。
        self.assertIs(run_passes(plan, config), plan)

    def test_delta_three_and_up_are_really_in_the_grid(self):
        # 改造前这些全是 CommDeadlockError，所以它们必须真的在网格里，不能被跳过跳空。
        for delta in (3, 4, 5, 8):
            cases = [
                (s, m)
                for s in STAGES
                for m in MICROBATCHES
                if m >= min_microbatches(delta, s)
            ]
            with self.subTest(delta=delta):
                self.assertGreater(len(cases), 0)


class ClampingTrapTest(unittest.TestCase):
    """钳位这个坑的样子，钉在测试里（决策表 4.18）。"""

    def test_the_raw_vector_is_refused_when_it_exceeds_m(self):
        config = config_for(4, 8)
        with self.assertRaises(ValueError) as caught:
            validate_launch_counts(config, launch_for(5, 4))
        self.assertIn("launch[0]=16 越界", str(caught.exception))

    def test_the_clamped_vector_passes_validation_but_is_a_different_delta(self):
        config = config_for(4, 8)
        clamped = (8, 8, 6, 1)  # 把 (16, 11, 6, 1) 钳到 m=8 以内
        # 校验层放它过：规则 3 只要求非增，而钳位保持非增。
        self.assertEqual(validate_launch_counts(config, clamped), clamped)
        plan = build_plan(
            "manual_launch", config, build_options("manual_launch", {"launch": clamped})
        )
        # 但从产出物反推：实际 δ 不是 5，是一个混合的东西。
        self.assertEqual(derived_deltas(plan), (0, 2, 5))
        self.assertNotEqual(set(derived_deltas(plan)), {5})


if __name__ == "__main__":
    unittest.main()
