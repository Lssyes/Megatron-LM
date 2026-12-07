# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""交叉检查（二）：1F1B 的形状，两份独立推导对账。

主干上有真的 1F1B 调度器（`schedulers/one_f_one_b.py` 算启动数向量，`expander.py` 铺节点，
`registry.build_plan` 串起来），而裁判这边的正例是**手写**的（卡 001 要求，为的就是独立）。
两者是对同一个 1F1B 形状的两份独立推导，让它们对账能抓住任一边的错。

**展开器是五个调度器共同的承重件**，它错了全盘皆错——所以这条对账便宜而且值。

两边的预热数口径**本来就不一样**，这是已知的，不是 bug：

| | 预热段里有几个前向 |
|---|---|
| 裁判手写件 | `min(S - 1 - r, m)` —— 照上游 `num_warmup = pp_size - pp_rank - 1` 再按 `m` 截断 |
| 本项目的调度器 | `launch[r] - 1`，其中 `launch[r] = min(S - r, m)` —— 启动数向量在 `m` 处钳位（接口文档第 13 节规则 4） |

`m >= S` 时两者逐项相等。`m < S` 时本项目的少一个（接口文档第 13 节、决策表 3.2a：
「我们 `m - 1`，上游 `m`」）。

**但预热数不同不一定意味着节点序列不同**：按展开规则（接口文档第 14 节），`w = m` 和
`w = m - 1` 铺出来是同一串（都是「先全部 F，再全部 BW」）——`w = m` 时稳态段 0 次、收尾段
`m` 个 BW；`w = m - 1` 时稳态段 1 次（`F(m-1)` 紧跟 `BW(0)`）、收尾段 `m - 1` 个 BW。
展开之后一模一样。所以这条对账在 `m < S` 上**也**该全等。下面的测试就是去验这件事，
而不是假定它。
"""

from __future__ import annotations

import unittest

import oracle_fixtures as F
from flexsched import build_options, build_plan

#: 卡 003 指定的网格，含 `m < S` 的边界。
GRID = [(s, m) for s in (1, 2, 3, 4, 8) for m in (1, 2, 4, 8, 16)]


def _shape(plan):
    """一份计划的「计算节点那一层」：每个 stage 一个有序列表。通信节点不在对账范围里。"""
    return [
        [(n.op.name, n.stage, n.mb, n.layer_group) for n in seq if n.op.is_computation()]
        for seq in plan.stages
    ]


def _scheduler_plan(num_stages, num_microbatches):
    config = F.make_config(num_stages, num_microbatches)
    return build_plan("1f1b", config, build_options("1f1b", {}))


class TestHandWrittenAgreesWithTheScheduler(unittest.TestCase):
    def test_same_shape_on_the_whole_grid(self):
        for num_stages, num_microbatches in GRID:
            mine = _shape(F.canonical_compute_plan(num_stages, num_microbatches))
            theirs = _shape(_scheduler_plan(num_stages, num_microbatches))
            with self.subTest(S=num_stages, M=num_microbatches):
                if mine == theirs:
                    continue
                lines = []
                for stage, (a, b) in enumerate(zip(mine, theirs)):
                    if a != b:
                        lines.append(
                            "  stage %d:\n    裁判手写：%s\n    调度器  ：%s"
                            % (
                                stage,
                                " ".join("%s%d" % (op, mb) for op, _, mb, _ in a),
                                " ".join("%s%d" % (op, mb) for op, _, mb, _ in b),
                            )
                        )
                self.fail(
                    "1F1B 形状不一致：S=%d m=%d（m %s S）\n%s\n"
                    "这是一处**发现**。不要改任一边去迁就对方——报给监工裁。"
                    % (
                        num_stages,
                        num_microbatches,
                        "<" if num_microbatches < num_stages else ">=",
                        "\n".join(lines) if lines else "  （stage 数都不一样）",
                    )
                )

    def test_same_header_fields_on_the_whole_grid(self):
        for num_stages, num_microbatches in GRID:
            mine = F.canonical_compute_plan(num_stages, num_microbatches)
            theirs = _scheduler_plan(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual(
                    (mine.num_stages, mine.num_microbatches, mine.num_layer_groups),
                    (theirs.num_stages, theirs.num_microbatches, theirs.num_layer_groups),
                )

    def test_scheduler_output_passes_the_oracle_properties(self):
        """调度器产出的计划，裁判那八条性质里跟它有关的几条也得成立。

        抓住「和手写件一致、但两边一起错」的情形——对账只证明两份推导相同，不证明都对。
        所以再拿性质 1 到 3（位置、完备、局部次序）独立量一遍。
        """
        for num_stages, num_microbatches in GRID:
            plan = _scheduler_plan(num_stages, num_microbatches)
            config = F.make_config(num_stages, num_microbatches)
            for prop in (1, 2, 3):
                label, check = F.ORACLE_PROPERTIES[prop]
                with self.subTest(S=num_stages, M=num_microbatches, prop=prop, label=label):
                    self.assertEqual([], check(plan, config))


class TestTheWarmupConventionDifference(unittest.TestCase):
    """两边的预热数口径不同，但展开之后序列相同——把这件事钉在测试里。

    为什么值得单独钉：这是一处**真实存在的**口径差（接口文档第 13 节、决策表 3.2a），
    看文档的人很容易以为它会让两边的计划不一样。钉住「预热数不同、序列相同」能防止
    将来有人为了「让两边预热数一致」去改展开规则或者改规则 4——那会把 `m < S` 下的
    向量钳位搞坏。
    """

    def _my_warmup(self, num_stages, num_microbatches, rank):
        return min(num_stages - 1 - rank, num_microbatches)

    def _project_warmup(self, num_stages, num_microbatches, rank):
        return min(num_stages - rank, num_microbatches) - 1

    def test_the_two_conventions_differ_exactly_where_the_docs_say(self):
        """`m >= S` 时逐项相等；`m < S` 时在 `m <= S-1-r` 的那些 stage 上差 1。"""
        for num_stages, num_microbatches in GRID:
            for rank in range(num_stages):
                a = self._my_warmup(num_stages, num_microbatches, rank)
                b = self._project_warmup(num_stages, num_microbatches, rank)
                want_differ = num_microbatches <= num_stages - 1 - rank
                with self.subTest(S=num_stages, M=num_microbatches, rank=rank):
                    if want_differ:
                        self.assertEqual(a - 1, b, "该差 1（我们 m-1、上游 m）")
                    else:
                        self.assertEqual(a, b, "没被钳位时该逐项相等")

    def test_a_warmup_of_m_and_m_minus_one_expand_to_the_same_sequence(self):
        """这就是「预热数差 1 而序列不差」的原因，单独验一遍。

        按展开规则，`w = m` 铺出「m 个 F 全在前、m 个 BW 全在后」；`w = m - 1` 的稳态段
        只跑一次，铺出 `F(m-1)` 紧跟 `BW(0)`，再收尾 `BW(1..m-1)` —— 还是同一串。
        """
        for num_microbatches in (1, 2, 4, 8):
            with self.subTest(M=num_microbatches):
                self.assertEqual(
                    _expand(num_microbatches, num_microbatches),
                    _expand(num_microbatches, num_microbatches - 1),
                )


def _expand(num_microbatches, warmup):
    """接口文档第 14 节那张表，照抄成一个最小实现，只为上面那条测试用。"""
    warmup = max(0, min(warmup, num_microbatches))
    out = ["F%d" % mb for mb in range(warmup)]
    for k in range(num_microbatches - warmup):
        out.append("F%d" % (warmup + k))
        out.append("BW%d" % k)
    out.extend("BW%d" % mb for mb in range(num_microbatches - warmup, num_microbatches))
    return out


if __name__ == "__main__":
    unittest.main()
