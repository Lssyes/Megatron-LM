# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""墙钟前置闸的测试（技术方案 12.7 第 4 条第 ① 款）。

卡要的四件：

1. 一个可调用的东西 → `oracle_wallclock_gate.gate` / `gate_from_ratio`；
2. 当前「最小 GPT」那组参数**过不了闸** → `TestMinimalGptCannotBeMeasured`；
3. 那条慢链路的比值**过得去** → `TestSlowLinkCanBeMeasured`；
4. 按 3.10 扫一串 `c/(f+b)`，把**闸在哪里翻转**量出来 → `TestWhereTheGateOpens`。

这套测试把「现在测不出」从一句话变成**一条会报警的测试**：哪天有人改了配置或噪声底，
它会告诉我们闸的位置动了。
"""

from __future__ import annotations

import unittest

import oracle_passes as P
import oracle_wallclock_gate as G


def _sizes():
    """`(S, m)`：m 要同时容得下 δ=2 和 δ=3（`m >= 3(S-1)+1`），再留点余量。"""
    import oracle_fixtures as F

    return [
        (num_stages, max(F.min_microbatches_for_delta(num_stages, 3), 8) + 8)
        for num_stages in (2, 3, 4)
    ]


class TestGateConstantsArePinned(unittest.TestCase):
    """常数写死在测试里 —— 这道闸的全部意义是不让阈值跟着测出来的数走。"""

    def test_k_sigma_and_noise_floor(self):
        self.assertEqual(3, G.K_SIGMA)
        self.assertAlmostEqual(0.05, G.NOISE_FLOOR)
        self.assertAlmostEqual(0.15, G.GATE_THRESHOLD)

    def test_noise_floor_is_the_conservative_end_of_the_measurement(self):
        """`gpu` 实测 3.5–5%，这里取 5%。取保守端是故意的：取 3.5% 会让门槛松一截。"""
        self.assertGreaterEqual(G.NOISE_FLOOR, 0.05)


class TestGainOnlyDependsOnTheRatio(unittest.TestCase):
    """增益只取决于 `c/(f+b)` —— 这是「按比值参数化」这件事的前提。"""

    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def test_scaling_all_three_costs_does_not_change_the_gain(self):
        """三个 cost 同比放大，增益不变（makespan 是齐次的）。

        不验这一条，「用归一化的 f+b=1 代替真机的 159.5 ms」就是没有根据的。
        """
        for num_stages, num_microbatches in _sizes():
            for ratio in (0.3, 1.0, 4.6):
                base = G.costs_from_ratio(ratio, total=1.0)
                scaled = G.costs_from_ratio(ratio, total=159.5)
                with self.subTest(S=num_stages, M=num_microbatches, ratio=ratio):
                    self.assertAlmostEqual(
                        G.predicted_gain(num_stages, num_microbatches, *base),
                        G.predicted_gain(num_stages, num_microbatches, *scaled),
                        places=9,
                    )


class TestMinimalGptCannotBeMeasured(unittest.TestCase):
    """卡第 2 件：当前「最小 GPT」配置**过不了闸**。

    两条路各证一次，一条不用模型、一条用模型。
    """

    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def test_model_free_upper_bound_is_already_below_the_threshold(self):
        """不用时间模型：调度最多只能把通信全藏起来，所以**增益的上界就是通信占比**。

        实测通信占 iteration 的 0.78%，而门槛 15%。**0.78% < 15%，闸直接关。**
        这一条不依赖任何模型，所以它是最硬的那条。
        """
        self.assertLess(G.MINIMAL_GPT_COMM_SHARE, G.GATE_THRESHOLD)

    def test_the_model_also_says_the_gain_is_exactly_zero(self):
        """用时间模型：那个配置的 `c/(f+b) ≈ 0.004`，远在 Eager 覆盖区内，增益恰好 0。"""
        for num_stages, num_microbatches in _sizes():
            gain, passes = G.gate_from_ratio(
                num_stages, num_microbatches, G.MINIMAL_GPT_RATIO_ESTIMATE
            )
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertFalse(passes)
                self.assertAlmostEqual(0.0, gain, places=12)

    def test_the_comm_share_is_not_the_cost_ratio(self):
        """把两个「0.78」分开 —— 它们数值相近但是两回事，混用会得出相反的结论。

        `MINIMAL_GPT_COMM_SHARE` 是**通信占 iteration 的份额**（0.78%）；过闸点是
        `c/(f+b)`（约 0.83）。**一个是百分之零点八，一个是零点八三**，差一百倍。
        """
        self.assertLess(G.MINIMAL_GPT_COMM_SHARE, 0.01)
        self.assertGreater(G.ratio_where_gate_opens(2, 16), 0.5)


class TestSlowLinkCanBeMeasured(unittest.TestCase):
    """卡第 3 件：那条真慢链路的比值过得去。"""

    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def test_the_slow_link_ratio_clears_the_gate(self):
        """`c/(f+b) ≈ 4.6`（0.7 Gb/s 那条链路，730 ms 对 f+b≈159.5 ms）。"""
        for num_stages, num_microbatches in _sizes():
            gain, passes = G.gate_from_ratio(
                num_stages, num_microbatches, G.SLOW_LINK_RATIO
            )
            with self.subTest(S=num_stages, M=num_microbatches, gain=round(gain, 4)):
                self.assertTrue(passes)
                self.assertGreater(gain, G.GATE_THRESHOLD)


class TestWhereTheGateOpens(unittest.TestCase):
    """卡第 4 件：扫一串比值，把翻转点量出来，并按 3.10 查它的敏感性。"""

    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def test_gain_is_exactly_zero_inside_the_eager_coverage_region(self):
        """`c/(f+b) <= 0.5` 时增益**恰好是 0**。

        这是一条**独立的交叉验证**，而且是这一卡最值钱的一条：论文 §2.3.1 说 Eager-1F1B
        能完全覆盖到 `c <= (f+b)/2`，决策表 4.16 把它和 δ<=2 的等价关系记在一起。
        **我们自己的时间模型独立地在同一个点上翻转** —— 两条互不相干的推导对上了。
        """
        for num_stages, num_microbatches in _sizes():
            for ratio in (0.004, 0.1, 0.25, 0.49, 0.50):
                gain, passes = G.gate_from_ratio(num_stages, num_microbatches, ratio)
                with self.subTest(S=num_stages, M=num_microbatches, ratio=ratio):
                    self.assertAlmostEqual(0.0, gain, places=12)
                    self.assertFalse(passes)

    def test_gain_becomes_positive_immediately_above_the_coverage_boundary(self):
        """越过 0.5 之后增益立刻转正 —— 否则上一条只是「到处都是 0」。

        这一条是上一条的配对（3.10 第 2 条的精神：每一支都要有自己的断言）。
        """
        for num_stages, num_microbatches in _sizes():
            gain, _ = G.gate_from_ratio(num_stages, num_microbatches, 0.51)
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertGreater(gain, 0.0)

    def test_gain_is_monotone_on_the_rising_part(self):
        """在 `0.5 → 1.0` 这一段，链路越慢 δ=3 越值 —— 增益单调不减。

        ⚠️ **我第一版把这条写成了「增益对比值全程单调」，那是错的**，`S=4` 上被模型照出来：
        增益在 `ratio≈1.0` 处见顶 20.59%，之后**略降**到渐近值 20.0%（降 0.57 个百分点）。
        `S=2`、`S=3` 上确实全程单调（渐近 32.9% / 24.9%）。所以「全程单调」是我的假设，
        不是条文推出来的，断言它就会把一个正确的模型判红——和 `p7_明显`、
        `max(两端 post)+c` 同一个形状。改成只断言上升段。
        """
        ratios = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
        for num_stages, num_microbatches in _sizes():
            gains = [
                G.gate_from_ratio(num_stages, num_microbatches, r)[0] for r in ratios
            ]
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual(sorted(gains), gains)

    def test_with_enough_microbatches_the_gate_stays_open(self):
        """`m` 足够大时，闸一旦打开就不会重新关上 —— 于是下沿是一个真正的分界。

        ⚠️ **我把这条写成过「对所有 (S, m) 都成立」，那是错的**，见下一条测试。
        它只在 `m` 比 δ=3 的下限宽裕时成立（这里用 `+8`）。**范围写在条件里，不写在注释里。**
        """
        ratios = (0.5, 0.6, 0.8, 0.9, 1.0, 1.5, 2.0, 4.6, 8.0, 16.0, 24.0)
        for num_stages, num_microbatches in _sizes():
            opened = False
            reclosed = []
            for ratio in ratios:
                _, passes = G.gate_from_ratio(num_stages, num_microbatches, ratio)
                if passes:
                    opened = True
                elif opened:
                    reclosed.append(ratio)
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertTrue(opened, "整个区间都没过闸，那这条测试什么都没验")
                self.assertEqual([], reclosed)

    def test_with_few_microbatches_the_gate_opens_in_a_band(self):
        """`m` 紧的时候闸**开在一个带里**，更慢的链路会让它重新关上。

        这一条是上一条的配对，而且是按 3.10 把夹具挪到**缺陷看得见**的那个取值上：
        `S=4, m=11`（δ=3 的下限是 10，只宽裕 1）实测

            ratio 1.0 → 16.7%（过）   …   ratio 6.0 → 14.9%（不过）

        **机制**：`m` 小的时候 `c` 一大，makespan 就被那条串起来的传输链主导，而那条链对
        δ=2 和 δ=3 差不多，相对优势被冲淡。`m` 大了有稳态可藏，曲线就平了。

        **为什么这条必须存在**：没有它，`measurable_ratio_window` 可以退回成「看 `hi` 过不过
        再二分」那种预设单调的实现，而那种实现对这种格会报**假的「测不出」**——那比报错的
        数更坏，它会让 `gpu` 放弃一个其实可测的配置。
        """
        window = G.measurable_ratio_window(4, 11)
        self.assertIsNotNone(window, "S=4 m=11 应当在一个带里过闸，不该报『测不出』")
        lo, top, contiguous = window
        self.assertGreater(lo, G.EAGER_COVERAGE_RATIO)
        self.assertLess(top, G.SCAN_HI, "上沿应当在扫描上界之内——说明它真的关回去了")
        self.assertTrue(contiguous, "这一格的过闸区间应当是连着的一段")
        # 带内过、带外不过
        self.assertTrue(G.gate_from_ratio(4, 11, (lo + top) / 2.0)[1])
        self.assertFalse(G.gate_from_ratio(4, 11, top + 2.0)[1])

    def test_some_configurations_are_unmeasurable_at_any_ratio(self):
        """还有第三种格：**任何链路速度下都测不出**。

        `S=2, m=5` 和 `S=3, m=8` 实测增益始终不到 15%（峰值分别约 11.1% / 12.5%）。
        所以「测得出 / 测不出」不是由 ratio 单独决定的，`(S, m)` 先决定了**有没有**窗口。

        三种格合起来才是完整的图景，少一种就会给 `gpu` 错的建议：
        窗口是半条线（`m` 宽裕）/ 窗口是一个带（`m` 紧）/ 根本没有窗口。
        """
        for num_stages, num_microbatches in ((2, 5), (3, 8)):
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertIsNone(
                    G.measurable_ratio_window(num_stages, num_microbatches)
                )

    def test_the_gain_flattens_instead_of_growing_without_bound(self):
        """增益有上界，而且在大 `ratio` 上基本走平。

        为什么该这样：`c` 很大时两份 makespan 都 ∝ `c`，于是增益趋向一个只由关键路径上
        串了几次传输决定的常数。所以「链路再慢十倍，收益再翻一倍」是不对的预期——
        这条测试把那个错误预期挡住。

        （那 0.57 个百分点的回落我**没有推导出机制**，只是量到了。按原样记在这里，
        免得以后有人把模型「修」成单调的而没人发现口径变了。）
        """
        for num_stages, num_microbatches in _sizes():
            far = G.gate_from_ratio(num_stages, num_microbatches, 32.0)[0]
            farther = G.gate_from_ratio(num_stages, num_microbatches, 64.0)[0]
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertLess(abs(farther - far), 0.01, "翻倍之后应当基本走平")
                self.assertLess(far, 0.5, "增益不该趋向 100%")

    def test_the_gate_opens_a_bit_above_the_coverage_boundary(self):
        """翻转点：闸在 `c/(f+b)` 大约 0.8 处打开，落在覆盖边界之上、1.0 之下。

        **这个数是给 `gpu` 的**：链路要慢到 `c` 接近 `f+b` 才值得上真机。
        """
        for num_stages, num_microbatches in _sizes():
            opens = G.ratio_where_gate_opens(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches, opens=round(opens, 4)):
                self.assertIsNotNone(opens)
                self.assertGreater(opens, G.EAGER_COVERAGE_RATIO)
                self.assertLess(opens, 1.0)

    def test_the_flip_point_does_not_depend_on_how_compute_splits(self):
        """翻转点对 `b/f` 完全不敏感 —— 所以那个假设的拆分不影响结论。

        按 3.10：夹具不许只停在一个取值上。`b/f` 本来是我取的一个假设（共用事实只记了
        `f+b`，没记拆分），所以必须证明结论不依赖它。
        """
        reference = G.ratio_where_gate_opens(2, 16, b_over_f=2.0)
        for b_over_f in (0.5, 1.0, 4.0):
            with self.subTest(b_over_f=b_over_f):
                self.assertAlmostEqual(
                    reference, G.ratio_where_gate_opens(2, 16, b_over_f=b_over_f), places=6
                )

    def test_more_microbatches_lower_the_bar_slightly(self):
        """微批越多，翻转点略降（流水更满，藏得更多）。但量级不变，都在 0.7–1.0。

        也是 3.10：别只在一个 `m` 上量。顺带它说明**翻转点要连着 `m` 一起报**，
        单给一个数会让人以为它是常数。
        """
        opens = [G.ratio_where_gate_opens(2, m) for m in (8, 16, 32)]
        self.assertEqual(sorted(opens, reverse=True), opens)
        for value in opens:
            self.assertGreater(value, 0.7)
            self.assertLess(value, 1.0)


class TestTheGateActuallyDiscriminates(unittest.TestCase):
    """变异证据：证明这道闸会咬人，而不是对什么都说同一句话。"""

    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def test_the_two_named_configurations_land_on_opposite_sides(self):
        """最小 GPT 和慢链路必须落在闸的**两侧** —— 这是整道闸有没有用的判据。"""
        tiny = G.gate_from_ratio(2, 16, G.MINIMAL_GPT_RATIO_ESTIMATE)
        slow = G.gate_from_ratio(2, 16, G.SLOW_LINK_RATIO)
        self.assertFalse(tiny[1])
        self.assertTrue(slow[1])

    def test_a_ratio_just_below_the_flip_point_fails_and_just_above_passes(self):
        """翻转点两侧紧邻的两个比值必须给出相反的答案。

        少了这一条，「闸打开在 0.83」可能只是二分法报出来的一个数，而不是真的分界。
        """
        for num_stages, num_microbatches in _sizes():
            opens = G.ratio_where_gate_opens(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertFalse(
                    G.gate_from_ratio(num_stages, num_microbatches, opens * 0.95)[1]
                )
                self.assertTrue(
                    G.gate_from_ratio(num_stages, num_microbatches, opens * 1.05)[1]
                )

    def test_dropping_the_threshold_to_zero_would_let_the_tiny_config_through(self):
        """闸的分辨力来自门槛本身：门槛若是 0，最小 GPT 也「过」。

        这一条不是在建议把门槛改成 0，是在证明**那 15% 是承重的**——它一旦被调松，
        这道闸立刻失去全部作用。所以 `K_SIGMA` 和 `NOISE_FLOOR` 被上面那条测试钉死。
        """
        gain, _ = G.gate_from_ratio(2, 16, G.MINIMAL_GPT_RATIO_ESTIMATE)
        self.assertGreaterEqual(gain, 0.0)
        self.assertFalse(gain >= G.GATE_THRESHOLD)
        self.assertTrue(gain >= 0.0)  # 门槛取 0 时的判法


if __name__ == "__main__":
    unittest.main()
