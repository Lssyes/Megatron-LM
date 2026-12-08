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

    def test_k_sigma_is_pinned_but_the_noise_floor_is_an_input(self):
        """倍数钉死，噪声底是输入 —— 这两件事的性质不同。

        `K_SIGMA` 是**判据**（要几倍才算清楚可分辨），不许跟着数走。
        噪声底是**测量值**，它会变，所以它是参数；**门槛由它算出来，不是写死的常数**。
        这正是我在卡 006 回执里说的「噪声底收紧时要重跑窗口函数，而不是改个常数」。
        """
        self.assertEqual(3, G.K_SIGMA)
        self.assertAlmostEqual(3 * G.NOISE_FLOOR, G.gate_threshold())
        self.assertAlmostEqual(0.30, G.gate_threshold(0.10))
        self.assertFalse(
            hasattr(G, "GATE_THRESHOLD"), "门槛不许再是模块级常数，它必须是算出来的"
        )

    def test_the_three_named_noise_floors(self):
        """三个具名估计都钉住，连来历一起。"""
        self.assertAlmostEqual(0.042, G.NOISE_FLOOR_RANGE)  # 5 样本极差，保守端
        self.assertAlmostEqual(0.016, G.NOISE_FLOOR_SIGMA)  # 同 5 样本 1σ，乐观端
        self.assertAlmostEqual(0.05, G.NOISE_FLOOR_LEGACY_2_SAMPLE)  # 最早 2 样本，已取代
        self.assertAlmostEqual(0.126, G.gate_threshold(G.NOISE_FLOOR_RANGE), places=6)
        self.assertAlmostEqual(0.048, G.gate_threshold(G.NOISE_FLOOR_SIGMA), places=6)

    def test_the_default_is_the_conservative_end(self):
        """默认取保守端（极差），不取 1σ。

        规划时**低估门槛是危险的那一侧**：会让人以为测得出而其实测不出。所以默认偏严。
        """
        self.assertAlmostEqual(G.NOISE_FLOOR_RANGE, G.NOISE_FLOOR)
        self.assertGreater(G.NOISE_FLOOR, G.NOISE_FLOOR_SIGMA)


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

        实测通信占 iteration 的 **2.0%**（`MINIMAL_GPT_COMM_SHARE`），而门槛是**算出来
        的 12.6%**（`gate_threshold()` = 3σ × 噪声底 4.2%，不是常数）。**2.0% < 12.6%，闸
        直接关。** 这一条不依赖任何模型，所以它是最硬的那条。
        ⚠️ **这段原来写的是「0.78%，而门槛 15%」，两个数都作废了**：份额的新值和作废理由
        见 `oracle_wallclock_gate.py` 第 339、345 行；15% 是**旧噪声底（2 样本推的 5%）下
        的门槛**，本文件别处（:283、:324）是把它当历史在引用，而这一句当成了现值。
        """
        self.assertLess(G.MINIMAL_GPT_COMM_SHARE, G.gate_threshold())

    def test_the_model_also_says_the_gain_is_exactly_zero(self):
        """用时间模型：那个配置的 `c/(f+b) ≈ 0.0102`，远在 Eager 覆盖区内，增益恰好 0。

        ⚠️ **原来这里写的是 `≈ 0.004`，那是旧份额（0.78%）推出来的 0.0039**；现值是
        `MINIMAL_GPT_RATIO_ESTIMATE = 0.0102`，由 2.0% 推出、和直接实测的 0.011 差 8%。
        ⚠️ **而写成「0.004」让 `0.78`/`0.0039` 那套模式集扫不到它** —— 同一个数四舍五入过
        就换了一种写法（4.7d）。
        """
        for num_stages, num_microbatches in _sizes():
            gain, passes = G.gate_from_ratio(
                num_stages, num_microbatches, G.MINIMAL_GPT_RATIO_ESTIMATE
            )
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertFalse(passes)
                self.assertAlmostEqual(0.0, gain, places=12)

    def test_the_comm_share_and_the_cost_ratio_are_different_kinds_of_quantity(self):
        """**份额**和**比值**是两种不同的量，混用会得出相反的结论。

        ⚠️ **这条测试的理由改过一次，值得记。** 我原来写的是「两个数都在 0.8 附近、
        差一百倍，所以别混用」——**那是拿一个巧合当理由**。`gpu` 实测时延之后份额从
        0.78% 变成 2.0%，**那个数值巧合就没了**，于是按原来的理由看，这条测试像是没用了。

        **真正的理由是量的性质，而性质不会漂**：

        | | 是什么 | 有没有上界 |
        |---|---|---|
        | 份额 `MINIMAL_GPT_COMM_SHARE` | 通信占**一个 iteration** 的几分之几 | **必然 ≤ 1**（它是整体的一部分） |
        | 比值 `c/(f+b)` | 两个**独立代价**之比 | **无上界**——实测慢链路就是 4.20 |

        所以它们**不可能是同一个量**，这一条和当前的数是多少无关。

        这正是 3.17 的那个形状，只是出在**断言的理由**上而不是注释里的数上：
        **一条断言的理由写成了会漂的巧合，而不是不会漂的性质。**
        """
        # 性质一：份额必然 <= 1；比值可以 > 1，实测就是。
        self.assertLessEqual(G.MINIMAL_GPT_COMM_SHARE, 1.0)
        self.assertGreater(G.MEASURED_SLOW_LINK_RATIO, 1.0)

        # 性质二：同一个配置下，两者是不同的数——所以不能互相替代。
        self.assertNotAlmostEqual(
            G.MINIMAL_GPT_COMM_SHARE, G.MEASURED_H20_LINK_RATIO, places=3
        )

        # 性质三：**代错了闸不会报错，它会照样给一个答案** —— 这才是真正的危险。
        #
        # 过闸点（约 0.76–0.83）**落在份额能取的区间 [0, 1] 之内**，所以一个份额喂进去
        # 看起来完全像一个合法的比值：闸不会拒绝它，只会按它算出一个「过」或「不过」。
        # 于是替换是**静默的**——代码里没有任何东西会发现，只有命名和这条测试会。
        flip = G.ratio_where_gate_opens(4, 18)
        self.assertLess(flip, 1.0, "过闸点落在份额的取值区间内，所以份额是「看起来合法」的")
        self.assertGreater(flip, 0.0)
        # 拿一个份额量级的数喂进去：它照样返回一个二元判定，不抛错。
        gain, passes = G.gate_from_ratio(4, 18, G.MINIMAL_GPT_COMM_SHARE)
        self.assertIsInstance(passes, bool)
        self.assertGreaterEqual(gain, 0.0)
        #
        # ⚠️ 我第一版这里写的是「把份额代进去会把一个过闸的配置判成不过」，并拿
        # `ratio = 1.0 − ε` 当例子——**那是错的**：S=4/m=18 的过闸点是 0.763，所以 1.0
        # 是**过**的。而且就我手上这几组实测而言，替换**并不**翻转判定（最小 GPT 的份额
        # 0.020 和比值 0.011 都落在覆盖区内、都是不过）。**所以我不去编一个会翻转的例子**，
        # 改成断言上面那条真正成立的危险：代错了不报错。

    def test_the_share_derived_ratio_agrees_with_the_measured_one(self):
        """由份额粗估的比值，和 `gpu` 直接实测的比值要对得上 —— 两条独立路径的交叉检查。

        修正份额（0.78% → 2.0%）之后这两条路**才对上**：
        新份额推出 `0.0102`，直接实测是 `0.011`，差 8%；旧份额推出 `0.0039`，**差 2.7 倍**。
        所以这个一致性本身就是「修正是对的」的旁证——而它值得钉住，因为
        **下次份额或带宽再被重测时，这条会先告诉我们两条路是不是又分叉了**。
        """
        derived = G.MINIMAL_GPT_COMM_SHARE / (2.0 * (1.0 - G.MINIMAL_GPT_COMM_SHARE))
        self.assertAlmostEqual(G.MINIMAL_GPT_RATIO_ESTIMATE, derived, places=4)
        self.assertLess(
            abs(derived - G.MEASURED_H20_LINK_RATIO) / G.MEASURED_H20_LINK_RATIO,
            0.20,
            "由份额推的比值和直接实测的差了 20%% 以上，两条路分叉了——"
            "先查是份额、带宽还是时延哪一个被重测过",
        )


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
                self.assertGreater(gain, G.gate_threshold())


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

        这一条是上一条的配对，而且是按 3.10 把夹具挪到**缺陷看得见**的那个取值上。
        **用的是 `S=2, m=9`，在当前默认门槛（极差 4.2% → 12.6%）下**实测：

            ratio 0.90 → 11.94%（不过）  0.95 → 13.14%（过）
            ratio 1.31 → 12.61%（过）    1.40 → 12.20%（不过）   6.0 → 4.55%（不过）

        窗口 `(0.927, 1.31)` —— 过了上沿就关回去了。

        ⚠️ **例子必须和门槛、和测试实际用的那一格对上。** 我这段原来引的是 `S=4, m=11`
        在 15% 门槛下的数，而测试用的是 `S=2, m=9`、默认门槛 12.6%——两处都不一致：
        `S=4/m=11` 在 12.6% 下是**半条线**，而且根本不是这条测试在验的格。
        犯的正是卡 007 我自己立的那条规矩（任何「某格是带」的断言都必须连着噪声底一起说）。

        **机制**：`m` 小的时候 `c` 一大，makespan 就被那条串起来的传输链主导，而那条链对
        δ=2 和 δ=3 差不多，相对优势被冲淡。`m` 大了有稳态可藏，曲线就平了。

        **为什么这条必须存在**：没有它，`measurable_ratio_window` 可以退回成「看 `hi` 过不过
        再二分」那种预设单调的实现，而那种实现对这种格会报**假的「测不出」**——那比报错的
        数更坏，它会让 `gpu` 放弃一个其实可测的配置。
        """
        window = G.measurable_ratio_window(2, 9)
        self.assertIsNotNone(window, "S=2 m=9 应当在一个带里过闸，不该报『测不出』")
        lo, top, contiguous = window
        self.assertGreater(lo, G.EAGER_COVERAGE_RATIO)
        self.assertLess(top, G.SCAN_HI, "上沿应当在扫描上界之内——说明它真的关回去了")
        self.assertTrue(contiguous, "这一格的过闸区间应当是连着的一段")
        # 带内过、带外不过
        self.assertTrue(G.gate_from_ratio(2, 9, (lo + top) / 2.0)[1])
        self.assertFalse(G.gate_from_ratio(2, 9, top + 2.0)[1])

        # 上面那段 docstring 里的每个数都在这里被钉住（决策表 3.17：散文会漂、断言不会）。
        # 我在卡 008 里正是因为 docstring 的例子和实际脱节被抓了一次，而那次**我写的时候
        # 完全没有感觉**——所以这件事不能靠「下次注意」，只能靠把数放进断言。
        self.assertAlmostEqual(0.927, lo, places=2)
        self.assertAlmostEqual(1.31, top, places=2)
        for ratio, gain_pct, should_pass in (
            (0.90, 11.94, False),
            (0.95, 13.14, True),
            (1.31, 12.61, True),
            (1.40, 12.20, False),
            (6.00, 4.55, False),
        ):
            gain, passes = G.gate_from_ratio(2, 9, ratio)
            with self.subTest(ratio=ratio):
                self.assertAlmostEqual(gain_pct, gain * 100, places=1)
                self.assertEqual(should_pass, passes)

    def test_which_cell_is_a_band_depends_on_the_noise_floor(self):
        """「带」这个形态**不会消失，它会搬家** —— 哪一格是带取决于门槛。

        卡 006 那时门槛 15%，带在 `S=4, m=11`；门槛降到 12.6% 之后那一格变成了半条线，
        带搬到了 `S=2, m=9`。所以

        * 「带」是这套判据的**结构性**形态，不是某一格的偶然属性；
        * 任何「某格是带」的断言都必须连着**噪声底**一起说。

        ⚠️ 我找这一格时又踩了一次 3.10：先只扫了 `m = need … need+3`，没扫到带（S=2 的
        带在 `m=9`，而 `need=4`），于是差点得出「12.6% 下没有带」的结论。**夹具又一次正好
        停在缺陷看不见的取值上**——这是同一族函数上的第三次。
        """
        # 15% 门槛下 S=4/m=11 是带（卡 006 的那一格）
        kind_old, window_old = G.classify(
            4, 11, noise_floor=G.NOISE_FLOOR_LEGACY_2_SAMPLE
        )
        self.assertEqual(G.BAND, kind_old)
        self.assertLess(window_old[1], G.SCAN_HI)
        # 12.6% 门槛下同一格变成半条线
        kind_new, _ = G.classify(4, 11)
        self.assertEqual(G.HALF_LINE, kind_new)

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
        self.assertFalse(gain >= G.gate_threshold())
        self.assertTrue(gain >= 0.0)  # 门槛取 0 时的判法


if __name__ == "__main__":
    unittest.main()


class TestSensitivityToTheNoiseFloorItself(unittest.TestCase):
    """卡 007 第 3 件：用保守端和乐观端各跑一遍，看结论对**噪声底本身**有多敏感。

    这不是走形式。`gpu` 的 5 个中位数是 54.7 / 56.6 / 54.7 / 54.3 / 54.9 ms，
    **56.6 那次是离群值**。于是「噪声底」取极差（4.2%）还是取 1σ（1.6%）是一个判断，
    而下面第二条测试说明**那个判断会改变某些配置「能不能测」的答案**——那是一个该被说出来
    的脆弱点，不是一个实现细节。
    """

    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def test_a_lower_floor_never_narrows_a_window(self):
        """噪声底越低（门槛越松），窗口只会变宽，不会变窄。

        这是这套东西该有的单调性，而且它是**从定义推出来的**而不是我的假设：门槛降低
        只会让更多的 ratio 满足 `增益 >= 门槛`，所以过闸的集合只增不减。
        """
        for num_stages, num_microbatches in ((2, 16), (4, 18), (3, 9)):
            strict = G.measurable_ratio_window(
                num_stages, num_microbatches, noise_floor=G.NOISE_FLOOR_RANGE
            )
            loose = G.measurable_ratio_window(
                num_stages, num_microbatches, noise_floor=G.NOISE_FLOOR_SIGMA
            )
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertIsNotNone(loose, "松门槛下反而没窗口，说明单调性破了")
                if strict is not None:
                    self.assertLessEqual(loose[0], strict[0])
                    self.assertGreaterEqual(loose[1], strict[1])

    def test_some_cells_change_classification_between_the_two_estimates(self):
        """**这一条就是要报的那个脆弱点。**

        `S=2, m=5` 和 `S=3, m=8` 在保守端（极差 4.2%，门槛 12.6%）是**没有窗口**，
        在乐观端（1σ 1.6%，门槛 4.8%）变成**带**：

            S=2, m=5   没有窗口  →  带 [0.686, 3.95]
            S=3, m=8   没有窗口  →  带 [0.659, 4.20]

        也就是说：**这些配置「能不能测」取决于我们怎么估噪声底，而不只取决于物理。**
        报数时必须连噪声底一起报，而且**规划用保守端**（低估门槛是危险的那一侧）。
        """
        flipped = []
        for num_stages, num_microbatches in ((2, 5), (3, 8)):
            strict, _ = G.classify(
                num_stages, num_microbatches, noise_floor=G.NOISE_FLOOR_RANGE
            )
            loose, _ = G.classify(
                num_stages, num_microbatches, noise_floor=G.NOISE_FLOOR_SIGMA
            )
            if strict != loose:
                flipped.append((num_stages, num_microbatches, strict, loose))
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual(G.NO_WINDOW, strict)
                self.assertEqual(G.BAND, loose)
        self.assertEqual(2, len(flipped), "这两格的分类应当随噪声底翻转")

    def test_the_robust_conclusions_hold_at_both_ends(self):
        """哪些结论**不**随噪声底变 —— 这些才是可以放心告诉 `gpu` 的。"""
        for noise_floor in (G.NOISE_FLOOR_RANGE, G.NOISE_FLOOR_SIGMA, G.NOISE_FLOOR_LEGACY_2_SAMPLE):
            with self.subTest(noise_floor=noise_floor):
                # 慢链路过得去
                self.assertTrue(
                    G.gate_from_ratio(4, 18, G.MEASURED_SLOW_LINK_RATIO, noise_floor=noise_floor)[1]
                )
                # H20 那条过不去
                self.assertFalse(
                    G.gate_from_ratio(4, 18, G.MEASURED_H20_LINK_RATIO, noise_floor=noise_floor)[1]
                )
                # 覆盖区内增益恒为 0
                self.assertAlmostEqual(
                    0.0, G.gate_from_ratio(4, 18, 0.4, noise_floor=noise_floor)[0], places=12
                )


class TestTheTwoMeasuredLinks(unittest.TestCase):
    """`gpu` 实测的两条链路，直接喂这道闸。"""

    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def test_the_slow_link_clears_the_gate_and_matches_my_earlier_estimate(self):
        """慢链路 `b300-mail-2 ↔ mail-22` 实测 `c/(f+b) = 4.20`，过闸。

        顺带：我从带宽推算的是 ≈4.6，实测 4.20 —— **同量级、同结论**，两条独立推导又对上
        一次（一条从 0.7 Gb/s 和 64 MB 推，一条是直接量的）。
        """
        gain, passes = G.gate_from_ratio(4, 18, G.MEASURED_SLOW_LINK_RATIO)
        self.assertTrue(passes)
        self.assertGreater(gain, G.gate_threshold())
        # 两个数落在同一侧，而且预测增益差不到一个百分点
        estimated = G.gate_from_ratio(4, 18, G.SLOW_LINK_RATIO)[0]
        self.assertLess(abs(gain - estimated), 0.01)

    def test_the_h20_link_has_exactly_zero_gain_not_merely_a_small_one(self):
        """H20 那条链路是**物理上的不可能**，不是门槛没调好。

        `c/(f+b) = 0.011`，远在 `EAGER_COVERAGE_RATIO = 0.5` 之内，所以预测增益
        **恰好是 0**，不是「太小」。

        这个区别要紧：**「太小」可以靠降噪声底或者加大 k 去救，「恰好是 0」救不了**——
        δ=3 在那条链路上买不到任何东西，因为它落在 Eager-1F1B 已经完全覆盖的区里。
        所以这条结论对噪声底的任何估计都成立（上一个类里有测试把守）。
        """
        self.assertLess(G.MEASURED_H20_LINK_RATIO, G.EAGER_COVERAGE_RATIO)
        gain, passes = G.gate_from_ratio(4, 18, G.MEASURED_H20_LINK_RATIO)
        self.assertFalse(passes)
        self.assertAlmostEqual(0.0, gain, places=12)

    def test_the_two_f_plus_b_values_are_kept_apart(self):
        """两个 `f+b` 不许混：13.68 ms 是最小 GPT 实测，159.5 ms 是 overlap-exp 的 64 MB 负载。

        拿 159.5 去配 64 KiB 的激活会算出 0.35（不过闸），**但那是不存在的配置**。
        本模块的输入是**比值**，所以不受影响——这条测试把两个数分开记住，并钉住
        「报数时要说清是哪个负载」。
        """
        self.assertAlmostEqual(13.68, G.F_PLUS_B_MINIMAL_GPT_MS)
        self.assertAlmostEqual(159.5, G.F_PLUS_B_OVERLAP_EXP_MS)
        self.assertNotAlmostEqual(
            G.F_PLUS_B_MINIMAL_GPT_MS, G.F_PLUS_B_OVERLAP_EXP_MS, places=1
        )


class TestTheScanStaysCheapAndHonest(unittest.TestCase):
    """两条给扫描本身的把守：它依赖的那个假设，和它的成本预算。

    由来（卡 008）：裁判套从 1.9 秒涨到 54 秒，三轮 28 倍。**裁判套的价值在于便宜到可以
    每次都跑**；到了几分钟它就会开始被跳过，而**被跳过的检查等于不存在**。
    """

    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def test_the_coarse_region_is_monotone_which_is_what_makes_a_coarse_step_safe(self):
        """粗扫段 `(FINE_HI, SCAN_HI]` 上增益**单调** —— **这才是分段扫描依赖的性质**。

        我第一版把这条写成「那一段是平的」，用极差 2 个百分点当判据。**自己的测试当场把我
        拦住了**：S=2/m=16 的极差是 3.17pp、S=2/m=9 是 3.95pp。

        但**平不是正确的判据，单调才是**：粗步长唯一的风险是「一个带或一个缺口整个藏在
        一步之内」，而那要求增益在半步之内**离开门槛又回到门槛**——也就是非单调。
        **单调 ⇒ 最多穿越门槛一次 ⇒ 带和缺口都藏不住，与步长多大无关。** 所以这是个
        **结构性**保证，不是一个要去调的容差——而要去调的容差，迟早会被调松。

        范围写清楚：这里验的是**那一段上**的单调，不是全程单调（全程单调是假的，卡 006
        就是被它绊的）。覆盖 9 个格、步长 0.25。哪天某个格在那一段里变成非单调，这条会红，
        **该改的是把 `FINE_HI` 往上挪**（把非单调那段纳入细扫），不是放宽这条断言。
        """
        # 探点间距取粗步长的一半：再细对这条判据没有意义（要藏住一个带，非单调的尺度得
        # 大于一步），而正好等于一步会和步长同频、可能对齐错过。
        step = G.SCAN_COARSE_STEP / 2.0
        probes = [
            G.FINE_HI + i * step
            for i in range(int((G.SCAN_HI - G.FINE_HI) / step) + 1)
        ]
        # 挑格的两条标准：**信息量**和**便宜**。
        # 信息量——这四格覆盖三种形态，而且是粗扫段里变化**最大**的几格
        # （S=2/m=9 极差 3.95pp、S=2/m=16 3.17pp、S=3/m=8 3.17pp、S=2/m=5 3.01pp）：
        # 要出非单调，最可能出在变化大的地方，不是在 0.14pp 那种平得发直的格上。
        # 便宜——一次 makespan 的代价随 `S × m` 走，所以用小 S 小 m。
        # （我第一版把 `(8, 22)` 和 `(4, 18)` 放了进来，结果整套从 5.5 秒涨回 10.5 秒，
        # 而那两格的变化只有 0.32pp 和 0.14pp——**花了最多的钱买了最少的信息**。）
        for num_stages, num_microbatches in ((2, 16), (2, 9), (2, 5), (3, 8)):
            gains = [
                G.predicted_gain_from_ratio(num_stages, num_microbatches, ratio)
                for ratio in probes
            ]
            rising = all(b >= a - 1e-12 for a, b in zip(gains, gains[1:]))
            falling = all(b <= a + 1e-12 for a, b in zip(gains, gains[1:]))
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertTrue(
                    rising or falling,
                    "粗扫段上增益不单调，于是 %.2f 的步长可能把一个带或一个缺口整个藏起来。"
                    "该把 FINE_HI 往上挪，不是放宽这条断言。" % G.SCAN_COARSE_STEP,
                )

    def test_one_cold_window_stays_within_its_evaluation_budget(self):
        """一次冷扫的 `makespan` 次数有预算 —— **用次数而不是墙钟来把守**。

        为什么不用墙钟：墙钟在负载不同的机器上会抖，断言它就会变成一条随机红的测试
        （而且本项目的硬事实之一就是「墙钟不可复现」）。**调用次数是确定的**，所以它是
        这件事的正确把手。

        预算 400：当前实现约 338 次（129 个扫描点 × 2 + 两次二分 × 20 × 2）。原来是 982。
        **每加一组窗口扫描都会再涨**，所以这条留在这里，涨回去的时候它先红。
        """
        # 存档再清空，跑完还原：**测试不许把缓存丢给后面的测试**。
        # （我第一版直接 clear()，于是排在后面的测试全得重算——测试之间互相拖慢，
        # 而那种拖慢很难查，因为它取决于测试的执行顺序。）
        saved = dict(G._GAIN_CACHE)
        G._GAIN_CACHE.clear()
        calls = {"n": 0}
        real = G.makespan

        def counting(*args, **kwargs):
            calls["n"] += 1
            return real(*args, **kwargs)

        G.makespan = counting
        try:
            G.measurable_ratio_window(2, 16)
        finally:
            G.makespan = real
            G._GAIN_CACHE.clear()
            G._GAIN_CACHE.update(saved)
        self.assertLess(
            calls["n"],
            400,
            "一次冷扫用了 %d 次 makespan，超预算了。要么把扫描做便宜，"
            "要么来改这个预算并说明为什么——别让它慢慢爬回去。" % calls["n"],
        )

    def test_the_gain_cache_is_independent_of_the_noise_floor(self):
        """增益的缓存键里**没有噪声底** —— 这是「换门槛重扫几乎免费」的根据。

        增益只取决于 `(S, m, ratio, b/f, 两个 δ)`；**噪声底只进最后那个比较**。卡 007 加的
        那批敏感性测试要把同一组格在两三个噪声底下各扫一遍，没有这一条它们就是三倍的钱。
        """
        saved = dict(G._GAIN_CACHE)
        G._GAIN_CACHE.clear()
        G.measurable_ratio_window(2, 16, noise_floor=G.NOISE_FLOOR_RANGE)
        calls = {"n": 0}
        real = G.makespan

        def counting(*args, **kwargs):
            calls["n"] += 1
            return real(*args, **kwargs)

        G.makespan = counting
        try:
            G.measurable_ratio_window(2, 16, noise_floor=G.NOISE_FLOOR_SIGMA)
        finally:
            G.makespan = real
            G._GAIN_CACHE.clear()
            G._GAIN_CACHE.update(saved)
        # 扫描那一段应当全部命中缓存；只有求精那两次二分会真算。
        self.assertLess(
            calls["n"],
            100,
            "换一个噪声底重扫用了 %d 次 makespan，说明缓存键里混进了噪声底" % calls["n"],
        )
