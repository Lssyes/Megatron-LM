# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""第 9 条性质：在飞激活峰值（技术方案 12.4）。

12.4 的来由：非阻塞解锁了 δ，于是**新的约束是显存，不是死锁**。δ 越大在飞的激活越多，
这正是论文 §2.3.1 说 Eager-1F1B 的代价（「16 段以上时激活显存几乎翻倍」）。所以 12.4 要
检查器**算出并报告每个 stage 的在飞激活峰值**；计划文件声明了上限就强制，没声明就只报告
不拦。

这一条接得上启动文件 ② 第 2 条——那张检查器反例清单的最后一项就是「**在飞激活数超上限**」，
只是卡 001 的八条性质里没收进来，现在成真了。

三条判定，当前能跑的只有第 1 条的一半和第 3 条，原因逐条写在测试里：

| # | 判定 | 现在 |
|---|---|---|
| 1 | 峰值算得对不对 | 裁判自己那份推法**已验**（在 `test_oracle_fixtures_selfcheck.py` 里：峰值 == 启动数）。和**实现报的**峰值对账**还不能跑**：包里还没有这个符号 |
| 2 | 声明了上限 → 越界必须被拦住 | **跑不了**：第一版「计划文件送上限」这条路还没放通（归 `impl-c`，它停着）。红/skip 的原因是**路没通，不是实现错了** |
| 3 | 没声明 → 只报告，不拦 | **能跑**，见下 |

判定 1 的「独立推一份」按卡 004 第 4 件办：**没有读实现是怎么算的**，推法只用 12.4 那句
物理——一个 `F` 存下一份激活、对应的 `BW` 消掉一份。
"""

from __future__ import annotations

import importlib
import pkgutil
import unittest

import oracle_assert as A
import oracle_fixtures as F
import oracle_passes as P

#: 实现若要报峰值，名字大概会落在这些里。只按**名字**扫（决策表 4.14 允许），不读函数体。
PEAK_NAME_HINTS = ("inflight", "in_flight", "activation", "peak")


def find_peak_symbols():
    """在 `flexsched` 包里按名字找「在飞激活峰值」那类符号。返回 `(找到的, 扫过的模块数)`。"""
    found = []
    scanned = 0
    try:
        pkg = importlib.import_module("flexsched")
    except Exception:
        return found, scanned
    for info in pkgutil.walk_packages(pkg.__path__, prefix="flexsched."):
        short = info.name.rsplit(".", 1)[-1]
        if short.startswith("test") or short == "conftest":
            continue
        try:
            module = importlib.import_module(info.name)
        except Exception:
            continue
        scanned += 1
        for name in dir(module):
            low = name.lower()
            if any(hint in low for hint in PEAK_NAME_HINTS):
                found.append("%s.%s" % (info.name, name))
    return found, scanned


def _impl_peaks():
    """实现报峰值的那个函数；没有就返回 `None`。按名字找，不读函数体。"""
    try:
        module = importlib.import_module("flexsched.passes")
    except Exception:
        return None
    return getattr(module, "in_flight_activation_peaks", None)


class TestPeakAgainstTheImplementation(unittest.TestCase):
    """判定 1 的后半：和**实现报的**峰值逐项对账 —— 两份独立推导。

    裁判这一份只从 12.4 那句物理推（`F` 存一份、`BW` 消一份），**没读实现怎么算的**
    （决策表 4.14：import 它、调它、比输出可以）。

    这条测试上一轮是 skip，skip 消息里写着「包里还没有这个符号；一旦出现，这条会**失败**
    而不是继续 skip」。符号出现了，它就失败了，于是被升级成了现在这样——那正是它被设计成
    失败而非 skip 的用意（决策表 4.20：skip 会留在那里再没人取下来）。
    """

    def setUp(self):
        self.impl = _impl_peaks()
        if self.impl is None:
            found, scanned = find_peak_symbols()
            self.fail(
                "没找到 `flexsched.passes.in_flight_activation_peaks`。"
                "按名字扫了 %d 个模块，像是报峰值的符号有：%s。\n"
                "如果实现换了名字，改这里的名字即可；**不要把这条退回 skip**。"
                % (scanned, found or "（无）")
            )

    def test_peaks_agree_on_1f1b_plans(self):
        for num_stages, num_microbatches in [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]:
            plan = F.canonical_compute_plan(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual(
                    list(F.oracle_inflight_peak(plan)), list(self.impl(plan))
                )

    def test_peaks_agree_on_delta_plans(self):
        """δ 越大峰值越高，所以这组才真的在比数值，而不是比一串相同的小整数。"""
        for num_stages in (2, 3, 4):
            for delta in (1, 2, 3, 5, 8):
                num_microbatches = F.min_microbatches_for_delta(num_stages, delta) + 2
                plan = F.canonical_delta_plan(num_stages, num_microbatches, delta)
                with self.subTest(S=num_stages, delta=delta, M=num_microbatches):
                    self.assertEqual(
                        list(F.oracle_inflight_peak(plan)), list(self.impl(plan))
                    )

    def test_peaks_agree_after_the_passes_have_run(self):
        """插完收发节点之后也要一致 —— 通信节点不该影响在飞激活数。"""
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())
        for num_stages, num_microbatches in ((2, 4), (4, 8)):
            config = F.make_config(num_stages, num_microbatches)
            out = P.run_pipeline(
                F.canonical_compute_plan(num_stages, num_microbatches), config
            )
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual(list(F.oracle_inflight_peak(out)), list(self.impl(out)))


class TestNoCeilingMeansReportOnly(unittest.TestCase):
    """判定 3：没声明上限时，只报告、**不拦**。"""

    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def test_a_plan_with_a_big_peak_still_passes_when_no_ceiling_is_declared(self):
        """峰值很高的合法计划，在没有声明上限时必须照样过完五个 pass。

        抓住「把某个上限写死在代码里」的实现。δ 越大峰值越高（`peak == launch[r]`），
        所以 δ=8 那档的峰值是 δ=1 的好几倍；如果有人在 pass 里硬编了一个阈值，这条会红。

        这一条**现在就能跑**，不依赖 `impl-c` 那条路。
        """
        num_stages = 4
        for delta in (1, 3, 8):
            num_microbatches = F.min_microbatches_for_delta(num_stages, delta) + 2
            plan = F.canonical_delta_plan(num_stages, num_microbatches, delta)
            config = F.make_config(num_stages, num_microbatches)
            peak = F.oracle_inflight_peak(plan)
            with self.subTest(delta=delta, M=num_microbatches, peak=peak):
                P.run_pipeline(plan, config)

    def test_the_peak_really_does_grow_with_delta(self):
        """上面那条要有意义，前提是不同 δ 的峰值真的不同。否则它什么都没压住。"""
        num_stages, num_microbatches = 4, 30
        peaks = [
            F.oracle_inflight_peak(
                F.canonical_delta_plan(num_stages, num_microbatches, delta)
            )[0]
            for delta in (1, 3, 8)
        ]
        self.assertEqual([4, 10, 25], peaks)


class TestCeilingEnforcement(unittest.TestCase):
    """判定 2：声明了上限 → 越界必须被拦住；没越界必须放行。

    上一轮这条是 skip，理由是「上限从计划文件进来，那一层归 `impl-c`，它还停着」。
    现在 `pre_validate` 自己有一个 `max_in_flight_activations` 参数，**这条路通了**——
    计划文件那一层还没通，但判定不必等它：上限是个参数，裁判可以直接传。
    """

    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())
        if not P.pass_accepts("pre_validate", "max_in_flight_activations"):
            self.fail(
                "`pre_validate` 没有 `max_in_flight_activations` 参数，这条判定没法喂上限。"
                "12.4 说这条检查放 pass 1 还是 pass 4 由 `impl-a` 定、**只能一处**；"
                "如果它搬去了别处，改这里指向新的那处，**不要退回 skip**。"
            )

    def _case(self, num_stages, delta):
        num_microbatches = F.min_microbatches_for_delta(num_stages, delta) + 2
        plan = F.canonical_delta_plan(num_stages, num_microbatches, delta)
        peaks = F.oracle_inflight_peak(plan)
        return plan, num_microbatches, max(peaks), peaks

    def test_a_ceiling_below_the_real_peak_is_rejected(self):
        """上限比真实峰值小一就必须报错，而且报错要说得出哪个 stage、峰值和上限各是多少。"""
        for num_stages in (2, 4):
            for delta in (1, 3, 8):
                plan, num_microbatches, worst, peaks = self._case(num_stages, delta)
                config = F.make_config(num_stages, num_microbatches)
                with self.subTest(S=num_stages, delta=delta, peaks=peaks, limit=worst - 1):
                    try:
                        P.run_pass(
                            "pre_validate",
                            plan,
                            config,
                            max_in_flight_activations=worst - 1,
                        )
                    except Exception as exc:
                        msg = "%s: %s" % (type(exc).__name__, exc)
                        for number in (worst, worst - 1):
                            self.assertTrue(
                                A.has_number(msg, number),
                                "报错里没说出 %d（峰值 %d / 上限 %d）。原文：%r"
                                % (number, worst, worst - 1, msg),
                            )
                        continue
                    self.fail(
                        "上限 %d 小于真实峰值 %d（逐 stage 峰值 %s），但 pre_validate 放它过去了。"
                        "12.4：声明了上限就强制。" % (worst - 1, worst, list(peaks))
                    )

    def test_a_ceiling_at_the_real_peak_is_accepted(self):
        """反方向：上限正好等于峰值必须**放行**。

        少了这一条，一个「见到上限就报错」的实现也能把上面那条骗过去。
        """
        for num_stages in (2, 4):
            for delta in (1, 3, 8):
                plan, num_microbatches, worst, peaks = self._case(num_stages, delta)
                config = F.make_config(num_stages, num_microbatches)
                with self.subTest(S=num_stages, delta=delta, peaks=peaks, limit=worst):
                    P.run_pass(
                        "pre_validate", plan, config, max_in_flight_activations=worst
                    )


if __name__ == "__main__":
    unittest.main()
