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


class TestPeakAgainstTheImplementation(unittest.TestCase):
    """判定 1 的后半：和**实现报的**峰值对账。"""

    def test_the_implementation_reports_an_inflight_peak(self):
        found, scanned = find_peak_symbols()
        if not found:
            raise unittest.SkipTest(
                "包里还没有「在飞激活峰值」那类符号（按名字扫了 %d 个模块，关键词 %s）。\n"
                "**这条 skip 的原因是功能还没落地，不是实现错了**：12.4 说这条检查放 pass 1 "
                "还是 pass 4 由 `impl-a` 定并写进接口文档（只能一处），现在还没定。\n"
                "落地之后这条要改成真的对账：拿实现报的峰值和 `oracle_inflight_peak` 比。\n"
                "裁判自己那份推法**已经验过**（见 test_oracle_fixtures_selfcheck 里"
                "「峰值 == 启动数」那两条），所以对账的一边已经就位。"
                % (scanned, ", ".join(PEAK_NAME_HINTS))
            )
        self.fail(
            "包里出现了这些像是报峰值的符号：%s。\n"
            "**这不是实现的错，是这条测试该升级了**：请把它改成真的对账——\n"
            "拿实现报的每个 stage 的峰值和 `oracle_fixtures.oracle_inflight_peak(plan)` 逐项比。\n"
            "（故意写成失败而不是静默跳过：一条永远 skip 的测试等于没有测试。）" % found
        )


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
    """判定 2：声明了上限 → 越界必须被拦住。**这条路还没通。**"""

    def test_declared_ceiling_is_enforced(self):
        raise unittest.SkipTest(
            "第一版「计划文件声明在飞激活上限」这条路还没放通，所以这条判定现在跑不了。\n"
            "**红/skip 的原因是路没通，不是实现错了**（卡 004 第 4 件的边界）：\n"
            "  * 上限要从计划文件进来，那一层归 `impl-c`，它还停着；\n"
            "  * `GraphConfig` 里也没有这个字段（第一版本来就不该有——12.4 说上限是\n"
            "    「计划文件可以声明」的，不是规模参数）。\n"
            "路通了之后这条要断言两件：声明的上限小于真实峰值时**必须报错**，而且报错里\n"
            "要说出是哪个 stage、峰值多少、上限多少。\n"
            "**不要把这条算进「全部通过」。**"
        )


if __name__ == "__main__":
    unittest.main()
