# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""墙钟判据的**前置闸**：这次测量在物理上分辨得出来吗？

技术方案 12.7 第 4 条（δ=2 对 δ=3 的墙钟）的第一句不是阈值，是一道闸，**而且这道闸在
订 GPU 之前就能算**：

    预测增益 = (makespan(δ=2) − makespan(δ=3)) / makespan(δ=2)
    过闸      = 预测增益 >= K_SIGMA × NOISE_FLOOR

`makespan` 用的是**生产的那份时间模型**（`add_time`），不是裁判自己那份——理由有两条：
闸要问的是「**我们的模型**预测得出多大的差」；而且 PR 8 要拿同一个预测值去和实测对账
（12.7 第 4 条的第 ③ 款），两处必须是同一个预测。

**为什么必须先有这道闸**：`gpu` 实测噪声底 3.5–5%，而当前「最小 GPT」配置下通信只占
iteration 的 0.78%。要分辨的量比噪声底小一个数量级，这种情形下**任何阈值都是摆设**——
拿到数之后无论快了慢了都在噪声里，而人总能为噪声编一个解释。所以分辨不出来就**别测**，
那不是「测了不通过」，是根本不该花那次 GPU 时间。

**「测不出」和「没差别」是两件事。** 把前者读成后者会让我们放弃一条根本没验过的路。

本模块按**比值** `c / (f + b)` 参数化，不要 `gpu` 的绝对实测值：`cost_comm` 的逐链路值是
它的活，等它拿回来直接代进去即可。比值这么用是对的，因为 makespan 对三个 cost 同比缩放
是齐次的，所以增益只取决于比值（有测试把守这一条）。
"""

from __future__ import annotations

import oracle_fixtures as F
import oracle_passes as P
from flexsched.graph import GraphConfig

#: `gpu` 实测的墙钟噪声底是 3.5–5%（量法：拿两次计算完全相同、loss 逐位一致的跑比中位数，
#: 54.7 对 56.6 ms）。这里取**保守端 5%**。
NOISE_FLOOR = 0.05

#: 「清楚可分辨」要几倍噪声底。**事先写定，不许事后挑**——这道闸存在的全部意义就是不让
#: 阈值跟着测出来的数走。
K_SIGMA = 3

#: 过闸门槛。
GATE_THRESHOLD = K_SIGMA * NOISE_FLOOR

#: 论文 §2.3.1 的那条边界：Eager-1F1B 能完全覆盖到 `c <= (f+b)/2`，也就是 `c/(f+b) <= 0.5`
#: （决策表 4.16 把它和 δ<=2 的等价关系记在一起）。**在这条边界之内，H-1F1B 没有增量可赢**，
#: 所以预测增益应当恰好是 0。本模块有一条测试独立验这一点。
EAGER_COVERAGE_RATIO = 0.5


def costs_from_ratio(ratio: float, b_over_f: float = 2.0, total: float = 1.0):
    """由 `c/(f+b)` 造出 `(cost_f, cost_b, cost_comm)`。

    `total` 是 `f + b`，默认归一化成 1——增益只看比值，所以绝对尺度无关（有测试把守）。
    `b_over_f` 是反向比前向慢多少倍；**这是个假设不是实测**（共用事实只记了 `f+b≈159.5 ms`，
    没记拆分），所以它是参数，而且有一条测试证明**过闸点对它完全不敏感**。
    """
    cost_f = total / (1.0 + b_over_f)
    cost_b = total - cost_f
    return cost_f, cost_b, ratio * total


def makespan(num_stages, num_microbatches, delta, cost_f, cost_b, cost_comm) -> float:
    """一份 δ 计划过完 pass 链之后的 makespan（所有节点 `end_time` 的最大值）。

    用生产的 `add_time`。计划是裁判自己按接口文档第 13、14 节铺的（`canonical_delta_plan`），
    不调 `impl-b` 的调度器。
    """
    config = GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=tuple([cost_f] * num_stages),
        cost_b=tuple([cost_b] * num_stages),
        cost_comm=tuple([cost_comm] * (num_stages - 1)),
        num_layer_groups=num_stages,
    )
    plan = P.run_pipeline(
        F.canonical_delta_plan(num_stages, num_microbatches, delta), config
    )
    return max(node.end_time for seq in plan.stages for node in seq)


def predicted_gain(
    num_stages,
    num_microbatches,
    cost_f,
    cost_b,
    cost_comm,
    delta_slow: int = 2,
    delta_fast: int = 3,
) -> float:
    """`delta_fast` 相对 `delta_slow` 的预测增益（正数表示 fast 更快）。"""
    slow = makespan(num_stages, num_microbatches, delta_slow, cost_f, cost_b, cost_comm)
    fast = makespan(num_stages, num_microbatches, delta_fast, cost_f, cost_b, cost_comm)
    return (slow - fast) / slow


def gate(
    num_stages,
    num_microbatches,
    cost_f,
    cost_b,
    cost_comm,
    delta_slow: int = 2,
    delta_fast: int = 3,
):
    """返回 `(预测增益, 过不过闸)`。这是卡要的那个「可调用的东西」。"""
    gain = predicted_gain(
        num_stages,
        num_microbatches,
        cost_f,
        cost_b,
        cost_comm,
        delta_slow=delta_slow,
        delta_fast=delta_fast,
    )
    return gain, gain >= GATE_THRESHOLD


def gate_from_ratio(num_stages, num_microbatches, ratio, b_over_f: float = 2.0):
    """按比值调闸，`gpu` 把 `cost_comm` 量回来之后直接用这个。"""
    cost_f, cost_b, cost_comm = costs_from_ratio(ratio, b_over_f=b_over_f)
    return gate(num_stages, num_microbatches, cost_f, cost_b, cost_comm)


#: 扫比值用的步长和上界。带比这个步长还窄的话会被漏掉——这是已知的分辨率限制，
#: 不是「不会漏」。
SCAN_STEP = 0.05
SCAN_HI = 24.0


def measurable_ratio_window(
    num_stages, num_microbatches, b_over_f: float = 2.0, hi: float = SCAN_HI
):
    """过闸的比值区间 `(下沿, 上沿, 是否连续)`；整个范围都过不了返回 `None`。

    ⚠️ **不许假设单调。** 这个函数原来叫 `ratio_where_gate_opens`，实现是「先看 `hi` 过不
    过，再在 `[0.5, hi]` 上二分」——那**预设了闸一旦打开就不会关**。实测**不成立**：

        S=4, m=11:  ratio 1.0 → 16.7%（过）  …  ratio 6.0 → 14.9%（不过）

    闸在那里是**开在一个带里**的。于是旧实现对这种格返回 `None`，意思是「再慢也测不出」，
    **而真相是「在一个窗口里测得出」**——一个**假的「测不出」**，比报错的数更坏，因为它会
    让 `gpu` 放弃一个其实可测的配置（和 12.7 第 3 条那条「测不出 ≠ 没差别」同一个病）。

    机制：`m` 小的时候，`c` 一大，makespan 就被那条串起来的传输链主导，而那条链对 δ=2 和
    δ=3 差不多，于是相对优势被冲淡。`m` 大了有足够的稳态可以藏，曲线就平了、带就变成半条线。

    所以**改成扫**：按 `SCAN_STEP` 走一遍，取第一个和最后一个过闸的点，并报它中间有没有
    断开。代价是分辨率——比步长还窄的带会被漏掉，这一条写在上面。
    """
    passing = []
    steps = int(round((hi - EAGER_COVERAGE_RATIO) / SCAN_STEP)) + 1
    for i in range(steps):
        ratio = EAGER_COVERAGE_RATIO + i * SCAN_STEP
        if gate_from_ratio(num_stages, num_microbatches, ratio, b_over_f)[1]:
            passing.append(ratio)
    if not passing:
        return None
    lo, top = passing[0], passing[-1]
    expected = int(round((top - lo) / SCAN_STEP)) + 1
    contiguous = len(passing) == expected

    # 扫只给到步长的精度（下沿会被向上取到格点）。所以**扫出结构、再在已知的那一格里二分
    # 求精度**：二分的前提「这一格内有且只有一次穿越」由扫描本身保证，不是假设全局单调。
    def _refine(low, high):
        for _ in range(20):
            mid = (low + high) / 2.0
            if gate_from_ratio(num_stages, num_microbatches, mid, b_over_f)[1]:
                high = mid
            else:
                low = mid
        return high

    if lo > EAGER_COVERAGE_RATIO:
        lo = _refine(max(EAGER_COVERAGE_RATIO, lo - SCAN_STEP), lo)
    return lo, top, contiguous


def ratio_where_gate_opens(
    num_stages, num_microbatches, b_over_f: float = 2.0, hi: float = SCAN_HI
):
    """过闸区间的**下沿**；完全过不了返回 `None`。

    **单给这一个数是不够的**：`m` 小的时候闸开在一个带里，光有下沿会让人以为「比它大就行」。
    要给 `gpu` 的时候用 `measurable_ratio_window`，把上沿和连续性一起给。
    """
    window = measurable_ratio_window(num_stages, num_microbatches, b_over_f, hi)
    return None if window is None else window[0]


#: 当前「最小 GPT」配置下，`gpu` 实测**通信只占 iteration 的 0.78%**。
#:
#: ⚠️ **这个 0.78% 不是 `c/(f+b)`**，是「通信占整个 iteration 的份额」。两者数值上凑巧
#: 都在 0.8 附近（过闸点也是 ~0.83），**不要混用**。
#: 由份额粗估比值：每个微批每条链路大约两次传输，所以 `2c/(f+b) ≈ 0.0078/(1-0.0078)`，
#: 于是 `c/(f+b) ≈ 0.004`——远在 `EAGER_COVERAGE_RATIO` 之内，预测增益恰好是 0。
MINIMAL_GPT_COMM_SHARE = 0.0078

#: 由上面那条粗估出来的比值。标明是**估算**，不是实测。
MINIMAL_GPT_RATIO_ESTIMATE = 0.004

#: 那条真慢链路：mail-22 ↔ b300/mail-26 约 0.7 Gb/s，64 MB 激活约 730 ms；
#: overlap-exp 实测 `f+b ≈ 159.5 ms`。于是 `c/(f+b) ≈ 730/159.5 ≈ 4.6`（共用事实）。
SLOW_LINK_RATIO = 4.6
