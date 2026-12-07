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


def ratio_where_gate_opens(
    num_stages, num_microbatches, b_over_f: float = 2.0, hi: float = 24.0, steps: int = 24
):
    """二分出闸刚好打开的那个 `c/(f+b)`；整个区间都过不了就返回 `None`。

    **这个数本身就是交付物**：它告诉 `gpu`「链路要慢到什么程度，上真机才值得」。
    """
    if gate_from_ratio(num_stages, num_microbatches, hi, b_over_f)[1] is False:
        return None
    lo = EAGER_COVERAGE_RATIO
    for _ in range(steps):
        mid = (lo + hi) / 2.0
        if gate_from_ratio(num_stages, num_microbatches, mid, b_over_f)[1]:
            hi = mid
        else:
            lo = mid
    return hi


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
