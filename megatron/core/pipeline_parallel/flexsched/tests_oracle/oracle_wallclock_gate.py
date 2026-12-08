# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""墙钟判据的**前置闸**：这次测量在物理上分辨得出来吗？

技术方案 12.7 第 4 条（δ=2 对 δ=3 的墙钟）的第一句不是阈值，是一道闸，**而且这道闸在
订 GPU 之前就能算**：

    预测增益 = (makespan(δ=2) − makespan(δ=3)) / makespan(δ=2)
    过闸      = 预测增益 >= K_SIGMA × NOISE_FLOOR

`makespan` 用的是**生产的那份时间模型**（`add_time`），不是裁判自己那份——理由有两条：
闸要问的是「**我们的模型**预测得出多大的差」；而且 PR 8 要拿同一个预测值去和实测对账
（12.7 第 4 条的第 ③ 款），两处必须是同一个预测。

**为什么必须先有这道闸**：`gpu` 实测噪声底 3.5–5%（`NOISE_FLOOR = 0.042`），而当前
「最小 GPT」配置下通信只占 iteration 的 **2.0%**（`MINIMAL_GPT_COMM_SHARE`，见本文件第 345
行）。**要分辨的量仍在噪声底之下**（2.0% 对 4.2%，约一半），而且只有门槛的 1/6
（12.6% = 3σ × 4.2%）。这种情形下**任何阈值都是摆设**——拿到数之后无论快了慢了都在噪声里，
而人总能为噪声编一个解释。所以分辨不出来就**别测**，那不是「测了不通过」，是根本不该花那次
GPU 时间。

⚠️ **这一段原来写的是 0.78%、理由是「比噪声底小一个数量级」**（`design` 2026-12-08 按监工
的卡把本文件第 339 行那条撤回传播到这里；那个数、那条作废理由和那个 2.7 倍都是本文件自己
写的，不是另一份推导）。**换成 2.0% 之后结论没变，而理由的强度变了**：0.78% 对 4.2% 确实
差一个数量级，2.0% 对 4.2% 只差约一半。**所以这里写的是「仍在噪声底之下、是门槛的 1/6」，
不是照抄那个已经不成立的「一个数量级」**——只换数不换理由，下一个人会拿一个站不住的强度
去引用它。

**「测不出」和「没差别」是两件事。** 把前者读成后者会让我们放弃一条根本没验过的路。

本模块按**比值** `c / (f + b)` 参数化，不要 `gpu` 的绝对实测值：`cost_comm` 的逐链路值是
它的活，等它拿回来直接代进去即可。比值这么用是对的，因为 makespan 对三个 cost 同比缩放
是齐次的，所以增益只取决于比值（有测试把守这一条）。
"""

from __future__ import annotations

import oracle_fixtures as F
import oracle_passes as P
from flexsched.graph import GraphConfig

#: 「清楚可分辨」要几倍噪声底。**事先写定，不许事后挑**——这道闸存在的全部意义就是不让
#: 阈值跟着测出来的数走。噪声底可以换（它是测量值），这个倍数不可以（它是判据）。
K_SIGMA = 3

#: 噪声底的几个具名估计。**门槛是算出来的，不是写死的**（`gate_threshold`）——
#: `oracle` 自己在卡 006 回执里说过「噪声底收紧时要重跑窗口函数，而不是改个常数」。
#:
#: | 估计 | 来历 | 门槛 `3×` |
#: |---|---|---|
#: | `NOISE_FLOOR_RANGE` | `gpu` 5 个样本的**极差**，保守端 | 12.6% |
#: | `NOISE_FLOOR_SIGMA` | 同 5 个样本的 **1σ**，乐观端 | 4.8% |
#: | `NOISE_FLOOR_LEGACY_2_SAMPLE` | 最早 2 个样本推的 5%，**已被取代** | 15% |
#:
#: 那 5 个中位数是 54.7 / 56.6 / 54.7 / 54.3 / 54.9 ms —— **56.6 那次是离群值**，所以早先
#: 的 3.5–5% 不算错，只是代表性不足（2 个样本里有 1 个是离群值）。
NOISE_FLOOR_RANGE = 0.042
NOISE_FLOOR_SIGMA = 0.016
NOISE_FLOOR_LEGACY_2_SAMPLE = 0.05

#: 默认取**保守端**（极差）。规划时低估门槛是危险的那一侧：会让人以为测得出而其实测不出。
NOISE_FLOOR = NOISE_FLOOR_RANGE


def gate_threshold(noise_floor: float = None) -> float:
    """过闸门槛 = `K_SIGMA × 噪声底`。**算出来的，不是常数。**"""
    if noise_floor is None:
        noise_floor = NOISE_FLOOR
    return K_SIGMA * noise_floor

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
    # 前三个 pass 与代价无关，已经在 `_prepared_plan` 里跑过；这里**只跑 `add_time`**。
    # 也不跑 pass 5：它是纯检查、对时间没有贡献，而这里要的只是 makespan
    # （正确性由别的测试文件管，不靠这里顺手跑一遍）。
    plan = P.run_pass(
        "add_time", _prepared_plan(num_stages, num_microbatches, delta), config
    )
    return max(node.end_time for seq in plan.stages for node in seq)


#: `(S, m, δ)` → 已经过完「与代价无关的那几个 pass」的计划。见 `_prepared_plan`。
_PREPARED = {}

#: `(S, m, ratio, b_over_f, δ_slow, δ_fast)` → 预测增益。见 `predicted_gain_from_ratio`。
_GAIN_CACHE = {}


def _prepared_plan(num_stages, num_microbatches, delta):
    """铺好计划并跑完**与代价无关**的那几个 pass，然后每次用的时候深拷贝一份。

    `pre_validate` / `add_peer_stage` / `insert_comm_nodes` **一个字都不看 cost**——它们只按
    `layer_group` 推依赖、插收发。只有 `add_time` 用 `GraphConfig`。所以扫比值的时候把前三个
    hoist 出循环，内层只跑 `add_time`。

    这不是「少跑了检查」：那三个 pass 对同一个 `(S, m, δ)` 每次都给出同一份计划，跑一次和
    跑五百次结果一样；而它们**该报的错**由别的测试文件在它们自己的夹具上报。
    """
    import copy

    key = (num_stages, num_microbatches, delta)
    if key not in _PREPARED:
        # 用一组任意的正代价把前三个 pass 过完——它们不看这些数。
        config = GraphConfig(
            num_stages=num_stages,
            num_microbatches=num_microbatches,
            cost_f=tuple([1.0] * num_stages),
            cost_b=tuple([1.0] * num_stages),
            cost_comm=tuple([1.0] * (num_stages - 1)),
            num_layer_groups=num_stages,
        )
        plan = F.canonical_delta_plan(num_stages, num_microbatches, delta)
        plan = P.run_pipeline(plan, config, upto="insert_comm_nodes")
        _PREPARED[key] = plan
    return copy.deepcopy(_PREPARED[key])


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


def predicted_gain_from_ratio(
    num_stages,
    num_microbatches,
    ratio,
    b_over_f: float = 2.0,
    delta_slow: int = 2,
    delta_fast: int = 3,
) -> float:
    """按比值算预测增益，**带缓存**。

    缓存的键里**没有噪声底**，这是关键：增益只取决于 `(S, m, ratio, b/f, 两个 δ)`，
    **噪声底只进那个比较**（`增益 >= 门槛`）。所以同一组格在不同噪声底下重扫一遍是免费的，
    而「同一组格在两个噪声底下的分类」正是卡 007 加进来的那批测试要反复做的事。
    """
    key = (num_stages, num_microbatches, round(ratio, 12), b_over_f, delta_slow, delta_fast)
    if key not in _GAIN_CACHE:
        cost_f, cost_b, cost_comm = costs_from_ratio(ratio, b_over_f=b_over_f)
        _GAIN_CACHE[key] = predicted_gain(
            num_stages,
            num_microbatches,
            cost_f,
            cost_b,
            cost_comm,
            delta_slow=delta_slow,
            delta_fast=delta_fast,
        )
    return _GAIN_CACHE[key]


def gate(
    num_stages,
    num_microbatches,
    cost_f,
    cost_b,
    cost_comm,
    delta_slow: int = 2,
    delta_fast: int = 3,
    noise_floor: float = None,
):
    """返回 `(预测增益, 过不过闸)`。这是卡要的那个「可调用的东西」。

    `noise_floor` 不给就用默认的保守端；门槛由它算出来（`gate_threshold`）。
    """
    gain = predicted_gain(
        num_stages,
        num_microbatches,
        cost_f,
        cost_b,
        cost_comm,
        delta_slow=delta_slow,
        delta_fast=delta_fast,
    )
    return gain, gain >= gate_threshold(noise_floor)


def gate_from_ratio(
    num_stages, num_microbatches, ratio, b_over_f: float = 2.0, noise_floor: float = None
):
    """按比值调闸，`gpu` 把 `cost_comm` 量回来之后直接用这个。

    走 `predicted_gain_from_ratio`（带缓存），所以同一个格在不同噪声底下重扫是免费的。
    """
    gain = predicted_gain_from_ratio(
        num_stages, num_microbatches, ratio, b_over_f=b_over_f
    )
    return gain, gain >= gate_threshold(noise_floor)


#: 扫比值用的步长和上界。带比步长还窄的话会被漏掉——这是已知的分辨率限制，不是「不会漏」。
#:
#: **两段步长**：所有已观察到的结构（覆盖边界、峰、各个带的上下沿）都落在
#: `[0.5, FINE_HI]` 内，再往上增益已经走平（趋向渐近值）。所以细扫前一段、粗扫后一段，
#: 把一次冷扫从 470 个点降到约 130 个——**裁判套的价值在于便宜到可以每次都跑**，
#: 几分钟的套件会开始被跳过，而被跳过的检查等于不存在。
#:
#: ⚠️ 「后一段已经走平」是**假设**，所以它有一条测试把守
#: （`test_the_coarse_region_really_is_flat`）：哪天某个格在粗扫段长出结构，那条会红，
#: 而**该改的是这里的分段，不是那条测试**。
SCAN_STEP = 0.05
SCAN_COARSE_STEP = 0.5
FINE_HI = 5.0
SCAN_HI = 24.0


def _scan_ratios(hi: float):
    """要扫的那串比值：`[0.5, FINE_HI]` 细、`(FINE_HI, hi]` 粗。"""
    out = []
    ratio = EAGER_COVERAGE_RATIO
    while ratio <= min(FINE_HI, hi) + 1e-9:
        out.append(round(ratio, 10))
        ratio += SCAN_STEP
    ratio = min(FINE_HI, hi) + SCAN_COARSE_STEP
    while ratio <= hi + 1e-9:
        out.append(round(ratio, 10))
        ratio += SCAN_COARSE_STEP
    return out


def measurable_ratio_window(
    num_stages,
    num_microbatches,
    b_over_f: float = 2.0,
    hi: float = SCAN_HI,
    noise_floor: float = None,
):
    """过闸的比值区间 `(下沿, 上沿, 是否连续)`；整个范围都过不了返回 `None`。

    ⚠️ **不许假设单调。** 这个函数原来叫 `ratio_where_gate_opens`，实现是「先看 `hi` 过不
    过，再在 `[0.5, hi]` 上二分」——那**预设了闸一旦打开就不会关**。实测**不成立**：

        S=4, m=11，**门槛 15%**：ratio 1.0 → 16.7%（过）  …  ratio 6.0 → 14.9%（不过）

    ⚠️ **那个例子必须带着门槛说**：同一格在**当前默认门槛 12.6%** 下两个点都过，是**半条线**
    `(0.843, 24.0)`，不是带。当前默认门槛下的带在别处，例如 `S=2, m=9` → `(0.927, 1.31)`。
    这正是卡 007 立的那条规矩（**任何「某格是带」的断言都必须连着噪声底一起说**），
    而我在卡 008 的回执里自己漏了它一次——所以它值得留着。

    闸在那里是**开在一个带里**的。于是旧实现对这种格返回 `None`，意思是「再慢也测不出」，
    **而真相是「在一个窗口里测得出」**——一个**假的「测不出」**，比报错的数更坏，因为它会
    让 `gpu` 放弃一个其实可测的配置（和 12.7 第 3 条那条「测不出 ≠ 没差别」同一个病）。

    机制：`m` 小的时候，`c` 一大，makespan 就被那条串起来的传输链主导，而那条链对 δ=2 和
    δ=3 差不多，于是相对优势被冲淡。`m` 大了有足够的稳态可以藏，曲线就平了、带就变成半条线。

    所以**改成扫**：按 `SCAN_STEP` 走一遍，取第一个和最后一个过闸的点，并报它中间有没有
    断开。代价是分辨率——比步长还窄的带会被漏掉，这一条写在上面。
    """
    ratios = _scan_ratios(hi)
    verdicts = [
        gate_from_ratio(
            num_stages, num_microbatches, ratio, b_over_f, noise_floor=noise_floor
        )[1]
        for ratio in ratios
    ]
    passing = [ratio for ratio, ok in zip(ratios, verdicts) if ok]
    if not passing:
        return None
    first = verdicts.index(True)
    last = len(verdicts) - 1 - verdicts[::-1].index(True)
    contiguous = all(verdicts[first : last + 1])
    lo, top = ratios[first], ratios[last]

    # 扫只给到步长的精度。所以**扫出结构、再在已知的那一格里二分求精度**：二分的前提
    # 「这一格内有且只有一次穿越」由扫描本身保证，**不是**假设全局单调（决策表 3.14）。
    def _edge(low, high, want_high: bool):
        for _ in range(20):
            mid = (low + high) / 2.0
            ok = gate_from_ratio(
                num_stages, num_microbatches, mid, b_over_f, noise_floor=noise_floor
            )[1]
            if ok == want_high:
                high = mid
            else:
                low = mid
        return high if want_high else low

    if first > 0:
        lo = _edge(ratios[first - 1], lo, want_high=True)
    if last + 1 < len(ratios):
        # 上沿也要求精度：粗扫段的步长是 0.5，不求精就会把上沿报粗半格。
        top = _edge(top, ratios[last + 1], want_high=False)
    return lo, top, contiguous


def ratio_where_gate_opens(
    num_stages,
    num_microbatches,
    b_over_f: float = 2.0,
    hi: float = SCAN_HI,
    noise_floor: float = None,
):
    """过闸区间的**下沿**；完全过不了返回 `None`。

    **单给这一个数是不够的**：`m` 小的时候闸开在一个带里，光有下沿会让人以为「比它大就行」。
    要给 `gpu` 的时候用 `measurable_ratio_window`，把上沿和连续性一起给。
    """
    window = measurable_ratio_window(
        num_stages, num_microbatches, b_over_f, hi, noise_floor=noise_floor
    )
    return None if window is None else window[0]


#: 当前「最小 GPT」配置下，通信占 iteration 的份额：**2.0%**。
#: 出处：`gpu` 实测时延之后算的 `8 段 × 单向 0.1365 ms / 54.7 ms = 2.00%`。
#:
#: ⚠️ **早先那个 0.78% 是双重过时的，不要再用**：它假设带宽 10 Gb/s（实测是 36.6 Gb/s），
#: 而且**漏了时延**。而 64 KiB 上**时延才是主导**——单向 0.1365 ms 里只有 0.0143 ms
#: 是传输（10.5%）。只算传输、用实测带宽，份额是 0.21%；**含时延的全量才是 2.0%**。
#:
#: 这个修正**不改变任何结论**：增益的上界从 0.78% 变成 2.0%，而门槛（按新噪声底）是
#: 12.6%，仍然直接关闸。
MINIMAL_GPT_COMM_SHARE = 0.020

#: 由份额粗估的比值：每个微批每条链路约两次传输，所以 `c/(f+b) ≈ 份额 / (2 × (1 − 份额))`。
#:
#: **修正之后这个估算和直接实测对上了**：新份额推出 **0.0102**，而 `gpu` 直接量的
#: `MEASURED_H20_LINK_RATIO = 0.011`，差 8%。旧份额（0.78%）推出 0.0039，**差 2.7 倍**。
#: 所以这不只是换了个数——**两条独立路径现在一致了，这本身是修正正确的旁证**
#: （有测试钉住这个一致性）。
MINIMAL_GPT_RATIO_ESTIMATE = 0.0102

#: 那条真慢链路：mail-22 ↔ b300/mail-26 约 0.7 Gb/s，64 MB 激活约 730 ms；
#: overlap-exp 实测 `f+b ≈ 159.5 ms`。于是 `c/(f+b) ≈ 730/159.5 ≈ 4.6`（共用事实）。
SLOW_LINK_RATIO = 4.6


#: 一个格的三种形态（卡 006 查出来的那个三分法）。
HALF_LINE = "半条线"
BAND = "带"
NO_WINDOW = "没有窗口"


def classify(num_stages, num_microbatches, b_over_f: float = 2.0, noise_floor: float = None):
    """这个 `(S, m)` 在给定噪声底下属于哪一种形态，连窗口一起返回。

    返回 `(形态, 窗口)`：`形态` 是上面三个常量之一；`窗口` 是 `(下沿, 上沿, 是否连续)`
    或 `None`。

    **形态取决于噪声底**，所以它是参数而不是常数——门槛一降，窗口变宽，`带` 可能变成
    `半条线`、`没有窗口` 可能长出窗口来。这正是卡 007 要量的那件事。
    """
    window = measurable_ratio_window(
        num_stages, num_microbatches, b_over_f=b_over_f, noise_floor=noise_floor
    )
    if window is None:
        return NO_WINDOW, None
    # 上沿顶到扫描上界 = 在我们扫得到的范围内没再关回去。
    if window[1] >= SCAN_HI - SCAN_STEP / 2.0:
        return HALF_LINE, window
    return BAND, window


# ---------------------------------------------------------------------------
# `gpu` 2026-12-07 实测的两条链路和两个 `f+b`
# ---------------------------------------------------------------------------

#: 慢链路 `b300-mail-2 ↔ mail-22` 的实测 `c/(f+b)`（最小 GPT 负载）。
#: 我早先从带宽推算的是 `SLOW_LINK_RATIO ≈ 4.6`——**同量级同结论**，两条独立推导对上。
MEASURED_SLOW_LINK_RATIO = 4.20

#: H20 那条链路的实测 `c/(f+b)`。它在 `EAGER_COVERAGE_RATIO` 之内，所以预测增益**恰好是
#: 0**——δ=3 在那条链路上买不到任何东西。**这是物理上的不可能，不是门槛没调好**，因此
#: 任何噪声底估计都救不了它（有测试把守）。
MEASURED_H20_LINK_RATIO = 0.011

#: ⚠️ **两个 `f+b` 不许混。** 两者差一个数量级，混用会得出不存在配置的结论：
#: 拿 159.5 去配 64 KiB 的激活会算出 `c/(f+b) ≈ 0.35`（不过闸），而那个配置并不存在。
#: 本模块的输入是**比值**，所以计算不受影响；但**报数时必须说清是哪个负载**。
F_PLUS_B_MINIMAL_GPT_MS = 13.68   # `gpu` 实测，最小 GPT
F_PLUS_B_OVERLAP_EXP_MS = 159.5   # overlap-exp，64 MB 负载
