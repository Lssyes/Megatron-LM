# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""NVTX range 的**名字**：让 nsys 的轨迹能读成流水线图。

裸 nsys 轨迹只看得见一堆 kernel，看不出哪个块是哪个微批的前向还是反向。本模块补的就是那个
差距：给执行器的每一段活一个**机器可解析**的名字，于是一次 profile 的结果能和调度计划 join
起来，叠在预测图上。

**本模块只管名字。** 真正的 push/pop 用的是**上游自带的那一套**
（`megatron.core.utils.nvtx_range_push` / `nvtx_range_pop`，在 `executor.py` 里调），**不是**
`torch.cuda.nvtx` 直接调，也**没有我们自己的开关**——为什么见第 5 节。

**纯 Python，不依赖 torch**，所以名字这一半（也就是监工的解析器唯一依赖的那一半）本机完全
测得到。

**本模块 import `..graph` 里的 `is_usable_int`，而这不破坏"不依赖 torch"**：
`flexsched/__init__.py` 只 import `expander` / `graph` / `options` / `plan_io` / `registry` /
`schedulers`，全是纯 Python；`runtime/__init__.py` **故意不 import `executor`**。
**这一条不是推的，是钉住的**——`tests/test_pure_half_needs_no_torch.py` 在一个把 torch 变成
不可 import 的子进程里逐个 import 这些模块，并且**先证明那个拦截器真的拦得住**。

## 一、名字的格式（**这是契约**）

每个 range 的名字**恰好三段**，`/` 分隔，全 ASCII，无空格：

    <op>/s<stage>/mb<mb>

* ``<op>``：下面十个之一，只含 ``A-Z`` 和 ``_``；
* ``s<stage>``：字母 ``s`` 紧跟 stage 号，十进制、无前导零、非负（``s0``、``s7``）；
* ``mb<mb>``：字母 ``mb`` 紧跟微批号，同样十进制、无前导零、非负（``mb0``、``mb13``）。

解析就是 ``op, s, mb = name.split("/")``，再 ``int(s[1:])``、``int(mb[2:])``。段数固定三段。

========================  ==================================  ===================  ==========
op                        包住哪一段                            join 到计划里的        预期时长
========================  ==================================  ===================  ==========
``F``                     ``forward_step``                    ``OpType.F``          ``cost_f``
``BW``                    ``backward_step``                   ``OpType.BW``         ``cost_b``
``POST_SEND_ACT``         ``post_send``（``isend`` 那一次调用）  ``SEND_ACT``          ⚠️ 见下
``POST_SEND_GRAD``        同上                                 ``SEND_GRAD``         ⚠️ 见下
``POST_RECV_ACT``         ``post_recv``（``irecv`` 那一次调用）  ``RECV_ACT``          ⚠️ 见下
``POST_RECV_GRAD``        同上                                 ``RECV_GRAD``         ⚠️ 见下
``WAIT_RECV_ACT``         消费前等那个 recv handle              ``RECV_ACT``→``F``    ~8.3 µs
``WAIT_RECV_GRAD``        同上                                 ``RECV_GRAD``→``BW``  同上（拆分未测）
``WAIT_SEND_ACT``         释放激活前等 send handle              ``SEND_ACT``          同上（拆分未测）
``WAIT_SEND_GRAD``        收尾时等发梯度的 handle               ``SEND_GRAD``         同上（拆分未测）
========================  ==================================  ===================  ==========

``WAIT_RECV_*`` **单独成一个 range，没有折进消费者的计算 range 里**：预测图里那条斜箭头的
水平跨度对应的就是它，折进去叠图就没有可对的东西。

⚠️ **那两列"预期时长"是实测值，带出处，不是估的**（`gpu` 卡 019，2026-12-07，提交
`2f3986d16`，`nsys -t nvtx` **只跟踪 nvtx** 的那一跑，**规模 S=2 / m=4 / δ=3、模型 4 层
（每段 2 层）**；中位数）：

* ``POST_*``（四个 op 合并）中位 **115.98 µs**，``WAIT_*`` 中位 **8.34 µs**，比值 **13.9×**；
* 一个 iteration 里 **POST 总计 / 计算总计 = 2.21%**，单个 POST ≈ 一个 ``F`` 的 **1.7%**。

⚠️⚠️ **而那个合并中位答的是"POST 整体多大"，不是"每个 op 多大"——四个 op 之间的跨度是
1.30–1.48×（四跑实测）。** 所以**任何一个单独的数，对某个 op 都会错到 ~25%，无论挑哪个**。
这一行比上面那个数要紧：它说的不是"数不够准"，而是**"给一个数"这件事本身能错多少**。

四跑的逐 op 中位（µs，`workspaces/pipeline-figure/measured/` 下四个 json，`design` 从原始
json 独立重算过，不是抄的）：

====================================  ========  ========  =========  =========  ======
跑（规模）                             RECV_ACT  SEND_ACT  SEND_GRAD  RECV_GRAD  跨度
====================================  ========  ========  =========  =========  ======
δ=1，S=2 m=4（nvtx,cuda,nccl）           116.3     137.1      152.1    **102.9**  1.48×
δ=3，S=2 m=4（nvtx,cuda,nccl）           108.8     131.9      142.6      148.6    1.37×
δ=3，S=2 m=4（**只 nvtx**，上面那个数）    93.4     114.5      118.7      121.6    1.30×
非均匀，S=3 m=6（n=36/op，样本最多）       82.8     118.0      113.1       85.1    1.43×
====================================  ========  ========  =========  =========  ======

⚠️ **所以这里不写四个逐 op 数**，而理由是观察不是谨慎：**`RECV_GRAD` 在 S=2/m=4/δ=3 是
121.6，在 S=3/m=6 是 85.1 —— 绝对值差 43%**。**"换个规模可能换个数"从一句谨慎变成了一条
实测。** 写四个数只是把"从一次配置读一组数"这件事做得更细，病没变。

⚠️ **而说这件事别用"相对该跑合并中位"的偏差**——本线上这个取法用过两次，两次都把人带偏：
那个分母自己在四跑里从 **137.9 滑到 110.0 µs**，于是它**制造出不存在的方差**。``SEND_ACT``
在两个 trace 开关相同的跑之间**绝对值只动 +3.1%**（114.46 → 118.03），而相对各自那跑的中位
是 **−1.3% → +7.3%** —— 看着像符号翻转，**而翻的是分母**。**要比就比上面那张绝对值表。**

**四跑都站得住的子事实，只有一条**：``POST_RECV_ACT`` **始终低于合并中位，低 15.7–24.7%**
（四跑逐一：−15.7 / −19.9 / −19.5 / −24.7%）。
⚠️ **注意它不等于"``RECV_ACT`` 是最便宜的那个 op"——那句话四跑不成立**：δ=1 那跑里
``RECV_GRAD``（102.9）比 ``RECV_ACT``（116.3）更便宜。两句话很像，而只有前一句经得起四跑。
⚠️ **机制未量**（为什么 ``RECV_ACT`` 偏低），**不要替它编一个**。

⚠️⚠️ **而跨跑的绝对值比较本身带着一个约 14% 的未解释成分**（`gpu` 查出、监工逐位复核）。
下面是**同 op、同 stage、trace 开关也相同**（两跑都只 nvtx）的对照——能摆出来的最严格的
对照，而它仍然不干净：

=========================  ===========  =========  =======
op / stage                 S=2 m=4 δ=3  S=3 m=6    变化
=========================  ===========  =========  =======
``POST_RECV_GRAD`` s0           121.61     104.24   −14.3%
``POST_SEND_GRAD`` s1           118.74     102.44   −13.7%
``POST_RECV_ACT`` s1             93.36      83.21   −10.9%
``POST_SEND_ACT`` s0            114.46     119.22    +4.2%
=========================  ===========  =========  =======

**四个里三个在同一个 stage 上都掉了 11–14%**，而 stage 构成解释不了它（stage 已经控住了）。
两跑差的是模型 **4 层 S=2（每段 2 层）→ 3 层 S=3（每段 1 层）**，也可能只是机器负载——
⚠️ **这个机制同样未量，别替它编。**
⇒ **所以别拿两跑的绝对值去算差**：那个差里有一部分不是你要的信号。
⇒ **而"op 间跨度 1.30–1.48×"是跑内统计量，免疫这个位移**——这就是"该发布跑内跨度、不发布
跨跑逐 op 数"的定量理由。

> **口径（由这条线定下来的）：凡引用这类实测数，出处必须含规模**（S、m、δ、层数）**和
> trace 开关**，**不只提交号。** 理由就在上面两张表里：同一个提交换规模差 43%，而**连同
> op、同 stage、trace 开关都相同，跨跑仍差 14%**。只写提交号的出处**看起来**完整，而它
> 答不了"这个数是在什么形状、什么开关下量的"。

**同一提交、同一规模（S=2 m=4 δ=3、4 层）上另一跑用 `-t nvtx,cuda,nccl`，POST 中位是
135.75 µs** —— 那里面约 **19.8 µs
（15%）是 API 跟踪本身的开销**。**要算模型就用 116 那个数，不要用 136。**

**四个 ``POST_*`` 的拆分现在测过了**（上面那张逐 op 表），所以这一栏不再写一个数——**写哪个
都会对某个 op 错到 ~25%**。``WAIT_RECV`` 对 ``WAIT_SEND`` 的拆分**仍然未测**，所以那两栏写
"未测"而不是写一个猜的量级。 这一栏是在告诉读的人"该预期什么"——写错了，下一个人测出正确的值会
以为自己测错了（决策表 3.27a）。

⚠️ **这张表原来把 ``POST_*`` 写成"≈0"，那是错的，而且它是 12.3c 那个建模决定的一个后果，
不是一处笔误**（同一个决定在本仓库里留下六处"post 不花钱"的说法，见下面第 6 节）。

**为什么比卡 008 那张表多四个名字**（卡上列的是 ``POST_SEND`` / ``POST_RECV`` /
``WAIT_RECV`` / ``WAIT_SEND`` 四个）：一个 ``(stage, mb)`` 上**收发各有两次**——激活和梯度。
于是 ``WAIT_RECV/s1/mb3`` 这个名字在一个 iteration 里会出现**两次**（等激活、等梯度），
**join 到计划上就是二义的**；只能靠时间先后猜，而时间先后正是我们要测的东西，不能拿它当
输入。所以把"激活还是梯度"写进 op 名。**那四个前缀没动**，``name.startswith("WAIT_RECV")``
照样好用。

**和上游的 range 不会撞**：上游 `nvtx_range_push` 不给 ``msg`` 时用的是**点分**的函数路径
（``megatron.core.ssm...gdn.forward``，见 ``megatron/core/utils.py:3016-3033``），不含 ``/``。
按 ``"/" in name`` 就能把本包的 range 挑出来。

## 二、这些边界哪里**不准**（故意的）

**一处同步都不做**：没有 ``torch.cuda.synchronize()``、没有 ``event.synchronize()``、没有任何
为了"让边界准"而等的东西。NVTX 的 push/pop 是主机侧的，本来就不该等 GPU。理由是加一次同步
就会把非阻塞改造（12.1a、12.2）的效果整个抹掉，然后 nsys 画出一条漂亮的、完全错的流水线。
**宁要一张边界粗糙但诚实的图。** 代价就是下面这几条，读图时必须知道：

1. **这些 range 量的是"主机在这一段里忙什么"，不是"GPU 在这一段里算什么"。** ``F/s0/mb3``
   的跨度是**发起**那些 kernel 的时间，不是它们在 GPU 上执行的时间。CUDA 的 launch 是异步
   的，主机可以跑在 GPU 前面（队列满了才被顶住）。要读"GPU 真正在算什么"，看 nsys 里
   device 那几行落在哪个 range 之内，别把 range 本身当 kernel 的时长。
2. **``WAIT_RECV_*`` ≈ 0 有两个完全不同的原因，光看这个 range 分不出来。**

   * ① 链路真的快：H20 上通信只占一个 iteration 的 **2.0%**（由它推出的
     ``c/(f+b) ≈ 0.0102``，而 `gpu` 直接量的是 **0.011**，两条独立的路差 8%）——**这是我们
     预先分析出来的结论**，所以 H20 上 ``WAIT_RECV_*`` 几乎为零是预期结果，不是打错了；
     ⚠️ **这里原来写的是 0.78%，那个数作废了**（`oracle` 自己在
     ``tests_oracle/oracle_wallclock_gate.py`` 第 339 行写明：旧数**假设带宽 10 Gb/s 而实测
     是 36.6**，而且**漏了时延**，现值是同一个文件第 345 行的
     ``MINIMAL_GPT_COMM_SHARE = 0.020``）。⚠️ **而 0.78% 和括号里的 0.011 本来就对不上**：
     0.011 对应的份额是 2.0%，0.78% 推出来的是 0.0039（差 2.7 倍）——**数和反驳它的数写在
     同一个括号里**；
   * ② NCCL 的 ``Work.wait()`` 在 CUDA 张量上**可能根本不等字节落地**，只是在流上记一次
     依赖就返回（是否真的阻塞主机取决于 NCCL 的 blocking-wait 配置）。

   **所以不要把 ``WAIT_RECV_* ≈ 0`` 直接读成"链路没有代价"**——那就是"漂亮但错"的那张图。
   要分开这两种，得和 device 时间线上的 NCCL kernel 对一眼：原因 ② 下链路代价会表现为
   **device 上 kernel 之间的空档**，而它不落在任何 range 里。**这一条等真机确认。**
3. ⚠️ **``POST_*`` 不是 ≈0，这一条原来写错了。** 它包住的只是 ``isend`` / ``irecv`` 那一次
   调用本身，而**那一次调用实测中位 ~116 µs**（出处见第 1 节）——约等于一个 ``F`` 的 1.7%。
   原来写"≈0，不为零才是出事了"会让读图的人把**正常值当成故障**。
   **计时模型里通信节点时长仍然是 0**，那是一个**有界的建模选择**，不是对 POST 的描述：
   见第 6 节。
4. **嵌套只有一层**：本包从不在自己的一个 range 里再开一个，所以 nsys 里本包的 range 不会
   互套（上游的 range 会套在外层，那是另一回事）。

## 三、这一层的保障只有两条路

* **本机测得到的**：``range_name`` 的格式（监工的解析器只依赖它，3.17：格式是载重的，所以
  必须有断言钉着，**不能只写在 docstring 里**）；以及"名字是构建动作串时就算好的、执行路上
  不做字符串格式化"和"我们调的是上游那个 helper 而不是 ``torch.cuda.nvtx``"——这两条都是关于
  **代码路径**的断言，在 `tests/test_marks.py` 里按文本查。
* **只有真机才验得到的**：nsys 真的把这些 range 记下来、时间戳落在哪、第 2 节那三条"不准"
  到底有多不准。

除此之外没有第三条路。**不要为了"本机能测"去假冒 nsys 或 NCCL。**

## 四、名字在**构建动作串时**就算好

执行路上只是读一个字段（`Action.nvtx_work_name` / `nvtx_wait_name`），**不做字符串格式化**。
名字只依赖 ``(op, stage, mb)``，而这三个在计划里是静态的，所以这件事办得到。

但有一个细节：**`build_stage_program` 是每个 iteration 都调一次的**（`executor` 每一步都重建
一次 program），所以"构建时算好"并不等于"一个进程只算一次"。因此本模块留了
`pinned_range_name`：它把算过的名字存进一个进程级的 dict，**第一个 iteration 之后就只是查字典**
——formatting 一个进程只做一轮。上限是 10 × 本 rank 的微批数（比如 10 × 128），很小。

顺带：同样的 ``(op, stage, mb)`` 每次返回**同一个字符串对象**。上游
（``megatron/core/utils.py:2999-3004``）写明 range 名字的字符串对象若被 GC，**CUDA graph 下
nsys 会崩**，它自己也为此留了一个消息池；我们这个池让它拿到的本来就是同一个对象。

## 五、为什么用上游那两个 helper，而不是自己造一个开关

（这一节是 2026-12-07 监工改口径之后的结论，原来的做法是自己判开关 + 直接调
``torch.cuda.nvtx``。）

**只能有一个开关。** 上游 `nvtx_range_push` / `nvtx_range_pop`（``core/utils.py:3030-3084``）
自己查 ``_nvtx_enabled``，而那个标记由 ``configure_nvtx_profiling()`` 控制，
``training.py:4870`` 这样调它：

```python
if iteration == cfg.profiling.profile_step_start and cfg.profiling.nvtx_ranges:
    configure_nvtx_profiling(True)
```

于是 ``--profile --nvtx-ranges --profile-step-start N`` **把本包的 range 和上游的在同一刻
打开**。再自己造一个开关的世界里，用户会设了一个忘了另一个——而**忘了我们那个的症状是
"图是空的"，忘了上游那个的症状是"根本没进 profile 窗口"**，两种都长得像"profile 失败了"。

白拿的还有三样：

1. **"关掉时零成本"上游已经实现了**（它第一行就是 ``if not _nvtx_enabled: return``）；
2. **pop 时的一致性跟踪**：传 ``msg=`` 给 `nvtx_range_pop`，它会和自己栈顶的那个对一遍，
   不一致当场报错——漏一次 pop 会让之后所有 range 的嵌套都错，而那种错不报的话只会表现成
   "图很怪"。所以本包**push 和 pop 都传同一个 msg**；
3. **圈哪几个 iteration 的机制**：``profile_step_start`` / ``profile_step_end`` /
   ``profile_ranks``，以及在 ``profile_step_start`` 处调 ``cudaProfilerStart()``——所以
   ``nsys --capture-range=cudaProfilerApi`` 直接可用。**本包一行都不用加。**

**那两个开关只在 iteration 之间翻。** 开在训练主循环里 ``train_step`` 之前
（``training.py:4870``），关在 ``post_training_step_callbacks`` 里（``training.py:4325``），
两处都不在一次前向反向之内。所以本包的 push/pop 对**不会被开关从中间切开**——真被切开的话
上游那个一致性跟踪会在下一次 pop 报错（那是上游自己所有调用点共有的性质，不是本包引入的）。

## 六、计时模型里"通信节点时长 = 0"仍然成立，但它是一个**有界**的选择

**这条规矩的前提是：post 的开销小到在差值判据里看不出来——而那个前提是算过的，不是假定的**
（算于 `ebba9aa59`，2026-12-07）。

12.3c 让 `add_time` 给通信节点 0 时长。实测 post 要 ~116 µs（只 nvtx、S=2 m=4 δ=3、4 层，
出处见第 1 节），所以那个 0 是**错的描述**，
问题是它是不是**错得要紧**。两种用法的答案不同：

| 用法 | 这个 0 带来的偏差 |
|---|---|
| **12.7 那道闸**（`(makespan(δ=2) − makespan(δ=3)) / makespan(δ=2)`） | **≤ 0.19 个百分点** |
| **绝对 makespan**（12.7a 的"预测对实测"） | **系统性偏低 ≤ 1.05%** |

闸那一栏为什么这么小：**分子里两项都少算了同一批 post**（节点数不随 δ 变），所以大部分抵消，
只剩"落在关键路径上的那部分有多少"这点差别。扫了 S∈{2,3,4} × m∈{8,16,32} × `cost_comm`∈{0.5,5}：
每个 post 取实测中位（116 µs，占 ``F`` 的 1.71%；第 1 节那一跑）时**最大偏移 0.193 pp**；取强界 107.6 µs 时
**0.179 pp**；取免费界 36.5 µs 时 **0.061 pp**。而噪声底 1σ 是 **1.6 pp**、闸的门槛是
**12.6 pp** —— 偏移比噪声底小**八倍**。

⚠️ **抵消不是干净的，而且符号不固定**：`S=3, m=8, cost_comm=5` 那一格的闸值是**变大**的
（9.38% → 9.57%）。所以"模型偏乐观"这种一句话的说法是错的。

**余量**：偏移要越过 1.6 pp，每个 post 得涨到 ``F`` 的 **~10%**（实测是 1.7%，约 **6 倍余量**）。

**结论：不改模型，保留 0，并带上上面这个界。** 两件要分开记：

* **差值判据可以用它**（偏移 ≤0.19 pp，远在噪声底下）；
* ⚠️ **绝对 makespan 的"预测对实测"不该直接用它**——那里它系统性偏低约 1%，而那不是
  四舍五入误差，是一个有符号的已知偏差。

**怎么算的**（免得下一个人只能重做一遍）：把 `add_time` 的规则照抄一份、给通信节点加一个
时长 `p`，**并先用 `p=0` 和真的 `add_time` 对账**（20 多个配置 makespan 逐个相等）再看 `p>0`
的结果。换一个建模变体（传输从 ``SEND.end`` 起算而不是 ``SEND.start``）最大偏移一模一样，
所以这个结论不依赖那个选择。
"""

from __future__ import annotations

from typing import Dict, Tuple

from ..graph import is_usable_int

#: 前向计算，包住 `forward_step`。
F = "F"
#: 反向计算，包住 `backward_step`。
BW = "BW"
#: `isend` 激活那一次调用本身。
POST_SEND_ACT = "POST_SEND_ACT"
#: `isend` 梯度那一次调用本身。
POST_SEND_GRAD = "POST_SEND_GRAD"
#: `irecv` 激活那一次调用本身。
POST_RECV_ACT = "POST_RECV_ACT"
#: `irecv` 梯度那一次调用本身。
POST_RECV_GRAD = "POST_RECV_GRAD"
#: 前向之前等收激活那个 handle——**链路代价在这里**。
WAIT_RECV_ACT = "WAIT_RECV_ACT"
#: 反向之前等收梯度那个 handle——**链路代价在这里**。
WAIT_RECV_GRAD = "WAIT_RECV_GRAD"
#: deallocate 之前等发激活那个 handle（12.2）。
WAIT_SEND_ACT = "WAIT_SEND_ACT"
#: 收尾时等发梯度那个 handle。
WAIT_SEND_GRAD = "WAIT_SEND_GRAD"

#: 全部十个 op 名。`range_name` 只认这些，**写错一个字母会当场报错**，不会悄悄产出一个解析
#: 器认不出来的名字。
RANGE_OPS: Tuple[str, ...] = (
    F,
    BW,
    POST_SEND_ACT,
    POST_SEND_GRAD,
    POST_RECV_ACT,
    POST_RECV_GRAD,
    WAIT_RECV_ACT,
    WAIT_RECV_GRAD,
    WAIT_SEND_ACT,
    WAIT_SEND_GRAD,
)


def range_name(op: str, stage: int, mb: int) -> str:
    """``(op, stage, mb)`` → range 的名字。**监工的解析器唯一依赖的就是这个函数。**

    格式见本模块 docstring 第 1 节：``<op>/s<stage>/mb<mb>``，恰好三段。

    >>> range_name(F, 0, 3)
    'F/s0/mb3'
    >>> range_name(WAIT_RECV_ACT, 1, 13)
    'WAIT_RECV_ACT/s1/mb13'

    三种输入当场报错，因为它们都会产出一个解析器读不出来的名字：op 不在 `RANGE_OPS` 里、
    `stage` / `mb` 不是 `int`、`stage` / `mb` 是负数。``bool`` 也按"不是 int"拒绝——
    ``isinstance(True, int)`` 为真，不单独挡的话 ``range_name(F, True, 0)`` 会产出
    ``'F/s1/mb0'``，那是个**看着对**的名字。
    """
    if op not in RANGE_OPS:
        raise ValueError(f"没有这个 range op：{op!r}。只认 {list(RANGE_OPS)}")
    for label, value in (("stage", stage), ("mb", mb)):
        if not is_usable_int(value):
            raise TypeError(
                f"{label} 必须是 int，拿到 {type(value).__name__}（{value!r}）："
                f"名字里那一段要是十进制整数，解析器按 int() 读"
            )
        if value < 0:
            raise ValueError(f"{label} 不能是负数，拿到 {value}")
    return f"{op}/s{stage}/mb{mb}"


#: 进程级的名字池，见本模块 docstring 第 4 节。
_PINNED: Dict[Tuple[str, int, int], str] = {}


def pinned_range_name(op: str, stage: int, mb: int) -> str:
    """`range_name` 的结果，并且把那个字符串对象留在进程里。

    用它而不是直接用 `range_name`：`build_stage_program` 每个 iteration 都跑一次，所以直接算
    就是每个 iteration 重新格式化一遍所有名字。走这个池，**formatting 一个进程只做一轮**，
    之后都是查字典。

    附带的保证：同样的 ``(op, stage, mb)`` 每次返回**同一个对象**（不只是相等的两个字符串）。
    """
    key = (op, stage, mb)
    name = _PINNED.get(key)
    if name is None:
        name = range_name(op, stage, mb)
        _PINNED[key] = name
    return name
