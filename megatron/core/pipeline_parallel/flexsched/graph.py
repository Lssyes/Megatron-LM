# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""调度计划（plan）的数据结构。

本模块是整套设计的地基：调度器产出 `Plan`，post-processing 的 pass 往 `Node` 里补
字段，运行时按 `Plan` 顺序执行。完整的接口说明在本包 `docs/接口.md`，那份文档是
写调度器和写 pass 的人的唯一依据。

名字为什么不叫 `schedule_table`：上游 `core/pipeline_parallel/schedules.py` 里已经有
一个 `get_schedule_table`（基点提交第 1027 行），那是交错式的 `(微批, chunk)` 顺序
列表、不含通信，和本项目这个不是一回事。本项目一律叫**调度计划（plan）**。

`layer_group` 是整套设计里最关键的字段，它把"算哪一段"和"哪个 rank 执行"解耦：

* 依赖推导只看 `layer_group`，不看 `stage`（见 `Node.get_prev_key`）。
* 第一版非交错，`layer_group == stage`。
* 将来做交错或 V 形，`layer_group = num_stages * chunk + stage`，而 pass 和运行时
  **一行都不用改**。

本模块只依赖标准库。`from __future__ import annotations` 是必须的：`int | None` 这种
写法在 3.10 以下的解释器上只有当注解不被求值时才合法，而本仓库要能在系统自带的
3.9 上跑这些纯 Python 测试。
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Any


def is_usable_int(value: Any) -> bool:
    """`value` 能不能当一个整数用。**`bool` 不能。**

    `isinstance(True, int)` 在 Python 里为真，所以凡是"这个字段得是整数"的检查，只写
    `isinstance(value, int)` 都会**放 `True` / `False` 过去**，而且错得无声：`True` 会变成 1、
    `False` 会变成 0——**一个用户根本没写的数**。jsonl 里 `true` 正是这么静悄悄变成"1 段"的。

    **这个判据本包只有这一份定义**（决策表 4.7）。它原来在三个地方各写了一遍、每次只管住写它
    那个人眼前的那一个字段：`plan_io._read_max_in_flight_activations`、本模块的
    `_check_costs_are_usable`、`passes/pre_validate.py`。三处都写对了，**而谁都没有回头扫一遍
    同一个格式里其余的数字字段**，于是另外 15 个字段一直是敞着的。
    """
    return isinstance(value, int) and not isinstance(value, bool)


def is_usable_number(value: Any) -> bool:
    """`value` 能不能当一个实数用（整数也算）。**`bool` 不能**，理由同 `is_usable_int`。

    有限性和非负不在这里判：那两件是**按字段**定的（代价要非负有限，时间要非负，而 stage 号
    的上界取决于 `num_stages`），而这个判据只管"类型对不对"。
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)

#: `GraphConfig` 里哪几个字段是"代价"。调度器声明自己消费哪些代价字段时只能从这里挑
#: （见 `registry.register` 和 `docs/接口.md` 第 17 节）。
#: 单独列成常量，是因为读计划文件的那一层要据此判断 `costs` 那一节该不该出现，而
#: 它不该去 `GraphConfig` 里自己猜哪些字段算代价。
COST_FIELD_NAMES = ("cost_f", "cost_b", "cost_comm")


class OpType(enum.Enum):
    """一个节点做的那件事。第一版只有六个值，一个都不多。

    计算：

    * ``F``：前向。
    * ``BW``：反向。本版**不**拆成 B（算输入梯度）和 W（算权重梯度）两步——上游
      `backward_step` 是 ``keep_graph=False``，同一个 output_tensor 不能反向两次，
      也没法拆两步。

    通信：

    * ``SEND_ACT`` / ``RECV_ACT``：激活，顺着前向的方向走。
    * ``SEND_GRAD`` / ``RECV_GRAD``：梯度，顺着反向的方向走。

    第一版故意不放的值：``B`` / ``W``（Zero-Bubble 拆反向才要）、``R``（重算）、
    ``OFFLOAD_*``、``POST_VALIDATION*``。谁第一个需要，谁在自己的 PR 里加，并在说明
    里写明改了形状。

    落盘写的是成员的**名字**（``"F"`` / ``"SEND_ACT"``），不是序号，所以这里用
    ``enum.auto()`` 不影响文件格式。
    """

    F = enum.auto()
    BW = enum.auto()
    SEND_ACT = enum.auto()
    RECV_ACT = enum.auto()
    SEND_GRAD = enum.auto()
    RECV_GRAD = enum.auto()

    def is_computation(self) -> bool:
        """是不是计算节点（``F`` 或 ``BW``）。"""
        return self in (OpType.F, OpType.BW)

    def is_communication(self) -> bool:
        """是不是通信节点（四个 ``SEND_*`` / ``RECV_*``）。"""
        return self in (OpType.SEND_ACT, OpType.RECV_ACT, OpType.SEND_GRAD, OpType.RECV_GRAD)

    def is_send(self) -> bool:
        """是不是发送节点。"""
        return self in (OpType.SEND_ACT, OpType.SEND_GRAD)

    def is_recv(self) -> bool:
        """是不是接收节点。"""
        return self in (OpType.RECV_ACT, OpType.RECV_GRAD)

    def peer_type(self) -> OpType:
        """一次传输里对端那个节点的 op。

        配对关系：``SEND_ACT`` ↔ ``RECV_ACT``，``SEND_GRAD`` ↔ ``RECV_GRAD``。

        对计算节点调用是用法错误，抛 ``ValueError``。
        """
        peers = {
            OpType.SEND_ACT: OpType.RECV_ACT,
            OpType.RECV_ACT: OpType.SEND_ACT,
            OpType.SEND_GRAD: OpType.RECV_GRAD,
            OpType.RECV_GRAD: OpType.SEND_GRAD,
        }
        if self not in peers:
            raise ValueError(f"peer_type() 只对通信节点有意义，{self.name} 是计算 op")
        return peers[self]


@dataclass(frozen=True)
class NodeKey:
    """一个计算节点在整张图里的唯一身份：做什么、哪个层组、哪个微批。

    **不含 ``stage``**，这是故意的：``layer_group`` 已经定位到"算哪一段"，"哪个 rank
    执行"是另一回事。所以同一个 key 在任何调度形态下指的都是同一件计算。

    不可变、可哈希，所以能当 dict 的键用——pass 2 推依赖时就是拿它查前驱。
    """

    op: OpType
    layer_group: int
    mb: int


@dataclass
class Node:
    """调度计划里的一个节点。**可变**，因为 pass 要往里填字段。

    谁有权填哪些字段，这条边界是硬的：

    * **调度器只填前四个**：``op`` / ``stage`` / ``mb`` / ``layer_group``。
    * **其余六个一律由 post-processing 的 pass 填**，默认 ``None``。调度器写了它们
      就是越界。

    字段的声明顺序就是 jsonl 的落盘顺序（见 `plan_io.NODE_FIELDS`，有测试把守）。
    """

    op: OpType
    stage: int
    mb: int
    layer_group: int
    recv_peer_stage: int | None = None
    send_peer_stage: int | None = None
    comm_peer_stage: int | None = None
    comm_pair_id: int | None = None
    start_time: float | None = None
    end_time: float | None = None

    def key(self) -> NodeKey:
        """本节点的身份，见 `NodeKey`。"""
        return NodeKey(op=self.op, layer_group=self.layer_group, mb=self.mb)

    def get_prev_key(self, n_layer_groups: int) -> NodeKey | None:
        """本节点那个唯一前驱的 key；没有前驱就返回 ``None``。

        **这是依赖推导的唯一来源**，pass 2 全靠它；别处不许另写一份依赖规则。语义：

        * ``F``：``layer_group == 0`` 是第一组，没有前驱，返回 ``None``；否则前驱是
          **上一个层组、同一个微批的 ``F``**。
        * ``BW``：最后一个层组（``layer_group + 1 == n_layer_groups``）的前驱是**同一个
          层组、同一个微批的 ``F``**——前向做到头，紧接着就是反向；否则前驱是**下一个
          层组、同一个微批的 ``BW``**，梯度从下游回来。

        注意前驱永远是同一个 ``mb``：跨微批没有依赖，这正是流水线能并起来的原因。

        抛错：

        * 对通信节点调用是用法错误，抛 ``ValueError``。通信节点的依赖由 pass 4 在插
          收发节点时按 ``comm_pair_id`` 建立，不走这里。
        * ``layer_group`` 越界（``layer_group + 1 > n_layer_groups``）断言失败。
        """
        if not self.op.is_computation():
            raise ValueError(f"get_prev_key() 只对计算节点有意义，{self.op.name} 是通信 op")
        assert self.layer_group + 1 <= n_layer_groups, (
            f"layer_group 越界：layer_group={self.layer_group}，"
            f"n_layer_groups={n_layer_groups}"
        )
        if self.op is OpType.F:
            if self.layer_group == 0:
                return None
            return NodeKey(op=OpType.F, layer_group=self.layer_group - 1, mb=self.mb)
        if self.layer_group + 1 == n_layer_groups:
            return NodeKey(op=OpType.F, layer_group=self.layer_group, mb=self.mb)
        return NodeKey(op=OpType.BW, layer_group=self.layer_group + 1, mb=self.mb)


@dataclass
class Plan:
    """一份完整的调度计划。

    ``stages`` 的**外层下标就是 stage**：``stages[i]`` 是 stage i 要按顺序执行的那串
    节点。pass 1 会断言 ``stages[i]`` 里每个节点的 ``stage`` 都等于 ``i``。

    ``produced_by`` 原样记下生成它的调度器名字加参数（例如
    ``"h1f1b(cost_comm=(218.7,))"``），只为复现和对账，不参与任何判断。

    ``max_in_flight_activations``：**这份计划自己声明的在飞激活数上限**（技术方案 12.4）。
    非阻塞之后新的约束是显存而不是死锁——δ 越大在飞的激活越多——所以手写计划可以声明一个
    上限，超了就报错。

    **``None`` 的意思是"这份计划不声明上限"，不是"关掉检查"。** 两者差别很大，别混：

    * 峰值**照算、照报告**（`passes.in_flight_activation_peaks(plan)` 随时可取），只是
      **不拦**；
    * **没有任何开关能把这项检查关掉。** 决策表 4.7 的教训就是"一个默认关掉的检查器等于
      没有"，而"把上限设成 ``None`` 就不查了"正是这条最容易被钻的地方——想让一份超限的计划
      过关，**只能去改计划或者改上限的声明**，不能把检查本身弄没。

    为什么上限是**字段**而不是 pass 的参数：它是**这份计划自己的属性**（手写计划声明"我最多
    让多少个激活同时在飞"），不是调用方临时传的选项。放字段上，`run_passes(plan, config)` 的
    签名一个字都不用动，计划文件里写的值也就能一路传到检查那里；做成参数的话，调用链上**没
    有谁供得上这个值**，那就是个空壳（决策表 1.6）。
    """

    num_stages: int
    num_microbatches: int
    num_layer_groups: int
    produced_by: str
    stages: list[list[Node]]
    # 写成 `int | None` 而不是 `Optional[int]`：同一个类型，而本文件（以及 `Node` 的六个
    # pass 字段）一律用这种写法；`from __future__ import annotations` 让它在 3.9 上也合法。
    max_in_flight_activations: int | None = None


@dataclass(frozen=True)
class GraphConfig:
    """调度器的输入：规模和代价。不可变、可哈希。

    三个代价字段必须是**元组**（为了不可变、可哈希），长度是硬约束：

    * ``cost_f`` / ``cost_b``：长度 ``num_stages``，**逐 stage**，所以支持异构。
    * ``cost_comm``：长度 ``num_stages - 1``，**逐链路**；``cost_comm[i]`` 是 stage i
      与 stage i+1 之间**一次**传输的耗时。``num_stages == 1`` 时它是空元组。

    为什么 ``cost_comm`` 一定要逐链路：H-1F1B 的每级预热数是
    ``δ_i = 1 + ⌈2·c_i / (f + b)⌉``，要的就是逐链路的 ``c_i``。借来的 zero-bubble
    代码里它是单个 float，对同构集群够用，对"异构 + 一条慢链路"这个场景根本不够。

    单位由调用方统一（第一版的计划文件用毫秒），本模块只做长度校验，不关心单位。

    ``num_layer_groups`` 第一版等于 ``num_stages``，但**故意不在这里跨字段校验**：将来
    做交错时它会是 ``num_stages * chunk 数``，那时不该来改这里。
    """

    num_stages: int
    num_microbatches: int
    cost_f: tuple[float, ...]
    cost_b: tuple[float, ...]
    cost_comm: tuple[float, ...]
    num_layer_groups: int

    def __post_init__(self) -> None:
        """校验规模、三个长度，以及每一项的取值。不对就抛 ``ValueError``，**不补默认值**。

        三个规模字段**先查类型再比大小**，顺序是有意的：`bool` 要挡掉（`True` 会当成 1 段
        通过，见 `is_usable_int`），而非数字的值（比如 `"2"`）若直接去比 `< 1` 会抛
        ``TypeError``，那和本类其余的 ``ValueError`` 不一致。

        **这三个字段走不到 jsonl 那一层**（`GraphConfig` 是入口脚本和调度器现场构造的，不从
        计划文件读），所以它们只能在这里拦——这也是为什么同一个洞要在两个地方各补一次。
        """
        for name in ("num_stages", "num_microbatches", "num_layer_groups"):
            value = getattr(self, name)
            if not is_usable_int(value):
                raise ValueError(
                    f"{name} 必须是整数，拿到 {type(value).__name__}（{value!r}）。"
                    f"注意 bool 不算整数：True 会被当成 1"
                )
            if value < 1:
                raise ValueError(f"{name} 至少是 1，拿到 {value}")
        wanted = (
            ("cost_f", self.cost_f, self.num_stages),
            ("cost_b", self.cost_b, self.num_stages),
            ("cost_comm", self.cost_comm, self.num_stages - 1),
        )
        for name, value, want in wanted:
            if not isinstance(value, tuple):
                raise ValueError(
                    f"{name} 必须是元组（不可变、可哈希），拿到 {type(value).__name__}"
                )
            if len(value) != want:
                raise ValueError(f"{name} 的长度必须是 {want}，拿到 {len(value)}")
            _check_costs_are_usable(name, value)


def _check_costs_are_usable(name: str, values: tuple) -> None:
    """代价的每一项都必须是**非负的有限实数**。

    为什么在这里拦，而不是让每个调度器自己查：H-1F1B 的 `δ_i = 1 + ⌈2·c_i/(f+b)⌉` 要除以
    `f + b`，所以"代价能不能用"是**所有看代价的调度器共同的前提**，不是某一个调度器的私事。
    放在这里，每个调度器就不用各写一遍，也不会有人漏写。

    逐项拦住三种：

    * **负数**：代价是耗时，负耗时没有意义；放进式 (11) 会算出比 1 小的 δ，再被 `max` 之类
      掩盖掉，变成静默的错调度。
    * ``NaN``：任何比较都是假，`⌈⌉` 会炸或者给出垃圾，而且会一路传染。
    * ``inf``：`2·inf/(f+b)` 还是 `inf`，`math.ceil(inf)` 直接抛 ``OverflowError``——报错
      信息里看不出是哪个字段的哪一项。

    不拦"全 0"：`cost_comm` 全 0 是合法的（链路快到可忽略），H-1F1B 在那种输入下退化成
    `1f1b`。只有**分母** `f + b` 不能为 0，那是用到它的调度器自己的前提，由它自己查。
    """
    for index, value in enumerate(values):
        if not is_usable_number(value):
            raise ValueError(
                f"{name}[{index}] 必须是数，拿到 {value!r}（{type(value).__name__}）"
            )
        if not math.isfinite(value):
            raise ValueError(f"{name}[{index}] 必须是有限的数，拿到 {value!r}")
        if value < 0:
            raise ValueError(f"{name}[{index}] 不能是负数（代价是耗时），拿到 {value!r}")
