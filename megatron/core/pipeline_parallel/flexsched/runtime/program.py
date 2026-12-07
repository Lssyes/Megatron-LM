# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""把一份计划翻译成"这个 stage 应当依次发生哪些动作"，并把调度决策全算完。

**纯 Python，不依赖 torch。** 这是运行时的大脑：薄层拿到 `StageProgram` 之后只是照着
`actions` 一条条调上游函数，不做任何判断。

一次遍历同时算出四样上游在 1F1B 里硬编码、我们必须自己从计划导出的东西
（对照 `megatron/core/pipeline_parallel/schedules.py` 基点提交的行号）：

============================  =====================================================
上游怎么算                     我们怎么算
============================  =====================================================
`max_outstanding_backprops`    在飞前向数的峰值（`2365-2367` 是 `num_warmup + 1`）
= `num_warmup + 1`
grad sync 在哪一步打开         本 stage **最后一个** ``BW`` 之前（`2522`、`2552`）
`check_first_val_step` 的      本 stage **第一个** ``F``（`2437`、`2487`）
`cond`
反向该用哪个微批的激活         **按微批号取**，不是 FIFO（上游 `2517-2518` 的
                               `input_tensors.pop(0)` 是 1F1B 专有的）
============================  =====================================================

还有一条上游没有、我们必须自己摆对的：``deallocate_output_tensor`` 的位置。顺序必须是
**发出去 → deallocate → 反向**，因为 `config.deallocate_pipeline_outputs=True` 时
`custom_backward`（`schedules.py:238`）会断言 `output.numel() == 1`。本模块把
``DEALLOCATE`` 插在该微批的 ``SEND_ACT`` 之后；本 stage 没有 ``SEND_ACT``（末段）时紧跟在
``F`` 之后——上游在末段也是照样调的（`send_forward` 在末段是空操作）。

**NVTX range 的名字也在这里算好**（卡 008），存在每条动作上，于是执行路上只是读一个字段，
不做字符串格式化。名字的格式、以及为什么 ``WAIT_RECV_*`` 必须单独成一个 range，见 `marks.py`。
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Optional

from . import marks
from ..graph import Node, OpType, Plan


class ActionKind(enum.Enum):
    """薄层要做的一件事。**和 `OpType` 不是一一对应**：

    * 一个 ``F`` 可能产出 ``FORWARD`` 加一个 ``DEALLOCATE``；
    * ``ENABLE_GRAD_SYNC`` 在计划里没有对应节点，是从"最后一个 ``BW``"导出的。
    """

    RECV_FORWARD = enum.auto()
    SEND_FORWARD = enum.auto()
    RECV_BACKWARD = enum.auto()
    SEND_BACKWARD = enum.auto()
    FORWARD = enum.auto()
    BACKWARD = enum.auto()
    DEALLOCATE = enum.auto()
    ENABLE_GRAD_SYNC = enum.auto()


@dataclass(frozen=True)
class Action:
    """动作串里的一条。

    `mb` 是微批号；`ENABLE_GRAD_SYNC` 没有微批号，是 ``None``。

    `peer_stage` 只有通信动作有：**对端的 stage**。薄层拿它只为断言和报错，真正的收发方向
    由 `kind` 决定——上游那四个原语自己知道往 prev 还是 next 走。

    `peer_stage` 会在构造时和 `op` 推出来的方向对一遍（见 `_communication_action`），
    对不上就报错——运行时按 `op` 决定往哪边发，所以这两者必须一致。

    两个 `nvtx_*_name` 是**这一条动作要打的 NVTX range 名字，在这里就算好**，于是执行路上
    只是读一个字段，不做字符串格式化（卡 008）。格式和十个 op 名见 `marks.py`。

    * `nvtx_work_name`：包住这条动作**干的那件事**——`F`/`BW` 的计算，或 `POST_*` 的那一次
      `isend`/`irecv` 调用。`DEALLOCATE` 和 `ENABLE_GRAD_SYNC` 没有（卡 008 没要这两个）。
    * `nvtx_wait_name`：包住这条动作**开头那次 `handle.wait()`**，**单独成一个 range，不和
      `nvtx_work_name` 合并**——`WAIT_RECV_*` 的跨度就是预测图里那条斜箭头的水平跨度，折进
      计算 range 里叠图就没有可对的东西了。只有三种动作有：`FORWARD`（等收激活）、
      `BACKWARD`（等收梯度）、`DEALLOCATE`（等发激活，12.2）。

    两个字段只有本 stage 真的会做那件事时才填（比如末段不发激活，它的 `DEALLOCATE` 就没有
    `nvtx_wait_name`）：填了却没人打的名字是个陷阱，而 `None` 配上执行器那边本来就有的
    `if program.receives_activations` / `if buffers.holds(...)` 一一对应。
    """

    kind: ActionKind
    mb: Optional[int] = None
    peer_stage: Optional[int] = None
    comm_pair_id: Optional[int] = None
    nvtx_work_name: Optional[str] = None
    nvtx_wait_name: Optional[str] = None


@dataclass(frozen=True)
class StageProgram:
    """一个 stage 要执行的全部东西：动作串，加上薄层需要的几个数。

    `max_outstanding_backprops` 是**在飞前向数的峰值**（前向做完、反向还没做的微批数）。
    非交错 1F1B 下它等于该 stage 的启动数 `launch[stage]`，也就是上游的
    `num_warmup_microbatches + 1`，但我们是从计划实际数出来的，所以换任何调度形态都对。

    `first_forward_mb` / `last_backward_mb` 分别是本 stage 第一个 ``F``、最后一个 ``BW``
    的微批号。薄层拿前者算 `check_first_val_step` 的 `cond`，后者只为自检——grad sync 的
    位置已经以 ``ENABLE_GRAD_SYNC`` 动作的形式摆在串里了。

    四个 `receives_*` / `sends_*` 说明本 stage 在**这份计划里**到底收不收发不发。首段不收
    激活、末段不发激活也不收梯度，于是薄层知道该把 `input_tensor` 之类填 ``None``，而不是
    去缓冲表里找一个根本没存进去的东西。
    """

    stage: int
    num_microbatches: int
    actions: tuple[Action, ...]
    max_outstanding_backprops: int
    first_forward_mb: int
    last_backward_mb: int
    receives_activations: bool
    sends_activations: bool
    receives_gradients: bool
    sends_gradients: bool
    #: 本 stage 的前向按**执行次序**排出来的微批号。`forward_order[i]` 是第 i 个前向做的那个
    #: 微批，所以 `forward_order.index(mb)` 就是上游那个"第几个前向"的计数器。
    #: 前向按微批号递增写的计划（展开器产出的都是）里它等于 `(0, 1, 2, ...)`。
    forward_order: tuple[int, ...] = ()

    def checkpoint_activations_microbatch(
        self, mb: int, num_microbatches_with_partial_activation_checkpoints: Optional[int]
    ) -> Optional[bool]:
        """这个微批要不要把所有层的激活都存下来。

        照上游的算法（`schedules.py:2411-2417`、`2466-2472`）：没开那个配置就返回 ``None``
        （上游用 ``None`` 表示"这一项不管"），开了就按
        ``第几个前向 % max_outstanding_backprops >= 那个数`` 判。

        ⚠️ **"第几个前向"用的是 `forward_order` 里的下标，不是微批号。**
        这里原来直接拿微批号当"第几个前向"，依据是"展开器保证每个 stage 的前向按微批号递增
        发"——**而手写计划这条路绕开展开器**，`F1, F0, …` 这样的计划整条 pass 链都放行
        （2026-12-07 实测）。于是那个依据在手写这条路上不成立，窗口会按错的序号算，
        **而且不报错**。

        现在不再需要那个依据：序号从**节点在本 stage 列表里的位置**数出来，所以乱序的手写
        计划**算得对**，而不是"被拒"或者"被断言拦住"。前向按序写的计划下
        ``forward_order.index(mb) == mb``，所以行为和原来逐位相同（有测试钉住）。
        """
        if num_microbatches_with_partial_activation_checkpoints is None:
            return None
        return (
            self.forward_index(mb) % self.max_outstanding_backprops
            >= num_microbatches_with_partial_activation_checkpoints
        )

    def forward_index(self, mb: int) -> int:
        """这个微批的前向是本 stage 的**第几个**前向（0 起）。

        上游那个计数器是"第几个前向"，而本包的节点表里那件事就是 `forward_order` 的下标。
        """
        try:
            return self.forward_order.index(mb)
        except ValueError:
            raise ValueError(
                f"stage {self.stage} 上没有微批 {mb} 的前向：本 stage 的前向次序是 "
                f"{list(self.forward_order)}"
            ) from None


def build_stage_program(plan: Plan, stage: int) -> StageProgram:
    """一份计划 + 一个 stage → 这个 stage 的动作串和那几个数。

    只看 ``plan.stages[stage]``，**每个 rank 各自算自己的**，不广播（zero-bubble 那边是
    单个 rank 算完再 `all_gather_object`，它那么做是为了绕 ILP 求解的不确定性，我们没有
    ILP）。

    跨卡还是同卡，只看 ``comm_peer_stage`` 是不是等于本 stage，**绝不看 `chunk` 的奇偶**
    （决策表 4.6）。

    计划不自洽就抛 ``ValueError``，消息里点出是哪个节点——pass 1 本该先拦住这些，这里是
    第二道，因为运行时拿到坏计划的后果是静默错数据。
    """
    if not 0 <= stage < plan.num_stages:
        raise ValueError(f"stage={stage} 越界，计划里 num_stages={plan.num_stages}")

    nodes = plan.stages[stage]
    _check_nodes_belong_here(nodes, stage)

    last_backward_index = _last_index(nodes, OpType.BW)
    sends_by_mb = {node.mb for node in nodes if node.op is OpType.SEND_ACT}

    actions: list[Action] = []
    in_flight = 0
    peak_in_flight = 0
    first_forward_mb: Optional[int] = None
    last_backward_mb: Optional[int] = None
    # 前向的**执行次序**，用来回答"这是第几个前向"。从位置数，所以不依赖"前向按微批号递增"
    # 那个假设（见 `StageProgram.checkpoint_activations_microbatch`）。
    forward_order: list[int] = []

    # DEALLOCATE 要插在**该微批 BACKWARD 的紧前面**，不是发送的紧后面（12.2，review 实测）。
    # 发送的紧后面 wait 会把重叠窗口压成 0——那就成了"带额外步骤的阻塞发送"，在慢链路上
    # 每微批每 stage 白付一次传输时间，而 12.7 第 4 条会把它读成"δ 没用"。
    # 真正的 deadline 是 BACKWARD：`custom_backward` 断言 `output.numel() == 1`，所以必须
    # 在它之前 deallocate；而 deallocate 之前必须等到那次 isend（不然是 use-after-free）。
    # 于是顺序是：发 → …别的活…… → 等 send handle → deallocate → 反向。
    # NVTX range 的名字在这里算好，执行路上只读字段（卡 008）。`receives_*` 要等遍历完才
    # 算得出来，但"本 stage 收不收"这件事每个微批一致（`_uniform_presence` 就是在查这个），
    # 所以这里直接按节点有没有来定：有 RECV_ACT 节点才填 FORWARD 的等待名字。
    recvs_act = any(node.op is OpType.RECV_ACT for node in nodes)
    recvs_grad = any(node.op is OpType.RECV_GRAD for node in nodes)

    for index, node in enumerate(nodes):
        if node.op is OpType.F:
            if first_forward_mb is None:
                first_forward_mb = node.mb
            forward_order.append(node.mb)
            actions.append(
                Action(
                    kind=ActionKind.FORWARD,
                    mb=node.mb,
                    nvtx_work_name=marks.pinned_range_name(marks.F, stage, node.mb),
                    nvtx_wait_name=(
                        marks.pinned_range_name(marks.WAIT_RECV_ACT, stage, node.mb)
                        if recvs_act
                        else None
                    ),
                )
            )
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
        elif node.op is OpType.BW:
            # 先 deallocate（顺带等到那次 isend），再反向。
            actions.append(
                Action(
                    kind=ActionKind.DEALLOCATE,
                    mb=node.mb,
                    # 本 stage 这个微批真的发过激活，才有 send handle 要等。
                    nvtx_wait_name=(
                        marks.pinned_range_name(marks.WAIT_SEND_ACT, stage, node.mb)
                        if node.mb in sends_by_mb
                        else None
                    ),
                )
            )
            if index == last_backward_index:
                actions.append(Action(kind=ActionKind.ENABLE_GRAD_SYNC))
            actions.append(
                Action(
                    kind=ActionKind.BACKWARD,
                    mb=node.mb,
                    nvtx_work_name=marks.pinned_range_name(marks.BW, stage, node.mb),
                    nvtx_wait_name=(
                        marks.pinned_range_name(marks.WAIT_RECV_GRAD, stage, node.mb)
                        if recvs_grad
                        else None
                    ),
                )
            )
            last_backward_mb = node.mb
            in_flight -= 1
        else:
            # 12.1a：**逐个 post，不攒批**。所以这里一个通信节点就是一条动作，没有批号。
            actions.append(_communication_action(node, stage, plan.num_stages))

    if first_forward_mb is None or last_backward_mb is None:
        raise ValueError(
            f"stage {stage} 的节点里没有前向或没有反向（前向 {first_forward_mb}、"
            f"反向 {last_backward_mb}）：第一版每个 stage 都要有"
        )

    _check_send_precedes_deallocate(actions, stage)

    return StageProgram(
        stage=stage,
        num_microbatches=plan.num_microbatches,
        actions=tuple(actions),
        max_outstanding_backprops=peak_in_flight,
        first_forward_mb=first_forward_mb,
        last_backward_mb=last_backward_mb,
        receives_activations=_uniform_presence(nodes, OpType.RECV_ACT, plan, stage),
        sends_activations=_uniform_presence(nodes, OpType.SEND_ACT, plan, stage),
        receives_gradients=_uniform_presence(nodes, OpType.RECV_GRAD, plan, stage),
        sends_gradients=_uniform_presence(nodes, OpType.SEND_GRAD, plan, stage),
        forward_order=tuple(forward_order),
    )


def _communication_action(node: Node, stage: int, num_stages: int) -> Action:
    """一个通信节点 → 一条通信动作，并校验它的对端和方向对得上。

    **为什么要在这里断言**（决策表 4.6，`review` 的 P2-7）：收发往哪边走**完全由 `op` 推**
    （`SEND_ACT` → next、`RECV_ACT` → prev …… 见 `executor`/`transport`）。于是一份把
    `SEND_ACT` 的 `comm_peer_stage` 填成 `stage-1` 的计划，若只查"不是 None、不等于自己"，
    仍然会**往 next 发**——数据静默发给错的对端。第一版线性非交错下 pass 3 不会产出这种计划，
    所以今天没有可复现的输入；但 4.6 要守的就是这条，而守它的断言本来不存在。
    """
    if node.comm_peer_stage is None:
        raise ValueError(
            f"stage {stage} 的 {node.op.name}(mb={node.mb}) 没填 comm_peer_stage："
            f"插收发节点那个 pass 该填上它"
        )
    if node.comm_peer_stage == stage:
        raise ValueError(
            f"stage {stage} 的 {node.op.name}(mb={node.mb}) 的 comm_peer_stage 就是自己："
            f"同卡交接不该留成通信节点"
        )
    kinds = {
        OpType.RECV_ACT: ActionKind.RECV_FORWARD,
        OpType.SEND_ACT: ActionKind.SEND_FORWARD,
        OpType.RECV_GRAD: ActionKind.RECV_BACKWARD,
        OpType.SEND_GRAD: ActionKind.SEND_BACKWARD,
    }
    # 每种通信节点打哪个 range：包住的是 `isend` / `irecv` 那一次调用本身。
    # ⚠️ **这里原来写"时长应当 ≈0，不为零说明 post 被阻塞了，那是出事了"——反了。**
    # 实测单次 post 中位 **~116 µs**（`gpu` 卡 019，2026-12-07，提交 `2f3986d16`，只跟踪
    # nvtx，**规模 S=2 / m=4 / δ=3、4 层**；那是四个 op 的**合并**中位，逐 op 跨 1.30–1.48×，
    # 所以别拿它当某一个 op 的值——详见 `marks.py` 第 1 节）。约一个 `F` 的 1.7%。
    # **所以 ~116 µs 才是正常值，把它当故障才是误判。**
    # 计时模型里通信节点时长仍记 0，那是一个**有界的建模选择**（界见 `marks.py` 第 6 节），
    # 不是对 post 实际耗时的描述。
    range_ops = {
        OpType.RECV_ACT: marks.POST_RECV_ACT,
        OpType.SEND_ACT: marks.POST_SEND_ACT,
        OpType.RECV_GRAD: marks.POST_RECV_GRAD,
        OpType.SEND_GRAD: marks.POST_SEND_GRAD,
    }
    kind = kinds[node.op]
    # 朝 next 的是"发激活"和"收梯度"；朝 prev 的是"收激活"和"发梯度"。
    to_next = kind in (ActionKind.SEND_FORWARD, ActionKind.RECV_BACKWARD)
    expected = stage + 1 if to_next else stage - 1
    if node.comm_peer_stage != expected:
        raise ValueError(
            f"stage {stage} 的 {node.op.name}(mb={node.mb}) 填的 comm_peer_stage="
            f"{node.comm_peer_stage}，但按 op 推出来的方向是"
            f"{'next' if to_next else 'prev'}，对端应当是 {expected}。"
            f"运行时按 op 决定往哪边发，所以这种计划会把数据静默发给错的对端"
        )
    if not 0 <= node.comm_peer_stage < num_stages:
        raise ValueError(
            f"stage {stage} 的 {node.op.name}(mb={node.mb}) 的对端 {node.comm_peer_stage} "
            f"越界（num_stages={num_stages}）"
        )
    return Action(
        kind=kind,
        mb=node.mb,
        peer_stage=node.comm_peer_stage,
        comm_pair_id=node.comm_pair_id,
        nvtx_work_name=marks.pinned_range_name(range_ops[node.op], stage, node.mb),
    )


def _check_nodes_belong_here(nodes, stage: int) -> None:
    """`plan.stages[i]` 里每个节点的 `stage` 都必须等于 `i`。"""
    for index, node in enumerate(nodes):
        if node.stage != stage:
            raise ValueError(
                f"plan.stages[{stage}] 的第 {index} 个节点写的是 stage={node.stage}："
                f"外层下标就是 stage"
            )


def _last_index(nodes, op: OpType) -> int:
    """最后一个该 op 的下标；没有就返回 -1。"""
    for index in range(len(nodes) - 1, -1, -1):
        if nodes[index].op is op:
            return index
    return -1


def _uniform_presence(nodes, op: OpType, plan: Plan, stage: int) -> bool:
    """本 stage 对这种通信节点是"每个微批都有"还是"一个都没有"。

    第一版非交错、线性流水线，所以只可能是这两种。出现"有些微批有、有些没有"说明计划错了，
    而那种错往后会变成"某个微批静默少收一次"，所以在这里就拦住。
    """
    count = sum(1 for node in nodes if node.op is op)
    if count == 0:
        return False
    if count == plan.num_microbatches:
        return True
    raise ValueError(
        f"stage {stage} 有 {count} 个 {op.name}，但 num_microbatches="
        f"{plan.num_microbatches}：第一版要么每个微批一个，要么一个都没有"
    )


def _check_send_precedes_deallocate(actions, stage: int) -> None:
    """每个发出去的微批，`SEND_FORWARD` 必须排在它的 `DEALLOCATE` 之前。

    **为什么换成查这一条**：`DEALLOCATE` 现在是在每个 `BW` 的紧前面**生成**的（12.2），
    所以"反向之前没 deallocate""同一个微批 deallocate 两次"都已经不可能发生——查它们就成了
    永不触发的检查，而永不触发的检查是陷阱（和删 `CommDeadlockError` 同一个道理）。

    但**另一件**仍然可能：计划若把 `SEND_ACT` 排到 `BW` 之后（pass 4 出错，或手写计划写反），
    动作串就成了 `… d(mb) B(mb) … sF(mb)`。那时 `DEALLOCATE` 处没有 handle 可等（会被跳过），
    然后**把一块已经被 deallocate 的张量发出去**——`deallocate_output_tensor` 已经把存储换成
    `empty((1,))`，于是发出去的是垃圾，**不报错、是静默的错数据**。所以这一条要查。
    """
    deallocated: dict = {}
    for position, action in enumerate(actions):
        if action.kind is ActionKind.DEALLOCATE:
            if action.mb in deallocated:
                raise ValueError(f"stage {stage} 的微批 {action.mb} 被 deallocate 了两次")
            deallocated[action.mb] = position
        elif action.kind is ActionKind.SEND_FORWARD and action.mb in deallocated:
            raise ValueError(
                f"stage {stage} 的微批 {action.mb} 在 deallocate 之后才发激活："
                f"那会把一块已经被换成 empty((1,)) 的张量发出去，静默错数据。"
                f"顺序必须是 发 → deallocate → 反向"
            )
