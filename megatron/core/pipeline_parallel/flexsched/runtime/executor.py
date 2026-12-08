# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""薄层：照着动作串调上游函数的哑执行器。

**本文件依赖 torch 和本仓库其他模块**，所以在没有 torch 的机器上 import 不了。调度决策一条
都不在这里——全在 `program.py` 里算完了（纯 Python，本机可测）。本文件只做三件事：

1. 把上游那 15 个 keyword-only 参数接住，照抄它的前后处理（计时器、grad sync 的开关、
   收尾四件）；
2. 按 `StageProgram.actions` 一条条调上游函数；
3. 把第一版不支持的情形**报错退出**，不绕。

**不要在这里加 `if`。** 看到需要按调度形态分支的地方，说明 `program.py` 少算了一样东西，
该去那边补——那边本机测得到，这里测不到。

NVTX 标记（卡 008）也照这个分法：**名字全在 `program.py` 算好**（存在动作上），本文件只负责
把它交给上游那两个 helper。**本包没有自己的开关**——开关是上游的 `_nvtx_enabled`，所以
`--profile --nvtx-ranges --profile-step-start N` 把本包的 range 和上游的在同一刻打开。名字的
格式、这些 range 的边界"不准在哪"、以及为什么不自己造开关，见 `marks.py` 的 docstring。
"""

from __future__ import annotations

import contextlib
from typing import Any, Callable, Iterator, List, Optional, Union

import torch

from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.schedules import (
    _build_default_pg_collection,
    backward_step,
    check_first_val_step,
    clear_embedding_activation_buffer,
    deallocate_output_tensor,
    finish_embedding_wgrad_compute,
    forward_step,
    get_tensor_shapes,
)
from megatron.core.utils import get_model_config, nvtx_range_pop, nvtx_range_push

from . import dispatch, marks
from .buffers import MicrobatchBuffers, Slot
from .transport import P2PTransport, refuse_variable_seq_lengths
from .program import ActionKind, build_stage_program

try:  # pragma: no cover - 真机才有
    from megatron.core.cuda_graphs import create_cudagraphs
except ImportError:  # pragma: no cover
    create_cudagraphs = None


#: 收尾那一圈等 send handle 时，每个槽位对应哪个 range op。收尾那一圈不在动作串里（它兜的是
#: "没有别的等待点"的那些 handle），所以它的名字只能在那里取，取法是查 `marks` 的名字池
#: （第一个 iteration 之后就只是查字典，见 `marks` docstring 第 4 节）。
_TAIL_WAIT_OPS = {
    Slot.SEND_GRAD_HANDLE: marks.WAIT_SEND_GRAD,
    Slot.SEND_ACT_HANDLE: marks.WAIT_SEND_ACT,
}


@contextlib.contextmanager
def _nvtx_range(name: str):
    """把一个 NVTX range 包在一段代码外面，用的是**上游那两个 helper**。

    **不要改成直接调 `torch.cuda.nvtx`。** 上游那两个自己查 `_nvtx_enabled`（关掉时第一行就
    返回），而那个标记由 `configure_nvtx_profiling()` 和上游的 profile 步窗控制。直接调 torch
    就绕开了那个开关，于是本包会多出第二个开关——用户设了一个忘了另一个，而两种症状都长得像
    "profile 失败了"。详见 `marks.py` docstring 第 5 节。

    `msg` 两头都传同一个：`nvtx_range_pop` 拿它和自己栈顶的那个对一遍，不一致当场报错。漏一次
    pop 会让之后所有 range 的嵌套都错，而那种错不报的话只表现成"图很怪"。

    `name` 是 `None` 时**当场报错**，不往下走：上游 `nvtx_range_push(msg=None)` 会去做帧检查、
    产出 `...executor.forward_backward_flexsched` 这种名字——**一个解析器认不出来的名字，而且
    不报错**。那正是"静默打错标记"。

    **这里一处同步都没有**：`yield` 回来就 pop，不等 GPU。边界因此是粗的，粗在哪见 `marks.py`
    docstring 第 2 节。
    """
    if name is None:
        raise AssertionError(
            "NVTX range 的名字是 None：动作串里这条动作没算出名字，而 `nvtx_range_push(msg=None)` "
            "会悄悄按调用栈编一个名字出来。名字该在 `program.build_stage_program` 里算好"
        )
    nvtx_range_push(msg=name)
    try:
        yield
    finally:
        nvtx_range_pop(msg=name)


def forward_backward_flexsched(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model,
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: Optional[int] = None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: Optional[bool] = None,
    is_first_fwd_bwd_per_step: bool = True,
    adjust_tensor_shapes_fn: Optional[Callable] = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[Any] = None,
    force_all_reduce: Optional[bool] = False,
) -> list:
    """按注册的调度计划跑一步前向反向。

    签名**照抄**上游三个调度实现（`schedules.py:2220`），所以能被无差别替换进
    `train_step`。返回 `forward_data_store`：只有末段往里 append，其余 stage 返回空 list。
    """
    if isinstance(model, list):
        if len(model) != 1:
            raise ValueError(
                f"第一版只支持每个 stage 一个 chunk，拿到 {len(model)} 个 model chunk"
            )
        model = model[0]
    if isinstance(data_iterator, list):
        if len(data_iterator) != 1:
            raise ValueError(
                f"第一版只支持每个 stage 一个 chunk，拿到 {len(data_iterator)} 个 "
                f"data_iterator"
            )
        data_iterator = data_iterator[0]

    config = get_model_config(model)
    _refuse_unsupported(config)

    active = dispatch.active()
    plan = active.plan

    # 计划里的微批数必须和 Megatron 实际算出来的那个对上。不一致就退出，不许偷偷用其中
    # 一个：否则会出现"计划按 8 个微批检查通过、实际跑 16 个"这种静默错位。
    if plan.num_microbatches != num_microbatches:
        raise ValueError(
            f"计划是按 {plan.num_microbatches} 个微批做的，这一步 Megatron 要跑 "
            f"{num_microbatches} 个：两者必须一致。计划来自 "
            f"{active.provenance or plan.produced_by}"
        )

    p2p_communicator, pg_collection, tp_group, cp_group, cp_size = _resolve_groups(
        config, p2p_communicator, pg_collection
    )

    if plan.num_stages != p2p_communicator.total_stages:
        raise ValueError(
            f"计划是按 {plan.num_stages} 个 stage 做的，实际的流水线有 "
            f"{p2p_communicator.total_stages} 个"
        )

    # forward_only：**显式报错，不静默交回上游**。
    # 技术方案 4.4 的边界本来就是"只前向交回上游"，但那样这条路就成了一个没人验过的参数——
    # oracle 报上来之后监工裁定要改成当场报错（卡 004 的补充裁决）。
    # 注意后果：开了 eval 的运行会在第一次 validation 时撞上这里，所以冒烟测试用
    # --eval-iters 0。
    if forward_only:
        raise ValueError(
            "flexsched 第一版不支持 forward_only=True（只前向）。调度计划是按"
            "前向加反向排的，只前向那条路没有单独排计划、也没有验过。"
            "跑评测请用上游原生的调度（不设 flexsched 的注册位），或者把 --eval-iters 设成 0"
        )

    program = build_stage_program(plan, p2p_communicator.current_stage)

    # 自己那层非阻塞传输（技术方案 12.5）。四笔账各自的位置：PP==2 的两个 communicator 在
    # transport._pick_groups（照抄上游 _p2p_ops）；变长序列在这里拦；communicator 热身在
    # transport.bootstrap；边界那侧的对端置空在 _build_transport。
    refuse_variable_seq_lengths(config)
    if config.pipeline_dtype is None:
        raise ValueError("要收张量就必须给 config.pipeline_dtype（上游 _communicate 也这么要求）")
    transport = _build_transport(config, p2p_communicator)

    # 收尾第 1 件的前半：嵌入层的激活缓冲要在这一步之前清。
    embedding_module = None
    if config.finalize_model_grads_func is not None:
        embedding_module = clear_embedding_activation_buffer(
            config, model, p2p_communicator.is_pp_last_stage
        )

    if config.timers is not None:
        config.timers('forward-backward', log_level=1).start(barrier=config.barrier_with_L1_time)

    enable_grad_sync, finish_grad_sync = _grad_sync_switch(config, p2p_communicator)

    recv_tensor_shapes, send_tensor_shapes = _tensor_shapes(
        config=config,
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length,
        tp_group=tp_group,
        cp_group=cp_group,
        adjust_tensor_shapes_fn=adjust_tensor_shapes_fn,
    )

    # 坑 1 的热身要在**任何真实通信之前**，而且所有 rank 顺序一致。它自己用一个元素的
    # 张量，不需要真实形状。
    #
    # **这一句每个进程只真跑一次**：`_build_transport` 缓存了实例，而 `bootstrap()` 在同一个
    # 实例上第二次调是空操作。原来每步都真跑一次，那在慢链路上会给每个 iteration 加约 23 ms
    # 的常数，而那个常数 δ=2 和 δ=3 两边都加——**一个会静默通过 12.7 全部检查的系统性低估**。
    # 详见 `_build_transport` 的 docstring。
    transport.bootstrap()

    buffers = MicrobatchBuffers()
    forward_data_store: list = []
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    # 下面每一处 `with _nvtx_range(action.nvtx_*_name):` 就是"给这一段包一个 NVTX range"。
    # 名字在 `program.py` 里就算好了，这里只是读一个字段——**执行路上不做字符串格式化**。
    # 开关是上游的（`_nvtx_enabled`），本包没有自己的；关掉时上游那两个 helper 第一行就返回。
    #
    # 特别注意 `WAIT_RECV_*` / `WAIT_SEND_*`：range 里**只有 `handle.wait()` 这一句**，
    # **没有折进消费者的计算 range**（卡 008 的重点——预测图里那条斜箭头的水平跨度对应的就是
    # 它）。取 handle 的那次 `buffers.take(...)` 也特意放在 `with` 外面。
    for action in program.actions:
        if action.kind is ActionKind.RECV_FORWARD:
            # 12.1a：逐个 post，立刻返回。等它是 FORWARD 的事（12.1 第三条语义）。
            with _nvtx_range(action.nvtx_work_name):
                handle, buffer = transport.post_recv(
                    recv_tensor_shapes[0], from_next=False
                )
            buffers.put(Slot.INPUT, action.mb, buffer)
            buffers.put(Slot.RECV_ACT_HANDLE, action.mb, handle)

        elif action.kind is ActionKind.RECV_BACKWARD:
            with _nvtx_range(action.nvtx_work_name):
                handle, buffer = transport.post_recv(
                    send_tensor_shapes[0], from_next=True
                )
            buffers.put(Slot.OUTPUT_GRAD, action.mb, buffer)
            buffers.put(Slot.RECV_GRAD_HANDLE, action.mb, handle)

        elif action.kind is ActionKind.SEND_FORWARD:
            # 用 peek：这块张量反向还要用，而且它的 isend handle 要等到之后才敢放。
            with _nvtx_range(action.nvtx_work_name):
                handle = transport.post_send(
                    buffers.peek(Slot.OUTPUT, action.mb), to_next=True
                )
            buffers.put(Slot.SEND_ACT_HANDLE, action.mb, handle)

        elif action.kind is ActionKind.SEND_BACKWARD:
            # 同样 peek：handle 还没等到，那块梯度得活着。
            with _nvtx_range(action.nvtx_work_name):
                handle = transport.post_send(
                    buffers.peek(Slot.INPUT_GRAD, action.mb), to_next=False
                )
            buffers.put(Slot.SEND_GRAD_HANDLE, action.mb, handle)

        elif action.kind is ActionKind.FORWARD:
            if program.receives_activations:
                # 12.1 第三条语义：消费某个 recv 的计算节点**先等那个 recv 的 handle**。
                # 这是非阻塞模型里唯一的等待点之一，也是死锁退化成依赖环的原因。
                recv_handle = buffers.take(Slot.RECV_ACT_HANDLE, action.mb)
                with _nvtx_range(action.nvtx_wait_name):
                    recv_handle.wait()
                input_tensor = buffers.take(Slot.INPUT, action.mb)
            else:
                input_tensor = None
            with _nvtx_range(action.nvtx_work_name):
                output_tensor, num_tokens = forward_step(
                    forward_step_func,
                    data_iterator,
                    model,
                    num_microbatches,
                    input_tensor,
                    forward_data_store,
                    config,
                    cp_group_size=cp_size,
                    collect_non_loss_data=collect_non_loss_data,
                    # 五件事之 4：部分重计算的窗口，从计划的实际在飞深度导出。
                    checkpoint_activations_microbatch=(
                        program.checkpoint_activations_microbatch(
                            action.mb,
                            config.num_microbatches_with_partial_activation_checkpoints,
                        )
                    ),
                    # 五件事之 3：哪个微批算这个 chunk 的第一个。算错会静默用上 stale 的量化
                    # 权重，而且 bf16 下梯度比较可能看不出来。
                    is_first_microbatch=check_first_val_step(
                        first_val_step,
                        forward_only,
                        action.mb == program.first_forward_mb,
                        is_first_fwd_bwd_per_step,
                    ),
                    current_microbatch=action.mb,
                    vp_stage=None,
                    is_last_stage=p2p_communicator.is_pp_last_stage,
                )
            total_num_tokens += num_tokens
            # 反向还要用，所以这里存两份用途：发给下游、以及反向。
            buffers.put(Slot.OUTPUT, action.mb, output_tensor)
            if program.receives_activations:
                buffers.put(Slot.INPUT, action.mb, input_tensor)

        elif action.kind is ActionKind.DEALLOCATE:
            # 五件事之 1：顺序必须是 发出去 → deallocate → 反向。位置由 program.py 摆好，
            # 这里只执行。漏了的话 custom_backward 的 output.numel() == 1 会炸。
            #
            # 技术方案 12.2：**释放这块张量之前必须先等到它那次 isend 的 handle。**
            # 而这一步的位置已经挪到"该微批 BACKWARD 的紧前面"（见 program.py）——摆在发送
            # 的紧后面会把重叠窗口压成 0，那是 review 2026-12-07 实测出来的。
            # `deallocate_output_tensor` 会把存储换成 `empty((1,))`，isend 还没完成时那就是
            # use-after-free。zero-bubble 把 send handle 丢掉又照样 deallocate，它为什么没炸
            # 我们没有证据——**没有证据的安全不是安全**。
            if buffers.holds(Slot.SEND_ACT_HANDLE, action.mb):
                send_handle = buffers.take(Slot.SEND_ACT_HANDLE, action.mb)
                with _nvtx_range(action.nvtx_wait_name):
                    send_handle.wait()
            deallocate_output_tensor(
                buffers.peek(Slot.OUTPUT, action.mb), config.deallocate_pipeline_outputs
            )

        elif action.kind is ActionKind.ENABLE_GRAD_SYNC:
            # 五件事之 2：在哪个节点打开，由 program.py 从计划算出来（本 stage 最后一个
            # 反向之前）。
            enable_grad_sync()

        elif action.kind is ActionKind.BACKWARD:
            if program.receives_gradients:
                # 同 12.1 第三条语义：反向是收梯度那个 recv 的消费点。
                grad_handle = buffers.take(Slot.RECV_GRAD_HANDLE, action.mb)
                with _nvtx_range(action.nvtx_wait_name):
                    grad_handle.wait()
                output_tensor_grad = buffers.take(Slot.OUTPUT_GRAD, action.mb)
            else:
                output_tensor_grad = None
            with _nvtx_range(action.nvtx_work_name):
                input_tensor_grad = backward_step(
                    buffers.take(Slot.INPUT, action.mb)
                    if program.receives_activations
                    else None,
                    buffers.take(Slot.OUTPUT, action.mb),
                    output_tensor_grad,
                    config,
                )
            _work_around_autograd_leak()
            if program.sends_gradients:
                buffers.put(Slot.INPUT_GRAD, action.mb, input_tensor_grad)

        else:  # pragma: no cover - 上面已经穷尽 ActionKind
            raise AssertionError(f"没处理的动作：{action.kind}")

    # 12.2：每轮结束前把还没等到的 send handle 全部等到。正常情况下发激活那些已经在
    # deallocate 点等过了，这里兜的是发梯度那些——它们发完就没有别的等待点了。
    for slot in (Slot.SEND_GRAD_HANDLE, Slot.SEND_ACT_HANDLE):
        for mb in buffers.microbatches(slot):
            tail_handle = buffers.take(slot, mb)
            with _nvtx_range(
                marks.pinned_range_name(_TAIL_WAIT_OPS[slot], program.stage, mb)
            ):
                tail_handle.wait()
            if slot is Slot.SEND_GRAD_HANDLE and buffers.holds(Slot.INPUT_GRAD, mb):
                # handle 等到了，这块梯度才可以不要了。
                buffers.take(Slot.INPUT_GRAD, mb)

    # 调度表错误最快的暴露方式：走完一轮，所有池子必须为空——**在飞张量和两类 handle 都算**
    # （12.2 要求断言 send handle 全完成、recv handle 全被消费）。
    buffers.assert_empty(where=f"stage {program.stage} 走完一轮")

    finish_grad_sync(model)

    # 收尾第 1 件的后半 + 第 2、3、4 件。
    if config.finalize_model_grads_func is not None:
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )
        config.finalize_model_grads_func(
            [model],
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if getattr(config, 'fine_grained_activation_offloading', False):
        from megatron.core.pipeline_parallel.schedules import _reset_activation_offload

        _reset_activation_offload(pg_collection)

    if config.timers is not None:
        config.timers('forward-backward').stop()

    if getattr(config, 'cuda_graph_impl', None) == "local" and create_cudagraphs is not None:
        create_cudagraphs()

    return forward_data_store


def _work_around_autograd_leak() -> None:
    """绕 pytorch issue #124565。

    来源：sail-sg/zero-bubble-pipeline-parallelism 在每次反向之后无条件执行这一句。
    **将来 pytorch 修了就把这个函数连调用一起删掉。**
    """
    torch.empty(1, device='cuda', requires_grad=True).backward()


def _refuse_unsupported(config) -> None:
    """第一版的边界：不满足就报错退出，不绕。"""
    if getattr(config, 'virtual_pipeline_model_parallel_size', None) is not None:
        raise ValueError(
            "flexsched 第一版不支持交错式（VPP）："
            "virtual_pipeline_model_parallel_size 必须是 None"
        )
    if getattr(config, 'overlap_moe_expert_parallel_comm', False):
        raise ValueError(
            "flexsched 第一版不支持 overlap_moe_expert_parallel_comm："
            "它会把调度整体转去 combined_1f1b.py、把一个前向和一个反向在层级别交织成单个"
            "融合调用，而且强制要求 VPP"
        )
    if getattr(config, 'overlap_p2p_comm', False):
        raise ValueError(
            "flexsched 自己那层传输已经是非阻塞的（逐个 isend/irecv，12.1a），"
            "不走上游 `_communicate`，所以 overlap_p2p_comm 这个开关对它没有意义；"
            "开着它只会让人以为走的是上游那条 overlap 路径。非交错的上游实现也在这里 raise"
        )
    # 关于三个死锁坑里第 1 个（NCCL communicator 不一致）：**不再和 config.batch_p2p_comm
    # 有关**。卡 004 那一版走上游 `_communicate`，于是要靠那个 config 为真才保证所有 rank
    # 都走 `batch_isend_irecv`。现在本包自己那层传输**全程逐个 isend/irecv**（12.1a，
    # `transport.post_send` / `post_recv`，连 `bootstrap` 也是），粒度对所有 rank 一致是构造
    # 上的，不依赖任何 config，而那个坑的成因"混用两种粒度"根本不存在。
    # 剩下的那半——"第一次建 communicator 的顺序"——由 `transport.bootstrap` 付（12.5 第二笔账）。


def _resolve_groups(config, p2p_communicator, pg_collection):
    """进程组和 cp 尺寸，照上游非交错实现的那段写（`schedules.py:2267-2306`）。

    **这里拿 `P2PCommunicator` 只为它那几个 `@property`**（`is_pp_first_stage` /
    `is_pp_last_stage` / `total_stages` / `current_stage` / `prev_rank` / `next_rank`）和进程组，
    **真正的收发走本包自己的 `transport`**。

    ⚠️ **所以上游 `_p2p_ops` 的 PP==2 保护在本包是不生效的**——那层逻辑写在那个函数体里，
    而本包从来不调用它（`review` 2026-12-07 指出，原来这里写着"我们用上游的
    `P2PCommunicator` 所以照样受它保护"，**那句是错的**）。守 PP==2 的是本包自己
    `transport._pick_groups`，它照抄了 `_p2p_ops` 的奇偶 + 双 communicator。
    """
    if p2p_communicator is None and pg_collection is None:
        from megatron.core import parallel_state

        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        pg_collection = _build_default_pg_collection()
    elif p2p_communicator is None or pg_collection is None:
        raise ValueError("p2p_communicator 和 pg_collection 要么都给，要么都不给")

    if not hasattr(pg_collection, 'tp') or not hasattr(pg_collection, 'cp'):
        raise ValueError(
            "flexsched 第一版只支持单模块的 ProcessGroupCollection（要有 tp 和 cp）"
        )
    tp_group = pg_collection.tp
    cp_group = pg_collection.cp
    return p2p_communicator, pg_collection, tp_group, cp_group, cp_group.size()


def _grad_sync_switch(config, p2p_communicator):
    """grad sync 的开关，照上游那段写（`schedules.py:2325-2343`）。

    返回 `(enable, finish)`。进来先关掉异步 grad reduction，和上游一样；`enable` 在计划
    算出来的那个节点打开；`finish` 在走完一轮时补上上游最后那段"还没开就开、并且真的把
    reduction 发出去"。

    那个 `config.grad_sync_func is None or grad_sync_first_stage` 的门照抄：给了
    `grad_sync_func` 时只有首段提前打开，其余 stage 在流水线空泡里做 reduction。
    """
    no_sync_func = config.no_sync_func
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    state = {"context": None}

    def disable() -> None:
        if state["context"] is None:
            state["context"] = no_sync_func()
            state["context"].__enter__()

    def enable() -> None:
        if state["context"] is not None:
            state["context"].__exit__(None, None, None)
            state["context"] = None

    grad_sync_first_stage = p2p_communicator.is_pp_first_stage

    def enable_if_allowed() -> None:
        if config.grad_sync_func is None or grad_sync_first_stage:
            enable()

    def finish(model) -> None:
        if state["context"] is not None:
            enable()
            if config.grad_sync_func is not None:
                config.grad_sync_func(model.parameters())

    disable()
    return enable_if_allowed, finish


def _tensor_shapes(
    *,
    config,
    seq_length,
    micro_batch_size,
    decoder_seq_length,
    tp_group,
    cp_group,
    adjust_tensor_shapes_fn,
):
    """收发的张量形状，照上游那段写（`schedules.py:2379-2398`）。

    注意上游的一个不对称：非交错那组方法收的是 **`tensor_shapes`（列表）**，交错那组收的是
    **`tensor_shape`（单个）**。我们用的是非交错那四个，所以这里一律是**列表**。
    """
    shapes = get_tensor_shapes(
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length,
        config=config,
        tp_group=tp_group,
        cp_group=cp_group,
    )
    recv_tensor_shapes, send_tensor_shapes = shapes, shapes
    if adjust_tensor_shapes_fn is not None:
        recv_tensor_shapes, send_tensor_shapes = adjust_tensor_shapes_fn(shapes, shapes)
    return recv_tensor_shapes, send_tensor_shapes


#: 传输层**一个进程只建一个**（只要那五样输入没变）。单条，不是字典：第一版一个进程只有一个
#: 流水线进程组，而单条让"什么时候会重建"这件事一眼看得完。真出现两个组交替的情形，它会每次
#: 重建并重新热身——**那是对的，只是不快**，而且在日志里看得见。
_TRANSPORT_CACHE: dict = {"key": None, "transport": None}


def _can_reuse(key, pp_group, prev_rank, next_rank, dtype, device) -> bool:
    """缓存里那个传输层还能不能用。

    **进程组按身份比（`is`），别的按相等比（`==`）。** 两条理由：

    1. 进程组被销毁再按同样的拓扑重建之后，**新的那个必须算"不一样"**——里面的 NCCL
       communicator 已经是另一个了，拿旧的去收发就是朝一个销毁了的组发，症状是挂住，
       和我们花了两卡消灭的那种死锁长得一模一样；
    2. `torch.distributed.ProcessGroup` 到底有没有定义 `__eq__`，**我们没有证据**（本机没有
       torch，查不了）。没定义时 `==` 就退化成身份比，和 `is` 同义；定义了的话它很可能按
       拓扑或名字比，那正好是第 1 条要拒绝的。**所以无论哪种情况 `is` 都是对的那个。**
    """
    if key is None:
        return False
    return key[0] is pp_group and key[1:] == (prev_rank, next_rank, dtype, device)


def _build_transport(config, p2p_communicator) -> P2PTransport:
    """建自己那层传输，**每个进程只建一次**。

    **边界上的对端必须显式置空。** 上游 `P2PCommunicator` 的 `prev_rank` / `next_rank` 是按
    进程组内的序号**取模**算的（`p2p_communication.py:163-167`），所以首段的 `prev_rank` 会
    绕回到最后一个 rank、末段的 `next_rank` 会绕回到第一个——**它们不是 `None`**。上游靠
    `is_first_stage` / `is_last_stage` 两个布尔参数来跳过那一侧；我们这层不收那种布尔，而是
    **把不存在的那一侧置成 `None`**，于是计划若真给首段排了一个"从 prev 收"，`post` 会当场
    报错，而不是去和绕回来的那个 rank 互等。

    ## 为什么要缓存（2026-12-07 的裁决）

    原来这里**每个 iteration 新建一个实例**，于是 `transport.bootstrap()` 的那个
    `_bootstrapped` 标记每步都是 `False`，**每个 iteration 开头都真跑一次一元素的阻塞往返**。
    **H20 这对节点之间那条链路上** 0.27 ms 无所谓，但在加了时延的那条链路上约 23 ms，而且
    那个常数**δ=2 和 δ=3 两边都加**——分子不变、分母变大，于是 20% 的真实增益测出来只有
    14.0%，15% 测成 10.5%
    （过不了 12.6% 的门槛）。**最糟的是 12.7 第 4 条第 ③ 款不会报警**（稀释系数 0.70 落在
    `[1/2, 2]` 里），所以它是一个**会静默通过所有检查的系统性低估**。

    ⚠️ **这里原来写的是"NVLink 上"，那是错的**（监工 2026-12-08 自纠；这个标签从卡 008 传到
    了 `gpu` 的卡 015 和交付报告）。那条是**节点间网络**：`gpu` 自己量的（不是 NCCL 自估）
    64 KiB 往返中位 **0.273 ms**、单流 **36.6 / 38.8 Gb/s**——和 NVLink 的量级（微秒级往返、
    数百 GB/s）差着三个数量级。出处是团队共用事实里那张链路实测表。
    ⚠️ **而反驳那个标签的数本来就在同一个分句里**（"0.27 ms"），不必离开这一行就能看出它不
    对——它仍然过了审、被合、被推上去。**危害不是假设的**：用户读了带这个标签的交付报告，于是
    问"为什么不直接用两台 H20 之间的以太网卡"，**而答案是"我们量的就是它"**——错标签让人以为
    还有一条没试过的路。**已推送的提交信息里这个标签还在**（`60f8b4b86`、`f92795166`），
    **不改写已推的历史。**

    而且"每步一次"本来就不是 bootstrap 的粒度：它要办的事（12.5 第 2 笔账）是让各 rank 建
    NCCL communicator 的时机一致，而 **communicator 是每个进程组建一次**。

    ## 为什么不能无条件缓存（查过了，不是猜的）

    `_resolve_groups` 在 `p2p_communicator is None` 时从
    `parallel_state.get_pipeline_model_parallel_group()` 取组，那是个模块级全局
    （`parallel_state.py:2066`），只在 `initialize_model_parallel` 里赋值
    （`parallel_state.py:1498`）、只在 `destroy_model_parallel` 里清空
    （`parallel_state.py:3250`）。**一轮 `pretrain` 之内没有任何东西在 iteration 之间改它**
    （`destroy_model_parallel` 在训练侧唯一的调用方是 `training.destroy_global_state()`）。

    **但它在一个进程里确实会变**：`destroy_global_state()` 的唯一调用方是
    `inprocess_restart.py:29`，而**我们自己的入口脚本就开着那条路**
    （`maybe_wrap_for_inprocess_restart`）。重启之后 `pretrain` 重新进来、组重新建，
    于是同一个进程里会出现**另一个**进程组对象。所以缓存必须**按身份判**（见 `_can_reuse`），
    不能无条件返回。

    `device` 也进 key：`P2PTransport` 在构造时就把 `torch.cuda.current_device()` 存下来了，
    缓存一个绑在别的设备上的实例会让 `post_recv` 在错的设备上分配缓冲区。
    """
    pp_group = p2p_communicator.pp_group
    prev_rank = None if p2p_communicator.is_pp_first_stage else p2p_communicator.prev_rank
    next_rank = None if p2p_communicator.is_pp_last_stage else p2p_communicator.next_rank
    dtype = config.pipeline_dtype
    device = torch.cuda.current_device()

    if _can_reuse(_TRANSPORT_CACHE["key"], pp_group, prev_rank, next_rank, dtype, device):
        return _TRANSPORT_CACHE["transport"]

    transport = P2PTransport(
        pp_group=pp_group,
        prev_rank=prev_rank,
        next_rank=next_rank,
        dtype=dtype,
        device=device,
    )
    _TRANSPORT_CACHE["key"] = (pp_group, prev_rank, next_rank, dtype, device)
    _TRANSPORT_CACHE["transport"] = transport
    return transport
