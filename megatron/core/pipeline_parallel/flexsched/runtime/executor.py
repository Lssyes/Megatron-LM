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
from megatron.core.utils import get_model_config

from . import dispatch
from .buffers import MicrobatchBuffers, Slot
from .transport import P2PTransport, refuse_variable_seq_lengths
from .program import ActionKind, build_stage_program

try:  # pragma: no cover - 真机才有
    from megatron.core.cuda_graphs import create_cudagraphs
except ImportError:  # pragma: no cover
    create_cudagraphs = None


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
    transport.bootstrap()

    buffers = MicrobatchBuffers()
    forward_data_store: list = []
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    for action in program.actions:
        if action.kind is ActionKind.RECV_FORWARD:
            # 12.1a：逐个 post，立刻返回。等它是 FORWARD 的事（12.1 第三条语义）。
            handle, buffer = transport.post_recv(recv_tensor_shapes[0], from_next=False)
            buffers.put(Slot.INPUT, action.mb, buffer)
            buffers.put(Slot.RECV_ACT_HANDLE, action.mb, handle)

        elif action.kind is ActionKind.RECV_BACKWARD:
            handle, buffer = transport.post_recv(send_tensor_shapes[0], from_next=True)
            buffers.put(Slot.OUTPUT_GRAD, action.mb, buffer)
            buffers.put(Slot.RECV_GRAD_HANDLE, action.mb, handle)

        elif action.kind is ActionKind.SEND_FORWARD:
            # 用 peek：这块张量反向还要用，而且它的 isend handle 要等到之后才敢放。
            handle = transport.post_send(buffers.peek(Slot.OUTPUT, action.mb), to_next=True)
            buffers.put(Slot.SEND_ACT_HANDLE, action.mb, handle)

        elif action.kind is ActionKind.SEND_BACKWARD:
            # 同样 peek：handle 还没等到，那块梯度得活着。
            handle = transport.post_send(
                buffers.peek(Slot.INPUT_GRAD, action.mb), to_next=False
            )
            buffers.put(Slot.SEND_GRAD_HANDLE, action.mb, handle)

        elif action.kind is ActionKind.FORWARD:
            if program.receives_activations:
                # 12.1 第三条语义：消费某个 recv 的计算节点**先等那个 recv 的 handle**。
                # 这是非阻塞模型里唯一的等待点之一，也是死锁退化成依赖环的原因。
                buffers.take(Slot.RECV_ACT_HANDLE, action.mb).wait()
                input_tensor = buffers.take(Slot.INPUT, action.mb)
            else:
                input_tensor = None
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
                checkpoint_activations_microbatch=program.checkpoint_activations_microbatch(
                    action.mb, config.num_microbatches_with_partial_activation_checkpoints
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
                buffers.take(Slot.SEND_ACT_HANDLE, action.mb).wait()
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
                buffers.take(Slot.RECV_GRAD_HANDLE, action.mb).wait()
                output_tensor_grad = buffers.take(Slot.OUTPUT_GRAD, action.mb)
            else:
                output_tensor_grad = None
            input_tensor_grad = backward_step(
                buffers.take(Slot.INPUT, action.mb) if program.receives_activations else None,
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
            buffers.take(slot, mb).wait()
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
    # 都走 `batch_isend_irecv`。现在本包自己那层传输**无条件只用 `batch_isend_irecv`**
    # （`transport.post`），粒度对所有 rank 一致是构造上的，不依赖任何 config。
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


def _build_transport(config, p2p_communicator) -> P2PTransport:
    """建自己那层传输。

    **边界上的对端必须显式置空。** 上游 `P2PCommunicator` 的 `prev_rank` / `next_rank` 是按
    进程组内的序号**取模**算的（`p2p_communication.py:163-167`），所以首段的 `prev_rank` 会
    绕回到最后一个 rank、末段的 `next_rank` 会绕回到第一个——**它们不是 `None`**。上游靠
    `is_first_stage` / `is_last_stage` 两个布尔参数来跳过那一侧；我们这层不收那种布尔，而是
    **把不存在的那一侧置成 `None`**，于是计划若真给首段排了一个"从 prev 收"，`post` 会当场
    报错，而不是去和绕回来的那个 rank 互等。
    """
    return P2PTransport(
        pp_group=p2p_communicator.pp_group,
        prev_rank=None if p2p_communicator.is_pp_first_stage else p2p_communicator.prev_rank,
        next_rank=None if p2p_communicator.is_pp_last_stage else p2p_communicator.next_rank,
        dtype=config.pipeline_dtype,
    )
