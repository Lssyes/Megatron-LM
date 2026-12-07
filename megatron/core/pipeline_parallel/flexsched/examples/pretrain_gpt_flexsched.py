# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""训练入口：建计划 → 过 pass → 设注册位 → 调 Megatron 的 `pretrain`。

**上游的 `pretrain_gpt.py` 一行都不用改。** 本脚本从它那里借 `model_provider`、
`forward_step`、数据集 provider 和 loss，自己只多做三件事：

1. 从这一次运行的规模建 `GraphConfig`（段数、微批数，必要时加代价）；
2. 用注册表产出计划（`build_plan`），再过 `impl-a` 的五个 pass 补齐依赖、对端、时间、收发
   节点，顺带查依赖环和通信死锁；
3. 把计划和执行器登记到注册位（`dispatch.activate`）——上游 `schedules.py` 那三行钩子读的
   就是它。

`main()` 的其余部分**照抄上游 `pretrain_gpt.py` 的 `__main__` 块**（基点提交），只在
`parse_and_validate_args` 之后、`pretrain` 之前插了那三件事。

**第一版的局限（故意的）**：计划是**按名字从内置调度器产出**的，还没有"读 YAML 计划文件"
那一步——那是读计划文件那一层（`impl-c`）的活。它落地后只替掉本脚本的
`build_graph_config` 和 `build_schedule_plan` 两处，别的不动。所以本脚本现在用
`--flexsched-scheduler`，而不是包里那个 `--flexsched-plan-file`。

**这个脚本在本机跑不了也测不了**（本机没有 torch），所以它是整张卡里最可能需要在真机上
改一次的东西。怎么跑见同目录 `run_smoke_two_stage.sh`。
"""

from __future__ import annotations

import os
import sys
from functools import partial

# 本脚本在包内，但要当顶层脚本跑，所以把仓库根放进 sys.path（本文件往上五层就是仓库根）。
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 5))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def add_entry_args(parser):
    """本脚本自己的两个参数。

    和包里 `flexsched/arguments.py` 的 `--flexsched-plan-file` 并存不冲突：那一个留给读计划
    文件那一层，这两个是在它落地之前的临时入口。
    """
    group = parser.add_argument_group(title='flexsched entry script')
    group.add_argument(
        '--flexsched-scheduler',
        type=str,
        default='1f1b',
        help='Which registered scheduler builds the plan: 1f1b, eager_1f1b, h1f1b, '
        'manual_launch or manual_plan.',
    )
    group.add_argument(
        '--flexsched-launch',
        type=str,
        default=None,
        help='Launch-count vector for manual_launch, comma separated and non-increasing, '
        'ending in 1, for example 4,1 for a delta of 3 over two stages.',
    )
    group.add_argument(
        '--flexsched-costs',
        type=str,
        default=None,
        help='Costs in milliseconds for the schedulers that read them, written as '
        'forward_ms,backward_ms,link_ms[,link_ms...]. Only h1f1b needs it.',
    )
    return parser


def build_graph_config(args):
    """这一次运行的规模和代价。

    微批数照 Megatron 自己的算法
    （``global_batch_size // (micro_batch_size * data_parallel_size)``；
    `args.data_parallel_size` 由上游 `arguments.py` 在校验时算好）。
    **运行时还会再对一遍**：和 Megatron 实际要跑的微批数不一致就报错退出，不许偷偷用其中
    一个——否则会出现"计划按 8 个微批检查通过、实际跑 16 个"这种静默错位。

    代价只有看代价的调度器才要，由 `get_cost_fields(name)` 说。给了不该给的要报错，不默默
    忽略（否则用户以为自己设的参数生效了）。
    """
    from megatron.core.pipeline_parallel.flexsched import GraphConfig, get_cost_fields

    num_stages = args.pipeline_model_parallel_size
    num_microbatches = args.global_batch_size // (
        args.micro_batch_size * args.data_parallel_size
    )

    needed = get_cost_fields(args.flexsched_scheduler)
    if needed and not args.flexsched_costs:
        raise ValueError(
            f"调度器 {args.flexsched_scheduler!r} 要代价字段 {list(needed)}，"
            f"请给 --flexsched-costs forward_ms,backward_ms,link_ms[,...]"
        )
    if args.flexsched_costs and not needed:
        raise ValueError(
            f"调度器 {args.flexsched_scheduler!r} 不看任何代价，却给了 --flexsched-costs"
        )

    if needed:
        numbers = [float(piece) for piece in args.flexsched_costs.split(',')]
        if len(numbers) != 2 + (num_stages - 1):
            raise ValueError(
                f"--flexsched-costs 要 2 + {num_stages - 1} 个数"
                f"（forward_ms、backward_ms，再逐链路一个 link_ms），拿到 {len(numbers)} 个"
            )
        forward_ms, backward_ms = numbers[0], numbers[1]
        link_ms = tuple(numbers[2:])
    else:
        forward_ms, backward_ms = 0.0, 0.0
        link_ms = (0.0,) * (num_stages - 1)

    return GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=(forward_ms,) * num_stages,
        cost_b=(backward_ms,) * num_stages,
        cost_comm=link_ms,
        num_layer_groups=num_stages,
    )


def build_schedule_plan(args, config):
    """产出计划并过完五个 pass（pass 3 顺带查依赖环、pass 5 查通信死锁）。"""
    from megatron.core.pipeline_parallel.flexsched import (
        build_options,
        build_plan,
        get_options_cls,
    )
    from megatron.core.pipeline_parallel.flexsched.passes import run_passes

    fields = {}
    if args.flexsched_launch:
        fields["launch"] = [int(piece) for piece in args.flexsched_launch.split(',')]
    elif "launch" in get_options_cls(args.flexsched_scheduler).field_names():
        raise ValueError(
            f"调度器 {args.flexsched_scheduler!r} 要一个启动数向量，请给 --flexsched-launch"
            f"（例如 4,1）"
        )
    if args.flexsched_launch and "launch" not in get_options_cls(
        args.flexsched_scheduler
    ).field_names():
        raise ValueError(
            f"调度器 {args.flexsched_scheduler!r} 不收启动数向量，却给了 --flexsched-launch"
        )
    options = build_options(args.flexsched_scheduler, fields)
    return run_passes(build_plan(args.flexsched_scheduler, config, options), config)


def activate(args) -> None:
    """建计划并设上注册位。在 `pretrain` 之前调，之后上游分派就会走我们的执行器。"""
    from megatron.core.pipeline_parallel.flexsched.runtime import dispatch
    from megatron.core.pipeline_parallel.flexsched.runtime.executor import (
        forward_backward_flexsched,
    )

    config = build_graph_config(args)
    plan = build_schedule_plan(args, config)
    dispatch.activate(
        plan,
        forward_backward_flexsched,
        scheduler=args.flexsched_scheduler,
        costs=args.flexsched_costs,
    )
    print(
        f"[flexsched] 计划已登记：{plan.produced_by}；"
        f"{plan.num_stages} 段 × {plan.num_microbatches} 微批",
        flush=True,
    )


def main() -> None:
    """照抄上游 `pretrain_gpt.py` 的 `__main__` 块，中间插一次 `activate(args)`。"""
    import time

    # 这些 import 路径是照上游 `pretrain_gpt.py` 第 33 到 62 行逐个核对过的，别凭印象改。
    from megatron.core.enums import ModelType
    from megatron.core.package_info import __version__ as mcore_version
    from megatron.core.utils import get_torch_version
    from megatron.training import (
        inprocess_restart,
        pretrain,
        print_rank_0,
        set_startup_timestamps,
    )
    from megatron.training.argument_utils import (
        gpt_config_from_args,
        gpt_data_config_from_args,
        pretrain_cfg_container_from_args,
    )
    from megatron.training.arguments import parse_and_validate_args
    from megatron.training.global_vars import set_run_config
    from megatron.training.losses import build_loss_func
    from pretrain_gpt import forward_step, train_valid_test_datasets_provider

    entry_time = time.time()
    print_rank_0(f'> PyTorch version ................ {get_torch_version()}')
    print_rank_0(f'> Megatron-Core version .......... {mcore_version}')
    set_startup_timestamps(program_start=entry_time, main_entry=entry_time)

    setattr(train_valid_test_datasets_provider, "is_distributed", True)

    wrapped_pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    args = parse_and_validate_args(
        extra_args_provider=add_entry_args,
        args_defaults={'tokenizer_type': 'NullTokenizer'},
    )

    # ↓↓↓ 本脚本相对上游 pretrain_gpt.py 多出来的那一句 ↓↓↓
    activate(args)

    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
    full_config = pretrain_cfg_container_from_args(
        args, model_cfg, data_cfg=gpt_data_config_from_args(args)
    )
    set_run_config(full_config)
    wrapped_pretrain(
        full_config,
        train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        partial(forward_step, loss_func=build_loss_func(full_config)),
        store=store,
    )


if __name__ == "__main__":
    main()
