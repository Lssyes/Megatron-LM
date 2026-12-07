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


#: 没给 `--flexsched-scheduler` 时用哪个。**默认值不写在 argparse 里**，这样才分得清
#: "用户没给"和"用户显式给了 1f1b"——给了计划文件又显式点名别的调度器是矛盾的，要报错。
DEFAULT_SCHEDULER = "1f1b"


def add_entry_args(parser):
    """本脚本自己的三个参数。

    **`--flexsched-plan-file` 不在这里**：它定义在包里（`flexsched/arguments.py`），由上游那
    两行钩子挂进同一个 parser，所以这里读 `args.flexsched_plan_file` 就能拿到。
    **读它的人是本脚本**，不是包——见 `build_schedule_plan` 的 docstring。
    """
    group = parser.add_argument_group(title='flexsched entry script')
    group.add_argument(
        '--flexsched-scheduler',
        type=str,
        default=None,
        help='Which registered scheduler builds the plan: 1f1b, eager_1f1b, h1f1b or '
        'manual_launch. Defaults to 1f1b. Leave it unset when you pass '
        '--flexsched-plan-file, which selects manual_plan.',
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
        help='Costs in milliseconds, written as forward_ms,backward_ms,link_ms'
        '[,link_ms...]. Optional on every route: they feed the timing model that '
        'fills in each node start and end time, so without them those times are '
        'all zero and comparing two orderings by makespan says nothing. Required '
        'by h1f1b, which reads them to derive its launch counts.',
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

    name = chosen_scheduler(args)
    needed = get_cost_fields(name)
    if needed and not args.flexsched_costs:
        raise ValueError(
            f"调度器 {name!r} 要代价字段 {list(needed)}，"
            f"请给 --flexsched-costs forward_ms,backward_ms,link_ms[,...]"
        )
    # ⚠️ **这里原来还有一条检查：声明 `cost_fields = ()` 的调度器不许给 `--flexsched-costs`。
    # 那条检查是错的，已删。**
    #
    # 它把两个问题合成了一个：
    #
    # * `cost_fields` 说的是"**这个调度器读哪些代价去产出计划**"——`h1f1b` 读（它拿代价算 δ），
    #   另外四个不读（1F1B 那类排法和代价无关）；
    # * 而 **pass 4 要代价是为了给这个计划算时间**，这件事**和哪个调度器无关**，每条路都要。
    #
    # 后果是实测过的：五个调度器里四个声明 `cost_fields = ()`，于是**除 `h1f1b` 外每条路算出
    # 的 `end_time` 集合都是 `{0.0}`** ——pass 4 在那些路上等于没跑。而"比较两种排法的
    # makespan"正是手写计划这条路最有用的那件事，全零时间把它静默关掉了。
    #
    # 那条检查原来的理由是"给了不该给的要报错，不然用户以为自己设的参数生效了"
    # （卡 004 补充裁决）。**在改正后的模型里那个参数确实生效**（它进 `GraphConfig`、pass 4
    # 用它算时间），所以那个理由自己消解了——和 12.5 第 1 笔账同一个形状。
    #
    # 现在的口径一句话：**代价一律可给；声明了 `cost_fields` 的调度器必须给**（上面那条）。

    if args.flexsched_costs:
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


def chosen_scheduler(args) -> str:
    """这一次用哪个调度器，以及"给了计划文件"和"点名了调度器"这两件事的冲突检查。

    * 给了 `--flexsched-plan-file` → `manual_plan`（那份计划就是全部内容）；
    * 同时又显式点名别的调度器 → **报错**。两者都给说明用户以为其中一个生效，
      而静默挑一个就是让人以为自己设的参数起了作用（卡 004 补充裁决里那条口径）。
    """
    if getattr(args, "flexsched_plan_file", None):
        if args.flexsched_scheduler not in (None, "manual_plan"):
            raise ValueError(
                f"同时给了 --flexsched-plan-file 和 --flexsched-scheduler "
                f"{args.flexsched_scheduler!r}：一份手写计划走的只能是 manual_plan。"
                f"去掉 --flexsched-scheduler，或者去掉计划文件"
            )
        return "manual_plan"
    if args.flexsched_scheduler == "manual_plan":
        raise ValueError(
            "--flexsched-scheduler manual_plan 要一份计划，请给 --flexsched-plan-file。"
            "manual_plan 自己不读文件（它的 options 收的是已经解析好的 Plan），"
            "读文件是本入口脚本的活"
        )
    return args.flexsched_scheduler or DEFAULT_SCHEDULER


def build_schedule_plan(args, config):
    """产出计划并过完五个 pass（pass 3 顺带查依赖环、pass 5 查通信死锁）。

    ## 为什么**读计划文件的是本脚本**，不是包里的 dispatch

    `--flexsched-plan-file` 定义在包里，但读它、把它变成 `Plan` 的是这里。三条理由，
    前两条有东西钉着：

    1. **包里任何东西都不许自己激活。** `runtime/dispatch.py` 的设计是"没有环境变量或命令行
       参数能自动激活它，只有入口脚本显式调 `activate`"，而 `tests/test_dispatch.py` 有一条
       测试在守这件事（它扫全包，确认除入口脚本外没有别的 `activate` 调用方）。让包读一个
       参数来激活自己，会把那条测试和那条设计一起拆掉。
    2. **IO 不进包的纯 Python 那半边。** `manual_plan` 的 docstring 写得很硬：
       "路径永远不进调度器"，`options.plan` 收的是**已经解析好的 `Plan`**。读文件这件事归
       "读计划文件的那一层"，而在今天这个仓库里那一层就是本入口脚本。
    3. **上游面不动。** 上游只有那 2 文件 5 行，而且那 5 行只读本包自己的注册位。
       把读文件挪进包里不会增加上游行数，但会把"包会不会自己动起来"这个问题重新打开。
    """
    from megatron.core.pipeline_parallel.flexsched import (
        build_options,
        build_plan,
        get_options_cls,
        read_plan,
    )
    from megatron.core.pipeline_parallel.flexsched.passes import run_passes

    name = chosen_scheduler(args)

    if name == "manual_plan":
        # 手写计划这条路：读文件 -> Plan -> options。`build_plan` 会校一遍它和 config 的三个
        # 计数对不对得上，`run_passes` 再补齐依赖、对端、收发节点和时间。
        plan = read_plan(args.flexsched_plan_file)
        options = build_options("manual_plan", {"plan": plan})
        return run_passes(build_plan("manual_plan", config, options), config)

    fields = {}
    if args.flexsched_launch:
        fields["launch"] = [int(piece) for piece in args.flexsched_launch.split(',')]
    elif "launch" in get_options_cls(name).field_names():
        raise ValueError(
            f"调度器 {name!r} 要一个启动数向量，请给 --flexsched-launch（例如 4,1）"
        )
    if args.flexsched_launch and "launch" not in get_options_cls(name).field_names():
        raise ValueError(f"调度器 {name!r} 不收启动数向量，却给了 --flexsched-launch")
    options = build_options(name, fields)
    return run_passes(build_plan(name, config, options), config)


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
        scheduler=chosen_scheduler(args),
        costs=args.flexsched_costs,
        # 手写计划这条路上，"用的是哪份文件"是报错时最要紧的一条线索。
        plan_file=getattr(args, "flexsched_plan_file", None),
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
