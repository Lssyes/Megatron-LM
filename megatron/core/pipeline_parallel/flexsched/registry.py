# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""调度器的注册表和统一入口。

**用注册表，不用 if 链。** zero-bubble 分叉在这里是一个 288 行的 `if` 链
（`zerobubble/runtime.py:1328-1615`），它的官方文档还教人继续往里加分支；分支顺序隐含
优先级，已经埋了互斥坑。加一个调度器在本项目里是"新增一个文件 + 一行注册"，不改这里。

两种调度器（契约见 `docs/接口.md` 第 15 节）：

* `Scheduler`：只算"每级启动数"向量，交给共用展开器铺节点。三个内置调度器都是这种。
* `PlanScheduler`：直接产出整份 `Plan`，跳过展开器。留给将来的交错式和 Zero-Bubble，
  以及"整份节点表来自文件"这类入口。

`build_plan` 是统一入口：看注册进来的对象是哪一种，自己挑路走。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, Union

from .expander import expand_launch_counts
from .graph import GraphConfig, Plan


class Scheduler(Protocol):
    """只算启动数向量的调度器。"""

    name: str

    def launch_counts(self, config: GraphConfig, options) -> Sequence[int]:
        """返回长度 `num_stages` 的启动数向量，规则见 `docs/接口.md` 第 13 节。"""


class PlanScheduler(Protocol):
    """直接产出整份计划的调度器。"""

    name: str

    def create_schedule(self, config: GraphConfig, options) -> Plan:
        """返回一份只含计算节点的 `Plan`。"""


#: 注册表。键是调度器名字，值是上面两种之一。**不要直接往里塞，用 `register`。**
SCHEDULERS: dict[str, Union[Scheduler, PlanScheduler]] = {}


def register(name: str, scheduler: Union[Scheduler, PlanScheduler]) -> None:
    """把一个调度器注册成 `name`。

    一个名字**只能注册一次**，重复注册抛 `ValueError`——两个调度器抢同一个名字是写错了，
    不是"后者覆盖前者"。

    还会校验 `scheduler.name == name`：复制一个现成的调度器改名字时最容易漏改 `name`
    这个类属性，这里当场拦住。
    """
    if name in SCHEDULERS:
        raise ValueError(f"调度器名字 {name!r} 已经注册过了，一个名字只能注册一次")
    actual = getattr(scheduler, "name", None)
    if actual != name:
        raise ValueError(f"注册名 {name!r} 和 scheduler.name={actual!r} 不一致，两边要写一样")
    SCHEDULERS[name] = scheduler


def get_scheduler(name: str) -> Union[Scheduler, PlanScheduler]:
    """按名字取调度器；没有这个名字抛 `KeyError`，消息里列出都有哪些。"""
    try:
        return SCHEDULERS[name]
    except KeyError:
        known = sorted(SCHEDULERS)
        raise KeyError(f"没有名叫 {name!r} 的调度器，已注册的是 {known}") from None


def build_plan(name: str, config: GraphConfig, options) -> Plan:
    """统一入口：按名字取调度器，产出一份只含计算节点的 `Plan`。

    是 `Scheduler` 就调 `launch_counts` 再过共用展开器；是 `PlanScheduler` 就直接调
    `create_schedule`。两个方法都有或都没有，都是写错了，抛 `TypeError`。

    `Plan.produced_by` 写成 ``"<name>(<options 的 repr>)"``，原样记下便于复现。
    """
    scheduler = get_scheduler(name)
    has_launch_counts = hasattr(scheduler, "launch_counts")
    has_create_schedule = hasattr(scheduler, "create_schedule")

    if has_launch_counts and has_create_schedule:
        raise TypeError(
            f"调度器 {name!r} 同时有 launch_counts 和 create_schedule，没法判断走哪条路："
            f"只留一个"
        )
    if has_launch_counts:
        launch = scheduler.launch_counts(config, options)
        return expand_launch_counts(config, launch, produced_by=describe(name, options))
    if has_create_schedule:
        return scheduler.create_schedule(config, options)
    raise TypeError(
        f"调度器 {name!r} 既没有 launch_counts 也没有 create_schedule，"
        f"不符合 Scheduler 也不符合 PlanScheduler"
    )


def describe(name: str, options) -> str:
    """`Plan.produced_by` 的写法：``"<name>(<options 的 repr>)"``。"""
    return f"{name}({options!r})"
