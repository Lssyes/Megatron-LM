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

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, Type, Union

from .expander import expand_launch_counts
from .graph import GraphConfig, Plan
from .options import SchedulerOptions


class Scheduler(Protocol):
    """只算启动数向量的调度器。"""

    name: str
    options_cls: Type[SchedulerOptions]

    def launch_counts(self, config: GraphConfig, options) -> Sequence[int]:
        """返回长度 `num_stages` 的启动数向量，规则见 `docs/接口.md` 第 13 节。"""


class PlanScheduler(Protocol):
    """直接产出整份计划的调度器。"""

    name: str
    options_cls: Type[SchedulerOptions]

    def create_schedule(self, config: GraphConfig, options) -> Plan:
        """返回一份只含计算节点的 `Plan`。"""


#: 注册表。键是调度器名字，值是上面两种之一。**不要直接往里塞，用 `register`。**
SCHEDULERS: dict[str, Union[Scheduler, PlanScheduler]] = {}


def register(name: str, scheduler: Union[Scheduler, PlanScheduler]) -> None:
    """把一个调度器注册成 `name`。

    一个名字**只能注册一次**，重复注册抛 `ValueError`——两个调度器抢同一个名字是写错了，
    不是"后者覆盖前者"。

    注册时校验三件事，错了都抛 `ValueError`：

    1. `scheduler.name == name`。复制一个现成的调度器改名字时最容易漏改 `name` 这个类
       属性，这里当场拦住。
    2. 有 `options_cls`，而且它是个类。
    3. `options_cls` **既是 `SchedulerOptions` 的子类，又自己加了 `@dataclass`**。光继承
       不加 `@dataclass` 的话 `fields()` 看到的是空的，`from_dict` 会把所有字段都当成
       "不认识的键"，那种错很难查。
    """
    if name in SCHEDULERS:
        raise ValueError(f"调度器名字 {name!r} 已经注册过了，一个名字只能注册一次")
    actual = getattr(scheduler, "name", None)
    if actual != name:
        raise ValueError(f"注册名 {name!r} 和 scheduler.name={actual!r} 不一致，两边要写一样")

    options_cls = getattr(scheduler, "options_cls", None)
    if options_cls is None:
        raise ValueError(
            f"调度器 {name!r} 没有 options_cls；哪怕没有参数，也要给一个空的 "
            f"SchedulerOptions 子类，别让读计划文件的那一层特判"
        )
    if not isinstance(options_cls, type):
        raise ValueError(f"调度器 {name!r} 的 options_cls 必须是一个类，拿到 {options_cls!r}")
    if not issubclass(options_cls, SchedulerOptions):
        raise ValueError(
            f"调度器 {name!r} 的 options_cls={options_cls.__name__} 必须继承 SchedulerOptions"
        )
    # 注意：`dataclasses.is_dataclass(options_cls)` 在这里永远是 True——`__dataclass_fields__`
    # 是从 `SchedulerOptions` 继承来的，哪怕子类忘了加 `@dataclass`。所以要查的是"声明了字段
    # 却对 `from_dict` 不可见"，那才是忘加装饰器的真实症状。
    declared = options_cls.__dict__.get("__annotations__", {})
    visible = {dataclass_field.name for dataclass_field in dataclasses.fields(options_cls)}
    invisible = sorted(field_name for field_name in declared if field_name not in visible)
    if invisible:
        raise ValueError(
            f"调度器 {name!r} 的 options_cls={options_cls.__name__} 声明了字段 {invisible}，"
            f"但它们对 from_dict 不可见：忘了加 @dataclass(frozen=True)"
        )

    SCHEDULERS[name] = scheduler


def get_scheduler(name: str) -> Union[Scheduler, PlanScheduler]:
    """按名字取调度器；没有这个名字抛 `KeyError`，消息里列出都有哪些。"""
    try:
        return SCHEDULERS[name]
    except KeyError:
        known = sorted(SCHEDULERS)
        raise KeyError(f"没有名叫 {name!r} 的调度器，已注册的是 {known}") from None


def get_options_cls(name: str) -> Type[SchedulerOptions]:
    """按名字取这个调度器的 `options` 类。

    读计划文件的那一层靠这个，**只有名字字符串**也能拿到正确的 options 类，不用知道有哪些
    调度器、也不用写 if 链。名字不存在抛 `KeyError`。
    """
    return get_scheduler(name).options_cls


def build_options(name: str, raw: Mapping[str, Any]) -> SchedulerOptions:
    """按名字把一个普通 dict 变成这个调度器的 `options` 对象。

    `get_options_cls(name).from_dict(raw)` 的一句话版本，读计划文件的那一层一般只用这个。
    名字不存在抛 `KeyError`；字段不对抛 `ValueError`，消息里带字段名。

    `raw` 的**值可以是已经解析好的对象**——`manual_plan` 的 `plan` 字段拿到的就是一个现成的
    `Plan`，不是路径（决策表 2.11，见 `docs/接口.md` 第 16 节）。
    """
    return get_options_cls(name).from_dict(raw)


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
