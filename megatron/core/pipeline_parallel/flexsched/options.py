# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""调度器 `options` 的基类：能从普通 `dict` 构造，并自己校验自己的字段。

为什么要有一个基类，而不是每个调度器各写各的：读计划文件的那一层拿到的只有**一个名字
字符串加一个 dict**（`kind: h1f1b` 加若干字段）。它不该知道有哪些调度器，更不该为每个调度器
写一个分支（决策表 4.5：用注册表，不用 if 链）。有了统一的 `from_dict`，它只要一句
`build_options(name, raw)`。

和决策表 4.10 的关系：YAML 只在"计划文件 → dict"那一处出现，**本模块往后一律纯标准库**。
所以这里收的是 `dict`，不是文件路径、也不是 YAML 文本。

职责分工（写新调度器的人要分清）：

* `from_dict`（**本基类实现，子类不要重写**）：查**键**——有没有不认识的键、有没有缺必填键。
* `__post_init__`（**子类自己写**）：查**值**——类型、范围、长度，报错要带字段名。空的
  options 没什么可查，就不用写。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import MISSING, dataclass, fields
from typing import Any


@dataclass(frozen=True)
class SchedulerOptions:
    """每个调度器 `options` 类的基类。

    子类必须**既继承本类，又自己加上 `@dataclass(frozen=True)`**。注册时会校验这两条
    （见 `registry.register`）：光继承不加 `@dataclass` 的话 `fields()` 看到的是空的，
    `from_dict` 会把所有字段都当成"不认识的键"，那种错很难查，所以当场拦住。

    没有任何参数的调度器也要有一个空的子类，不要用 `None` 顶替——这样读计划文件的那一层
    对所有调度器都是同一句 `build_options(name, raw)`，不用特判。
    """

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        """本 options 认的字段名，顺序就是声明顺序。报错和文档都用它。"""
        return tuple(field.name for field in fields(cls))

    def _as_tuple(self, field_name: str) -> None:
        """在 `__post_init__` 里把一个字段规范化成元组。

        计划文件里写 `launch: [5, 2, 1]`、`link_ms: [218.7]` 来的都是 **list**，而本项目
        的代价和向量一律用元组（不可变、可哈希）。options 是 `frozen=True`，所以要绕
        `object.__setattr__` 才改得动——那一句足够微妙，放在基类里写一次，别各写各的。

        用法（在子类的 `__post_init__` 里）::

            def __post_init__(self) -> None:
                self._as_tuple("launch")
                # 之后再查元素的类型和取值

        已经是元组就什么都不做。**字符串和 bytes 会被拒**而不是被拆成一个个字符：
        `tuple("521")` 会悄悄变成 `('5', '2', '1')`，那种错很难查。不可迭代的值也拒，
        两种都抛 `ValueError` 并带上字段名。
        """
        value = getattr(self, field_name)
        if isinstance(value, tuple):
            return
        if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
            raise ValueError(
                f"{field_name} 要一个列表或元组，拿到 {type(value).__name__}：{value!r}"
            )
        object.__setattr__(self, field_name, tuple(value))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SchedulerOptions:
        """从一个普通 dict 构造。

        只查键：不认识的键、缺的必填字段（有默认值的字段可以不给）。类型和取值交给子类的
        `__post_init__`。两种错都抛 `ValueError`，**消息里带字段名**。

        `raw` 的**值可以是已经解析好的对象**，不限于 YAML 里的标量——`manual_plan` 的
        `plan` 字段拿到的就是一个现成的 `Plan` 对象（见 `docs/接口.md` 第 16 节）。
        """
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"{cls.__name__}.from_dict() 要一个 dict，拿到 {type(raw).__name__}"
            )

        known = cls.field_names()
        unknown = sorted(key for key in raw if key not in known)
        if unknown:
            raise ValueError(
                f"{cls.__name__} 不认识这些字段：{unknown}；它认的是 {list(known)}"
            )

        missing = [
            field.name
            for field in fields(cls)
            if field.default is MISSING
            and field.default_factory is MISSING
            and field.name not in raw
        ]
        if missing:
            raise ValueError(f"{cls.__name__} 缺必填字段：{missing}")

        return cls(**dict(raw))
