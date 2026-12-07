# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""注册位：上游分派处唯一要读的东西。

**纯 Python，不依赖 torch**，所以上游那三行钩子用延迟 import 读它时不会引入任何新依赖，
本模块自己也能在本机测。

为什么要有这个注册位：上游 `get_forward_backward_func` 的签名是
`(pp_size=None, vp_size=None, schedule_pg_collection=None)`，**它拿不到 config**。所以
"在分派处看一个 config 字段"要么改签名、连带改训练入口的两处调用，要么从别处读。

我们从这里读。于是上游只多三行：

```python
    from .flexsched.runtime import dispatch as _flexsched_dispatch
    if _flexsched_dispatch.is_active():
        return _flexsched_dispatch.active_schedule()
```

**这三行不读 `get_args`。** zero-bubble 分叉那三行读的是 `get_args()`，于是
`megatron/core` 反向依赖了 `megatron/training`——那是分层违例，跟上游 rebase 时会反复冲突。
我们只读自己包里的东西。

谁来设这个位：我们自己的训练入口脚本（`flexsched/examples/`），在调 Megatron 的
`pretrain(...)` 之前设上。上游的 `pretrain_gpt.py` 一行都不用改。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ..graph import Plan


@dataclass(frozen=True)
class ActiveRuntime:
    """这一次运行要用的计划，和执行它的那个函数。

    `schedule_func` 就是上游分派处要拿到的东西，签名必须和上游三个调度实现完全一样
    （15 个 keyword-only 参数，返回一个 `list`）。

    """

    plan: Plan
    schedule_func: Callable[..., list]
    #: 诊断用的自由字段，比如入口脚本把计划文件的路径记进来，报错时好说清用的是哪份计划。
    provenance: dict = field(default_factory=dict)


_ACTIVE: Optional[ActiveRuntime] = None


def activate(
    plan: Plan, schedule_func: Callable[..., list], **provenance: Any
) -> None:
    """设上注册位。入口脚本在调 `pretrain(...)` 之前调一次。

    **重复 activate 会抛 `RuntimeError`**，不是后者覆盖前者：两处都想设说明入口脚本写错了，
    而"到底在跑哪份计划"这件事不能含糊。要换计划先 `deactivate()`。
    """
    global _ACTIVE
    if _ACTIVE is not None:
        raise RuntimeError(
            "flexsched 的注册位已经设过了（现在是 "
            f"{_ACTIVE.plan.produced_by!r}）；要换计划先调 deactivate()"
        )
    _ACTIVE = ActiveRuntime(
        plan=plan, schedule_func=schedule_func, provenance=dict(provenance)
    )


def deactivate() -> None:
    """清空注册位。清空之后上游分派会照常走它原来那条路。"""
    global _ACTIVE
    _ACTIVE = None


def is_active() -> bool:
    """上游那三行钩子读的就是这个。"""
    return _ACTIVE is not None


def active() -> ActiveRuntime:
    """取当前注册的东西；没设过抛 `RuntimeError`。"""
    if _ACTIVE is None:
        raise RuntimeError("flexsched 的注册位还没设：入口脚本要先调 activate()")
    return _ACTIVE


def active_schedule() -> Callable[..., list]:
    """上游分派处要返回的那个函数。"""
    return active().schedule_func
