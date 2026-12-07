# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""在飞张量的记账：按微批号存取，用完销号，走完断言为空。

**纯 Python，不依赖 torch。** 存进来的是什么对象它一概不管，所以用假张量（任何带 id 的小
对象）就能在本机把记账逻辑测全。

为什么不照上游那样用 FIFO：上游 1F1B 用 `input_tensors.pop(0)`
（`schedules.py:2517-2518`），因为它那个调度里"反向永远对最老的那次前向"。那是 1F1B 专有
的性质，换成 Eager-1F1B 或者手写方案就不成立了。**本项目一律按微批号取。**

"走完断言为空"（`assert_empty`）是调度表错误最快的暴露方式：少反向一个微批、多收一次梯度、
发完忘了销号，都会在这一步变成带微批号的报错，而不是留到下一轮变成静默的错数据。
"""

from __future__ import annotations

import enum
from typing import Any, Dict, Tuple


class Slot(enum.Enum):
    """一个在飞张量待在哪一格。用枚举而不是字符串，是为了打错名字当场报错。"""

    #: 本 stage 收到的激活（首段是 ``None``，不进表）。反向要用。
    INPUT = enum.auto()
    #: 本 stage 前向算出来的激活。发给下游要用，反向也要用。
    OUTPUT = enum.auto()
    #: 从下游收到的激活梯度（末段没有，不进表）。反向要用。
    OUTPUT_GRAD = enum.auto()
    #: 本 stage 反向算出来的、要发给上游的梯度（首段不发，不进表）。
    INPUT_GRAD = enum.auto()

    # 下面四格是**非阻塞收发的 handle**（技术方案第十二章）。post 不阻塞，所以必须记着
    # 谁还没完成：recv 的 handle 在**消费点**等（算之前），send 的 handle 在**释放那块张量
    # 之前**等（12.2——丢掉 send handle 又去 deallocate 就是 use-after-free）。
    # 记账的机制和上面四格完全一样（按微批号存取、用完销号、走完断言为空），所以"断言所有
    # handle 都清空了"是一句话的事。
    #: 发激活那次 isend 的 handle。
    SEND_ACT_HANDLE = enum.auto()
    #: 发梯度那次 isend 的 handle。
    SEND_GRAD_HANDLE = enum.auto()
    #: 收激活那次 irecv 的 handle。消费它的是同微批的前向。
    RECV_ACT_HANDLE = enum.auto()
    #: 收梯度那次 irecv 的 handle。消费它的是同微批的反向。
    RECV_GRAD_HANDLE = enum.auto()


class MicrobatchBuffers:
    """按 ``(格子, 微批号)`` 存取的在飞张量表。"""

    def __init__(self) -> None:
        self._slots: Dict[Tuple[Slot, int], Any] = {}

    def put(self, slot: Slot, mb: int, value: Any) -> None:
        """存。同一个格子同一个微批存两次是错的，抛 ``KeyError``。

        存两次意味着这个微批被前向了两次，或者收了两次同一份梯度——都是调度表错误。
        """
        if not isinstance(slot, Slot):
            raise TypeError(f"slot 要是 Slot 枚举，拿到 {slot!r}")
        key = (slot, mb)
        if key in self._slots:
            raise KeyError(f"{slot.name} 的微批 {mb} 已经存过了，不能存两次")
        self._slots[key] = value

    def peek(self, slot: Slot, mb: int) -> Any:
        """读但不销号。``DEALLOCATE`` 用它——那一步之后反向还要拿同一个对象。"""
        return self._take(slot, mb, pop=False)

    def take(self, slot: Slot, mb: int) -> Any:
        """读并销号。没存过抛 ``KeyError``，消息里带格子名和微批号。"""
        return self._take(slot, mb, pop=True)

    def _take(self, slot: Slot, mb: int, pop: bool) -> Any:
        if not isinstance(slot, Slot):
            raise TypeError(f"slot 要是 Slot 枚举，拿到 {slot!r}")
        key = (slot, mb)
        if key not in self._slots:
            held = sorted(held_mb for held_slot, held_mb in self._slots if held_slot is slot)
            raise KeyError(f"{slot.name} 里没有微批 {mb}；现在手上有的是 {held}")
        return self._slots.pop(key) if pop else self._slots[key]

    def holds(self, slot: Slot, mb: int) -> bool:
        """这一格这个微批在不在表里。"""
        return (slot, mb) in self._slots

    def microbatches(self, slot: Slot) -> Tuple[int, ...]:
        """这一格现在手上有哪些微批，升序。"""
        return tuple(
            sorted(held_mb for held_slot, held_mb in self._slots if held_slot is slot)
        )

    def __len__(self) -> int:
        return len(self._slots)

    def assert_empty(self, where: str = "一轮结束") -> None:
        """走完一轮，所有格子必须都空了。不空就抛 ``AssertionError`` 并逐格列出剩了什么。"""
        if not self._slots:
            return
        leftovers = ", ".join(
            f"{slot.name} 的微批 {mb}" for slot, mb in sorted(
                self._slots, key=lambda key: (key[0].name, key[1])
            )
        )
        raise AssertionError(f"{where}时在飞张量表还剩 {len(self._slots)} 个：{leftovers}")
