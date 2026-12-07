# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from NVIDIA/Megatron-LM `_p2p_ops` (same repository, Apache-2.0).

"""收发 post 的**次序**，和每一次用哪个组的**角色**。

**纯 Python，不依赖 torch。** 这件事是这一层唯一能在本机钉住的东西，而它正是 2026-12-07
真机死锁的病根——所以它在这里，不在 `transport.py` 里。

**本模块 import `..graph` 里的 `is_usable_int`，而这不破坏"不依赖 torch"**：
`flexsched/__init__.py` 只 import `expander` / `graph` / `options` / `plan_io` / `registry` /
`schedulers`，全是纯 Python；`runtime/__init__.py` **故意不 import `executor`**。
**这一条不是推的，是钉住的**——`tests/test_pure_half_needs_no_torch.py` 在一个把 torch 变成
不可 import 的子进程里逐个 import 这些模块，并且**先证明那个拦截器真的拦得住**。

## 一、那次死锁：步骤顺序一致，**组的顺序不一致**

原来的热身是"对每个方向：先发后收"：

```python
for to_next in (True, False):
    isend(..., group=self.send_group)      # 先碰 send_group
    irecv(..., group=self.recv_group)
```

PP == 2 时每个 rank 只跑其中一轮（首段无 prev、末段无 next），而 `send_group` 按**组内 rank
的奇偶**分配（12.5 第 1 笔账的双组）：

====== =============== ==========================
rank    跑哪一轮         **第一个碰的组**
====== =============== ==========================
0（偶） ``to_next=True``  ``pp_group``
1（奇） ``to_next=False`` ``WORLD``
====== =============== ==========================

**两个 rank 建 communicator 的顺序相反** → pytorch #129140 那个形状。实测：两个 rank 在同一
毫秒各发出第一个未攒批 P2P，NCCL 打 ``In lazy initialization mode``，然后 40 秒零进展（稳态
一个 iteration 只 54 ms）。

**原来那句 docstring 说"所有 rank 以同一个顺序把它们建起来"，错在哪**：它只保证了**步骤**
的顺序一致（先 next 再 prev、先发后收），而**一步用哪个组取决于这个 rank 的奇偶**。
"步骤顺序一致"推不出"组顺序一致"。

## 二、上游怎么做的（抄它，而且现在知道为什么）

上游 `_p2p_ops`（`p2p_communication.py:87-134`）按奇偶走**两个不同的 op 顺序**：

* 偶：``send_next``、``recv_prev``、``send_prev``、``recv_next``
* 奇：``recv_prev``、``send_next``、``recv_next``、``send_prev``

本包原来的 docstring 把这件事记成"上游的顺序是按奇偶**相反**的，正好说明'所有 rank 同一个
顺序'不是它在做的事"。**那个观察对了一半，结论反了。** 把每一步用的组填进去（偶数 rank 发用
``even_send_odd_recv_group``、收用 ``even_recv_odd_send_group``，奇数 rank 反过来）：

====== ====== ====== ====== ======
槽位    0      1      2      3
====== ====== ====== ====== ======
偶      ESOR   EROS   ESOR   EROS
奇      ESOR   EROS   ESOR   EROS
====== ====== ====== ====== ======

（ESOR = ``even_send_odd_recv_group``、EROS = ``even_recv_odd_send_group``）

**组的顺序逐槽相同。** 上游那个"按奇偶相反的 op 顺序"**正是为了让组顺序一致**——它不是在
打乱顺序，它是在用相反的 op 顺序抵消掉"组按奇偶分配"这件事。

而且还顺带满足第二条：**一条通道的两个端点落在同一个槽位上**。比如槽位 0，偶数 rank 发给
next、奇数 rank 从 prev 收——PP == 2 时那就是同一条通道的两头，同一个槽位、同一个组。

## 三、本模块导出的两条规则

* `group_role(kind, pp_rank)`：这一次 post 该用哪个**角色**的组。奇偶规则**只在这里定义一次**
  （`transport._pick_groups` 也问它，所以不会出现两份会漂的拷贝）。
* `bootstrap_steps(pp_rank)`：热身的四个槽位，按奇偶给出。**永远返回四个**，对端不存在那一侧
  由调用方跳过——这样槽位下标是稳定的，"两个端点在同一槽位"才有意义。

## 四、S ≥ 3 走的是哪条路（监工问的）

**S ≥ 3 时这个 bug 根本不存在，而本模块也没有把那一侧改坏。**

1. `_pick_groups` 只在 ``pp_group.size() == 2`` 时才引入 ``WORLD``；**S ≥ 3 时两个角色都是
   ``pp_group``**，只有一个组，"组顺序不一致"构造上不可能。
2. 中间段两轮都跑（prev 和 next 都有），所以四个槽位一个都不跳。按本模块的顺序，S = 4 时每条
   通道的两个端点仍然落在同一槽位：(0,1) 在槽位 0 和 3，(1,2) 在槽位 1 和 2，(2,3) 在槽位
   0 和 3。**原来那个顺序在这里就已经不对齐了**——rank1 在它的第一轮碰 (1,2)，而 rank2 在它的
   **第二轮**才碰 (1,2)。原来没挂是因为依赖链恰好能解开（rank2 的第一轮能和 rank3 对上），
   **是侥幸，不是设计**。
3. 另外热身改成**先 post 完四个、再等四个 handle**（原来是每轮 post 完就等）。少了两个串行点，
   而且"所有 post 都先发生"让"每条通道两端都已 post"成为 post 阶段结束时的不变量——
   S ≥ 3 这一侧因此比原来更不容易挂，不是"换了个样子"。

**S ≥ 3 只有真机能最终确认**（本机碰不到 NCCL），排期上它在第 2 步跑 S=4；在那之前守它的就是
上面这三条道理和下面那组纯 Python 测试。
"""

from __future__ import annotations

from typing import Tuple

from ..graph import is_usable_int

#: 一次 post 是发还是收。
SEND = "send"
RECV = "recv"

#: 两个组的**角色**（名字照上游 `_p2p_ops` 的局部变量，`p2p_communication.py:74-84`）。
#: PP == 2 时 `EVEN_SEND_ODD_RECV` 是 `pp_group`、`EVEN_RECV_ODD_SEND` 是 `WORLD`；
#: PP != 2 时两者都是 `pp_group`。**哪个对象由 `transport._pick_groups` 定，本模块只管角色。**
EVEN_SEND_ODD_RECV = "even_send_odd_recv"
EVEN_RECV_ODD_SEND = "even_recv_odd_send"

#: 热身的四个槽位：`(kind, to_next)`。两行**不是随便写的**，是上游 `_p2p_ops` 那两个分支的
#: op 顺序，逐条对应（见本模块 docstring 第 2 节）。改任何一行都会破坏"组顺序逐槽相同"。
_EVEN_STEPS: Tuple[Tuple[str, bool], ...] = (
    (SEND, True),  # send_next
    (RECV, False),  # recv_prev
    (SEND, False),  # send_prev
    (RECV, True),  # recv_next
)
_ODD_STEPS: Tuple[Tuple[str, bool], ...] = (
    (RECV, False),  # recv_prev
    (SEND, True),  # send_next
    (RECV, True),  # recv_next
    (SEND, False),  # send_prev
)


def group_role(kind: str, pp_rank: int) -> str:
    """这一次 post 该用哪个角色的组。**奇偶规则在整个包里只有这一份定义。**

    偶数 rank 发、奇数 rank 收走 `EVEN_SEND_ODD_RECV`；偶数 rank 收、奇数 rank 发走
    `EVEN_RECV_ODD_SEND`。于是**一条通道的两个端点必然算出同一个角色**——发的那头是偶数
    rank 时收的那头就是奇数 rank，两边都得到 `EVEN_SEND_ODD_RECV`。两头用不同的组，消息永远
    配不上，而且**不报错**。
    """
    if kind not in (SEND, RECV):
        raise ValueError(f"kind 只能是 {SEND!r} 或 {RECV!r}，拿到 {kind!r}")
    if not is_usable_int(pp_rank):
        raise TypeError(f"pp_rank 必须是 int，拿到 {type(pp_rank).__name__}")
    if pp_rank < 0:
        raise ValueError(f"pp_rank 不能是负数，拿到 {pp_rank}")
    even = pp_rank % 2 == 0
    if (kind == SEND) == even:
        return EVEN_SEND_ODD_RECV
    return EVEN_RECV_ODD_SEND


def bootstrap_steps(pp_rank: int) -> Tuple[Tuple[str, bool], ...]:
    """热身的四个槽位，按组内 rank 的奇偶给出。

    **永远返回四个**，哪一侧没有对端由调用方跳过（`transport.bootstrap`）。不在这里过滤的
    理由：槽位下标要稳定，否则"一条通道的两个端点在同一个槽位"这句话就没有意义，而那正是
    要守的不变量。
    """
    if not is_usable_int(pp_rank):
        raise TypeError(f"pp_rank 必须是 int，拿到 {type(pp_rank).__name__}")
    if pp_rank < 0:
        raise ValueError(f"pp_rank 不能是负数，拿到 {pp_rank}")
    return _EVEN_STEPS if pp_rank % 2 == 0 else _ODD_STEPS


def role_sequence(pp_rank: int, has_prev: bool, has_next: bool) -> Tuple[str, ...]:
    """这个 rank 实际会按什么顺序碰那两个角色的组（跳过没有对端的槽位）。

    **这就是那次死锁的判据**：所有 rank 的这个序列必须相同，否则两个 rank 建 communicator
    的顺序就不一致。纯函数，所以本机测得到——`tests/test_p2p_order.py` 在 S = 2…8 上逐个
    rank 比过。
    """
    roles = []
    for kind, to_next in bootstrap_steps(pp_rank):
        if to_next and not has_next:
            continue
        if not to_next and not has_prev:
            continue
        roles.append(group_role(kind, pp_rank))
    return tuple(roles)
