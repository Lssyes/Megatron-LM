# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""薄传输层：**逐个** `isend` / `irecv` 的非阻塞收发。

**本文件依赖 torch，所以在没有 torch 的机器上一行都执行不到。** 这一层的正确性只有两条路：
**读码，和真机**。

> **不要为了"本机能测"给这一层加抽象层或 mock。** 那是用一个假的 torch 去证明真 torch 的
> 行为——比没有测试更糟，因为它会给出一个站不住的安心感。这一层该有的保障是：把所有**能
> 判的决策**挪到纯 Python 那半边（`program.py` 的动作串、本文件里不碰 torch 的 group 选择
> 规则），这里只剩"照着动作串调 torch"。审这一层请读码 + 看真机日志。

## 为什么是逐个，不是一批（技术方案 12.1a）

本包原来把一段连续的通信节点攒成一批、用一次 `batch_isend_irecv` post，然后把返回值当成
"一个 op 一个 handle"。**那是错的，而且上游明文禁止这个组合**（`review` 2026-12-07 找出来，
监工逐字核过）：

* `model_parallel_config.py` 的 `batch_p2p_comm`："Use batch_isend_irecv instead of individual
  isend/irecv calls. **Must be False if overlap_p2p_comm is True.**"
* `p2p_communication.py` 批量路径上直接 `assert wait_on_reqs` ——**明文禁止把 req 留到以后
  再 wait**。
* `schedules.py:1126` `raise ValueError("Can not use both overlap_p2p_comm and batch_p2p_comm")`

机制上：CUDA 张量上 `batch_isend_irecv` 走 `_coalescing_manager`，整组 op 合成**一个** NCCL
group，拿回来的是**一个** Work。于是"两个 op 一个 handle"，而我们要的是**逐个 op 单独等**
（12.2：send 的 handle 要在那块张量被释放前等到）。

**上游要延迟 handle 时走的是 `_p2p_ops`（逐个 isend/irecv），那正是我们要的那条路**
（12.1a 原话）。

**攒批原本是为了躲 pytorch #129140**（`batch_isend_irecv` 用全局 communicator、逐个 op 用每对
设备各自的 communicator，不同 rank 粒度不同就死锁）。**那个坑的成因是"混用"**——本包现在
**全程逐个**（包括 `bootstrap`），不存在混用。

## 自己写这一层要付的账（12.5），逐笔在这里付

1. **PP == 2**：照上游 `_p2p_ops`（`p2p_communication.py:63-134`）做——**按 rank 奇偶分配两个
   communicator**，见 `_pick_groups`。
2. **坑 1（communicator 不一致）**：`bootstrap()`，而且它也**逐个** post。
3. **`variable_seq_lengths=False`**：`refuse_variable_seq_lengths()`。
4. **边界那一侧的对端显式 `None`，post 时拒绝朝 `None` 的 op**：上游 `prev_rank` / `next_rank`
   是**取模**算的（`p2p_communication.py:166-169`），首段的 `prev_rank` 会**绕回最后一个 rank**，
   类型标注 `int | None` 是假的。构造这个类的人负责置空（`executor._build_transport`），
   `post_*` 负责拒绝。

## post 的顺序不是载荷（为什么这里不排序）

本包曾经有一个 `CANONICAL_ORDER`（所有 rank 用同一个 op 顺序），**它的理由随攒批一起消失了**：
那是为了让一批合成的 NCCL group 在两边一致。现在逐个 post，而且

* `isend` / `irecv` 不阻塞，post 顺序不会造成互等；
* 一个 stage 在同一处最多一发一收，而**发给 next 和从 next 收是两个不同的 `(src,dst)` 有序
  对**，消息配对按有序对各自按序进行，所以**两者的相对 post 顺序影响不到配对**。

所以这里按动作串的顺序 post，不另排。（上游 `_p2p_ops` 的顺序是**按奇偶相反**的，正好说明
"所有 rank 同一个顺序"不是它在做的事。）
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import torch


class P2PTransport:
    """一个流水线相邻对之间的非阻塞收发，**逐个 post，一个 op 一个 handle**。

    `prev_rank` / `next_rank` 是**全局** rank（`None` 表示这一侧不存在）。`P2POp` 和
    `isend`/`irecv` 的 `dst`/`src` 要的也是全局 rank，对得上。
    """

    def __init__(
        self,
        pp_group: Any,
        prev_rank: Optional[int],
        next_rank: Optional[int],
        dtype: Any,
        device: Any = None,
    ) -> None:
        self.pp_group = pp_group
        self.prev_rank = prev_rank
        self.next_rank = next_rank
        self.dtype = dtype
        self.device = device if device is not None else torch.cuda.current_device()
        self.send_group, self.recv_group = _pick_groups(pp_group)
        self._bootstrapped = False

    # ------------------------------------------------------------ post

    def post_send(self, tensor: Any, to_next: bool) -> Any:
        """post 一个 `isend`，**立刻返回** handle。等它是调用方的事（12.2）。"""
        self._require_bootstrapped()
        peer = self._peer(to_next, "发")
        return torch.distributed.isend(tensor=tensor, dst=peer, group=self.send_group)

    def post_recv(self, shape: Sequence[int], from_next: bool) -> Tuple[Any, Any]:
        """post 一个 `irecv` 到一块新分配的缓冲区，返回 ``(handle, 缓冲区)``。

        缓冲区照上游 `_communicate` 的做法分配（`requires_grad=True`、
        `config.pipeline_dtype`、当前设备）。**irecv 正在往里写，所以在等到 handle 之前
        不许读它。**
        """
        self._require_bootstrapped()
        peer = self._peer(from_next, "收")
        buffer = torch.empty(
            tuple(shape), dtype=self.dtype, device=self.device, requires_grad=True
        )
        handle = torch.distributed.irecv(tensor=buffer, src=peer, group=self.recv_group)
        return handle, buffer

    def _peer(self, to_next: bool, what: str) -> int:
        peer = self.next_rank if to_next else self.prev_rank
        if peer is None:
            raise ValueError(
                f"要往{'next' if to_next else 'prev'}{what}，但这一侧没有对端："
                f"计划不该给首/末段排这个方向的节点"
            )
        return peer

    # ------------------------------------------------------- bootstrap

    def bootstrap(self) -> None:
        """第一次真实通信之前热身，把 communicator 建起来（12.5 第二笔账）。

        为什么要热身：建 communicator 本身是集合操作，不同 rank 第一次用到的顺序不一样就会
        互等（pytorch issue #129140）。热身让所有 rank 以**同一个顺序**把它们建起来。

        做法：按**先 next 再 prev** 的固定顺序，各和对端换一个**一个元素**的张量。首/末段
        缺的那一侧自动跳过，没跳过的那几步顺序对所有 rank 一致。

        **也是逐个 `isend`/`irecv`**——用 `batch_isend_irecv` 热身恰好会制造 12.1a 说的那种
        "混用"，而热身本来就是为了躲那个坑。

        形状**写死一个元素**，不收参数：传真实形状进来会搬整块激活，而且各 stage 形状不同时
        会按不同大小收发（`review` 2026-12-07 指出的）。只做一次，第二次调是空操作。
        """
        if self._bootstrapped:
            return
        # 先立标记：下面要调 post_*，而它们会检查这个标记。
        self._bootstrapped = True
        for to_next in (True, False):
            peer = self.next_rank if to_next else self.prev_rank
            if peer is None:
                _log(f"{self._who()} to_next={to_next} 这一侧没有对端，跳过")
                continue
            sent = torch.empty((1,), dtype=self.dtype, device=self.device)
            _log(
                f"{self._who()} 即将 isend to_next={to_next} dst={peer} "
                f"group={_group_label(self.send_group)}"
            )
            send_handle = torch.distributed.isend(
                tensor=sent, dst=peer, group=self.send_group
            )
            received = torch.empty((1,), dtype=self.dtype, device=self.device)
            _log(
                f"{self._who()} 即将 irecv to_next={to_next} src={peer} "
                f"group={_group_label(self.recv_group)}"
            )
            recv_handle = torch.distributed.irecv(
                tensor=received, src=peer, group=self.recv_group
            )
            _log(f"{self._who()} 即将 wait(send) to_next={to_next}")
            send_handle.wait()
            _log(f"{self._who()} 即将 wait(recv) to_next={to_next}")
            recv_handle.wait()
            _log(f"{self._who()} to_next={to_next} 这一轮完成")
        _log(f"{self._who()} 热身完成")

    def _who(self) -> str:
        """日志前缀：全局 rank 和组内 rank 都要有。

        **两个都要**：`_pick_groups` 按**组内** rank 的奇偶分组，而 `isend` / `irecv` 的
        `dst` / `src` 是**全局** rank。只打一个的话，对不上日志里的 `dst=` 和奇偶判断。
        """
        return (
            f"global_rank={torch.distributed.get_rank()} "
            f"pp_rank={self.pp_group.rank()}/{self.pp_group.size()}"
        )

    def _require_bootstrapped(self) -> None:
        if not self._bootstrapped:
            raise AssertionError(
                "post 之前必须先 bootstrap()：不热身的话不同 rank 第一次建 communicator 的"
                "顺序可能不同，会死锁（pytorch issue #129140，技术方案 12.5 第二笔账）"
            )


def _log(message: str) -> None:
    """热身的诊断日志，**无条件打，每个 rank 都打**。

    **为什么不设开关**：热身一个进程只跑一次（`executor._build_transport` 缓存实例），所以
    这里总共只有几行，刷不了屏。而它要照亮的那件事**没有别的照亮办法**：communicator 懒初始化
    挂住的时候，进程既不报错也不退出，`py-spy` 之外唯一的线索就是"最后一行日志停在哪"。
    2026-12-07 真机上那次 40 秒零进展，就是因为这里一行日志都没有，只能从代码推断。

    **不用 `print_rank_0`**：这件事的全部内容就是**两个 rank 的顺序不一样**，只打 rank 0 的话
    恰好把要看的东西丢掉。
    """
    print(f"[flexsched/bootstrap] {message}", flush=True)


def _group_label(group: Any) -> str:
    """日志里怎么称呼一个进程组。

    **按身份判，不按名字**：`WORLD` 是不是同一个对象，是这里唯一要分清的事（12.5 第 1 笔账
    的双组就是 `pp_group` 和 `WORLD`）。`ProcessGroup.name()` 之类在不同 torch 版本上形状不一，
    而 `is` 不会。
    """
    if group is torch.distributed.group.WORLD:
        return "WORLD"
    return "pp_group"


def _pick_groups(pp_group: Any) -> Tuple[Any, Any]:
    """本 rank 的发/收各用哪个 communicator —— **照抄上游 `_p2p_ops`**。

    上游在 `p2p_communication.py:74-84` 做的是：`group.size() == 2` 且后端不是 ucc 时，
    让**一条方向**改用 `torch.distributed.group.WORLD`，并按 rank 奇偶分配：

    * `even_send_odd_recv_group = pp_group`
    * `even_recv_odd_send_group = WORLD`

    于是**偶数 rank 发、奇数 rank 收**都在 `pp_group` 上（偶→奇那条方向），
    **偶数 rank 收、奇数 rank 发**都在 `WORLD` 上（奇→偶那条方向）——**每条方向各有自己的
    communicator**，这正是它注释说的"to allow the overlap of the independent
    communications"。

    为什么 PP == 2 要这样：那时 prev 和 next 是**同一个对端**，两条方向挤在一个 communicator
    上会互相挡住。上游注明用全局组是安全的，因为 p2p 的收发端是按**全局 rank** 指定的
    （我们也是）。ucc 后端是例外（全局 communicator 恒为 nccl），所以那种后端走 else。

    `size() != 2` 时两者都是 `pp_group`，和上游一致。
    """
    other = pp_group
    if pp_group.size() == 2 and torch.distributed.get_backend(pp_group) != 'ucc':
        other = torch.distributed.group.WORLD
    if pp_group.rank() % 2 == 0:
        return pp_group, other  # 偶数 rank：发走 pp_group、收走 other
    return other, pp_group  # 奇数 rank：发走 other、收走 pp_group


def refuse_variable_seq_lengths(config: Any) -> None:
    """12.5 第三笔账：`variable_seq_lengths` 必须是 `False`。

    上游 `_communicate` 会先 `_communicate_shapes` 通信一次形状再传数据，**我们这一层不做**
    ——形状是调用方按 `get_tensor_shapes` 预分配的。开了变长序列就会按错的形状接收，
    **不报错、是静默的错数据**，所以在这里当场拦住。
    """
    if getattr(config, 'variable_seq_lengths', False):
        raise ValueError(
            "flexsched 第一版不支持 variable_seq_lengths=True。本包自己那层传输不像上游"
            "`_communicate` 那样先通信一次形状，而是按 get_tensor_shapes 预分配，"
            "所以变长序列会按错的形状接收（技术方案 12.5 第三笔账）"
        )
