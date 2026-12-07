# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""post-processing：把只有计算节点的计划补齐成一份可执行、已验证的计划。

调度器只写计算节点（`F` / `BW`）。这里的一串 pass 负责补齐依赖、对端 stage、时间、
收发节点，并且**证明过不死锁**。每个 pass 都是纯函数：只依赖标准库和本包的
`graph`，不碰 torch、不碰 megatron、不读全局参数。

五个 pass 的分工见 `docs/接口.md` 第 9 节，细节和取舍见 `docs/pass.md`。

**原地改、原样返回**：pass 往传进来的那个 `Plan` 的节点里填字段（`Node` 是可变的
dataclass，`docs/接口.md` 第 3 节），返回的就是同一个对象，返回值只为了能串起来写。
"""

from .peer_stage import add_peer_stage
from .pre_validate import pre_validate
from .timing import add_time

__all__ = [
    "add_peer_stage",
    "add_time",
    "pre_validate",
]
