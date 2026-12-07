# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""post-processing：把只有计算节点的计划补齐成一份可执行、已验证的计划。

调度器只写计算节点（`F` / `BW`）。这里的一串 pass 负责补齐依赖、对端 stage、时间、
收发节点，并且**证明过不死锁**。每个 pass 都是纯函数：只依赖标准库和本包的
`graph`，不碰 torch、不碰 megatron、不读全局参数。

五个 pass 的分工见 `docs/接口.md` 第 9 节；每个 pass 自己的规则、取舍和报错口径写在
它那个模块的开头：

======  ===================  ==========================================
pass    模块                 自己定的规则写在哪
======  ===================  ==========================================
1       `pre_validate.py`    七条静态规则（报错信息里的编号就是它们）
2       `peer_stage.py`      为什么后继是把 `get_prev_key` 求逆得来的
3       `timing.py`          能开始的三个条件；扫不动就是环
4       `comm_insert.py`     **插收发节点的"最早安全位置"规则**
5       `comm_validate.py`   攒批、配对、判死锁的模型
======  ===================  ==========================================

**原地改、原样返回**：pass 往传进来的那个 `Plan` 的节点里填字段（`Node` 是可变的
dataclass，`docs/接口.md` 第 3 节），返回的就是同一个对象，返回值只为了能串起来写。

攒批的 flush 判据不在本子包里，在 `flexsched/comm_flush.py`：**检查器和运行时必须调
同一个那一份**（决策表 4.7）。
"""

from .comm_insert import insert_comm_nodes
from .comm_validate import validate_comm
from .peer_stage import add_peer_stage
from .pre_validate import pre_validate
from .run import run_passes
from .timing import add_time

__all__ = [
    "add_peer_stage",
    "add_time",
    "insert_comm_nodes",
    "pre_validate",
    "run_passes",
    "validate_comm",
]
