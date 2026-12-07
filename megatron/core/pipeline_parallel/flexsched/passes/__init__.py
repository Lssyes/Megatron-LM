# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""post-processing：把只有计算节点的计划补齐成一份可执行、已验证的计划。

调度器只写计算节点（`F` / `BW`）。这里的一串 pass 负责补齐依赖、对端 stage、时间、
收发节点，并且**证明过不死锁**。每个 pass 都是纯函数：只依赖标准库和本包的
`graph`，不碰 torch、不碰 megatron、不读全局参数。

五个 pass 的分工见 `docs/接口.md` 第 9 节。**跑的次序是定死的**（决策表 4.12），下表就是
那个次序；每个 pass 自己的规则、取舍和报错口径写在它那个模块的开头：

====  ===================  ==============================================
次序  模块                 自己定的规则写在哪
====  ===================  ==============================================
1     `pre_validate.py`    七条静态规则 + 在飞激活峰值（12.4，第九条性质）
2     `peer_stage.py`      为什么后继是把 `get_prev_key` 求逆得来的
3     `comm_insert.py`     **插收发节点的"最早安全位置"规则**（4.11）
4     `timing.py`          非阻塞时间模型（post 不阻塞、等在消费点）
5     `comm_validate.py`   纯结构三条：配对、接收早于消费者（4.13）、无孤立
====  ===================  ==============================================

**代码和注释里一律按名字引用 pass，不按编号。** 编号只在这张表和接口文档第 9 节出现：
`add_time` 和 `insert_comm_nodes` 的先后已经换过一次（决策表 4.12），编号写进注释就会
到处过期。

**原地改、原样返回**：pass 往传进来的那个 `Plan` 的节点里填字段（`Node` 是可变的
dataclass，`docs/接口.md` 第 3 节），返回的就是同一个对象，返回值只为了能串起来写。

攒批的 flush 判据在 `flexsched/comm_flush.py`。⚠️ **原来这里写"检查器和运行时必须调同一个
那一份"——那句话现在是错的**：12.1a 之后运行时**逐个 `isend`/`irecv`、不攒批**，pass 链也不
调它（12.3a 删掉了唯一的用处）。**生产路径上没有调用方**，引用它的只剩测试。
这个模块的去留另有裁决（`design` 在 post-is-not-free 那一卡里给了判断）。

`add_time` 扫不动时抛的 `DependencyCycleError` 带一个 `kind` 字段（`StallKind`，三个值：
死锁 / 纯依赖环 / 不可达）。**那是接口契约**（决策表 4.21），所以从本子包导出；具体的
报错措辞不是契约（4.14）。枚举值和判定条件见 `docs/接口.md` 第 9.2.1 节。
"""

from .comm_insert import insert_comm_nodes
from .errors import StallKind
from .comm_validate import validate_comm
from .peer_stage import add_peer_stage
from .pre_validate import in_flight_activation_peaks, pre_validate
from .run import run_passes
from .timing import add_time

__all__ = [
    "StallKind",
    "add_peer_stage",
    "add_time",
    "in_flight_activation_peaks",
    "insert_comm_nodes",
    "pre_validate",
    "run_passes",
    "validate_comm",
]
