# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""把五个 pass 串起来：`run_passes`。

**没有开关。** 没有 `validate=False`，没有 `skip_deadlock_check`，没有环境变量。
检查器永远开着 —— 这是决策表 4.7，来历是 zero-bubble 分叉在 7 个调用点里关掉了 3 个
检查（包括最朴素的 1F1B），一个默认关掉的检查器等于没有。

要单独跑某一个 pass（写新调度器时调试用），直接从本包 import 那一个函数；每个 pass
都能独立调用、独立测试。但"交给运行时的计划"必须是 `run_passes` 的输出。
"""

from __future__ import annotations

from ..graph import GraphConfig, Plan
from .comm_insert import insert_comm_nodes
from .comm_validate import validate_comm
from .peer_stage import add_peer_stage
from .pre_validate import pre_validate
from .timing import add_time


def run_passes(plan: Plan, config: GraphConfig) -> Plan:
    """依次跑五个 pass，返回同一个 `plan`（原地补齐）。

    顺序是定死的（决策表 4.12），每一步都依赖前一步：

    1. `pre_validate`：静态检查（漏做、重复、次序错、越界）。
    2. `add_peer_stage`：填 `recv_peer_stage` / `send_peer_stage`（顺带查依赖写错）。
    3. `insert_comm_nodes`：插收发节点，配 `comm_pair_id`。
    4. `add_time`：离散事件模拟填时间（顺带查依赖环 / 不可达）。**非阻塞之后通信死锁
       也归它** —— 它退化成了依赖环（技术方案 12.3、12.3a）。
    5. `validate_comm`：收发的纯结构三条（配对、接收早于消费者、没有孤立的收或发）。

    **`add_time` 排在插收发节点之后**，于是它一视同仁地处理所有节点。理由和 4.7 同一个：
    少一份重复的计时模型，两份会漂移。

    一处暂时的缺口：`pre_validate` 可以强制"在飞激活上限"（技术方案 12.4），但计划文件
    怎么把那个上限送进来还缺一条路（`GraphConfig` 没有这个字段），所以这里**不透传**它，
    走 `run_passes` 时只报告不拦。要强制就直接调 `pre_validate(plan, limit)`。

    任何一步不过都会抛异常，**不会返回一份"大概能用"的计划**。
    """
    pre_validate(plan)
    add_peer_stage(plan)
    insert_comm_nodes(plan)
    add_time(plan, config)
    validate_comm(plan)
    return plan
