# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Portions derived from sail-sg/zero-bubble-pipeline-parallelism (BSD-3-Clause).

"""`pre_validate` —— 只做静态检查，一个字段都不改。

调度器交出来的计划先过这一关。这里拦住的全是"人或调度器写错了"的问题，而且每一条
都带定位信息（哪个 stage、哪个节点、违反了第几条），不只说"计划不合法"。

要拦住的七条（编号就是报错信息里的编号）：

====  ====================================================================
规则  内容
====  ====================================================================
0     `len(plan.stages)` 必须等于 `plan.num_stages`。空 stage 也要留一个空列表
      占位，因为外层下标就是 stage 号（`docs/接口.md` 第 6 节）。
1     `plan.stages[i]` 里每个节点的 `stage` 字段必须等于 `i`。
2     每个 `(layer_group, mb)` 的 `F` 恰好一次（不许漏、不许重复）。
3     每个 `(layer_group, mb)` 的 `BW` 恰好一次。
4     同一个 stage 的列表里，某个 `(layer_group, mb)` 的 `BW` 不许排在它的 `F` 之前。
5     输入里不许出现通信节点。收发是 `insert_comm_nodes` 插的，这一关之前不该有。
6     `mb` 必须在 `[0, num_microbatches)`，`layer_group` 必须在
      `[0, num_layer_groups)`。
====  ====================================================================

规则 0 不在任务卡列的六条里，但它是规则 1 的地基（`plan.stages` 的长度和
`num_stages` 不一致时，"stage 字段应该等于下标"这句话本身就没意义了），而且
`docs/接口.md` 第 6 节已经明文要求空 stage 留空列表，所以在这里一并拦住。

检查顺序是有讲究的：**先逐节点查规则 1、5、6，再查计数和次序**。因为 `mb` 或
`layer_group` 越界时，拿它们做计数的键会把错误传染给规则 2、3，报出来的信息就不是
第一现场了。

在飞激活峰值（技术方案 12.4，第九条性质）
-----------------------------------------

非阻塞之后**新的约束是显存不是死锁**（决策表 1.4a、技术方案 12.4）：δ 越大，一个 stage
同时攥着的激活越多，这正是论文 §2.3.1 说 Eager-1F1B 的代价（16 段以上激活显存几乎翻倍）。

**定义**：stage s 的在飞激活数 = 在它自己那张节点表上，**已经做完前向、但还没做反向**的
微批数。按表顺序走一遍，遇到 `F` 加一、遇到 `BW` 减一，峰值就是过程中的最大值。
`in_flight_activation_peaks(plan)` 返回逐 stage 的峰值元组。

**为什么是这个定义**：一个微批的激活要从它的 `F` 一直留到它的 `BW` 用掉，中间都占着显存；
`F` 和 `BW` 之间夹了多少别的微批，就是同时压着多少份激活。这个量**只取决于节点次序**，
不需要时间、不需要通信节点，所以它在本 pass（只有计算节点的那一关）就能算，而且算得准。

对共用展开器铺出来的计划，峰值**恰好等于启动数向量**那一项（`launch[s]`）：预热铺 `w =
N-1` 个 `F` 让计数到 `w`，稳态每轮 `F` 再 `BW` 让它在 `w+1` 和 `w` 之间摆，所以峰值是
`N`。这条性质有测试把守，也是"δ 驱动显存"这句话的精确形式（`N_i = δ·(S-1-i) + 1`）。

**为什么落在这一关（12.4 让 `impl-a` 定，只能一处）**：

1. **它是纯结构量**，只看每个 stage 的 `F` / `BW` 次序 —— 这正是本 pass 手上的东西，
   不需要 `add_time` 的时间，也不需要通信节点。
2. **覆盖所有路径**：`run_passes` 必走本 pass；而且调度器刚交出计划时就是这一关，
   报出来的峰值就是**调度器的本意**，没被后面的 pass 加工过。
3. **失败得早**：一份爆显存的计划不该先被算时间、插收发再被拦。
4. 和监工给 header 类型检查那条的裁法同一个道理：单一地点、覆盖所有路径、本 pass 本来
   就是声明出来的校验器，不产生第二份模型。

**声明了上限就强制，没声明就只报告不拦**（12.4）：上限经 `pre_validate` 的
`max_in_flight_activations` 参数传入，`None` 就只算不拦。**它不是"关掉检查的开关"** ——
没声明时本来就没有这条检查可关（12.4 的原话）。计划文件怎么把这个上限送到这里，还要
`design` / `impl-c` 定一条路（见回执），所以 `run_passes` 暂时不透传它。
"""

from __future__ import annotations

from ..graph import OpType, Plan
from .errors import PlanValidationError, locate


def pre_validate(plan: Plan, max_in_flight_activations=None) -> Plan:
    """静态检查一份只有计算节点的计划。不合法就抛 `PlanValidationError`。

    `max_in_flight_activations` 是在飞激活数的上限（技术方案 12.4）：给了就强制，
    任一 stage 的峰值超过它就报错；`None`（默认）就只算不拦。峰值本身随时可以用
    `in_flight_activation_peaks(plan)` 取。

    不改任何字段；原样返回传进来的那个 `plan`，只为了能和别的 pass 串起来写。
    """
    _check_shape(plan)
    _check_nodes(plan)
    _check_counts(plan)
    _check_order(plan)
    _check_in_flight_activations(plan, max_in_flight_activations)
    return plan


def in_flight_activation_peaks(plan: Plan):
    """逐 stage 的在飞激活峰值（技术方案 12.4），返回一个元组，下标就是 stage。

    定义见本模块开头：按节点表顺序走，`F` 加一、`BW` 减一，取过程中的最大值 ——
    也就是"已经做完前向、还没做反向"的微批数的峰值。

    纯函数，只看节点次序，不看时间、不看通信节点（有通信节点也不影响结果，它们既不加
    也不减）。**报告用的就是它**：谁想知道一份计划压多少激活就调它，不必跑整条 pass 链。
    """
    peaks = []
    for nodes in plan.stages:
        live = 0
        peak = 0
        for node in nodes:
            if node.op is OpType.F:
                live += 1
                peak = max(peak, live)
            elif node.op is OpType.BW:
                live -= 1
        peaks.append(peak)
    return tuple(peaks)


def _check_in_flight_activations(plan: Plan, limit) -> None:
    """声明了上限就强制（技术方案 12.4）。没声明（`None`）只算不拦。"""
    peaks = in_flight_activation_peaks(plan)
    if limit is None:
        return
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise PlanValidationError(
            f"pre_validate：在飞激活上限必须是 >= 1 的整数，拿到 {limit!r}"
            f"（{type(limit).__name__}）"
        )
    for stage, peak in enumerate(peaks):
        if peak > limit:
            raise PlanValidationError(
                f"pre_validate：stage {stage} 的在飞激活峰值是 {peak}，超过声明的上限 "
                f"{limit}（技术方案 12.4：非阻塞之后新的约束是显存）。"
                f"逐 stage 的峰值是 {peaks}。"
                f"峰值 = 已经做完前向、还没做反向的微批数的最大值；"
                f"共用展开器铺出来的计划里它等于启动数向量那一项，所以要降就降 δ"
            )


def _check_shape(plan: Plan) -> None:
    """规则 0：`len(plan.stages)` 和 `num_stages` 必须一致。"""
    if len(plan.stages) != plan.num_stages:
        raise PlanValidationError(
            f"pre_validate 规则 0：plan.stages 有 {len(plan.stages)} 层，"
            f"但 plan.num_stages={plan.num_stages}。外层下标就是 stage 号，"
            f"某个 stage 没有节点时也要留一个空列表占位"
        )


def _check_nodes(plan: Plan) -> None:
    """逐节点查规则 1、5、6。"""
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            where = locate(stage, index, node)
            if node.op.is_communication():
                raise PlanValidationError(
                    f"pre_validate 规则 5：{where} 是通信节点。这个 pass 的输入只能有"
                    f"计算节点（F / BW），收发节点由 `insert_comm_nodes` 插入"
                )
            if node.stage != stage:
                raise PlanValidationError(
                    f"pre_validate 规则 1：{where} 的 stage 字段是 {node.stage}，"
                    f"但它在 plan.stages[{stage}] 里。plan.stages[i] 里每个节点的 "
                    f"stage 都必须等于 i"
                )
            if not 0 <= node.mb < plan.num_microbatches:
                raise PlanValidationError(
                    f"pre_validate 规则 6：{where} 的 mb={node.mb} 越界，"
                    f"合法范围是 [0, {plan.num_microbatches})"
                )
            if not 0 <= node.layer_group < plan.num_layer_groups:
                raise PlanValidationError(
                    f"pre_validate 规则 6：{where} 的 layer_group={node.layer_group} 越界，"
                    f"合法范围是 [0, {plan.num_layer_groups})"
                )


def _check_counts(plan: Plan) -> None:
    """规则 2、3：每个 `(layer_group, mb)` 的 `F` 和 `BW` 各恰好一次。"""
    seen = {}
    for stage, nodes in enumerate(plan.stages):
        for index, node in enumerate(nodes):
            seen.setdefault((node.op, node.layer_group, node.mb), []).append(
                (stage, index, node)
            )

    rules = {OpType.F: 2, OpType.BW: 3}
    for op, rule in rules.items():
        for layer_group in range(plan.num_layer_groups):
            for mb in range(plan.num_microbatches):
                places = seen.get((op, layer_group, mb), [])
                if len(places) == 1:
                    continue
                target = f"(layer_group={layer_group}, mb={mb}) 的 {op.name}"
                if not places:
                    raise PlanValidationError(
                        f"pre_validate 规则 {rule}：{target} 一次也没出现（漏做）。"
                        f"每个 (layer_group, mb) 的 {op.name} 必须恰好一次"
                    )
                where = "、".join(locate(s, i, n) for s, i, n in places)
                raise PlanValidationError(
                    f"pre_validate 规则 {rule}：{target} 出现了 {len(places)} 次（重复）："
                    f"{where}。每个 (layer_group, mb) 的 {op.name} 必须恰好一次"
                )


def _check_order(plan: Plan) -> None:
    """规则 4：同一个 stage 的列表里，`BW` 不许排在同一个 `(layer_group, mb)` 的 `F` 之前。

    只在**同一个 stage 的列表里**比较位置：两者落在不同 stage 时，谁先谁后由依赖和
    各自的列表顺序决定，那是 `add_time` 的离散事件模拟管的事（走不动它会报环）。

    跑到这里时规则 2、3 已经过了，所以同一个 `(op, layer_group, mb)` 在整份计划里只
    出现一次，下面那张表每个键只会被写一次。
    """
    for stage, nodes in enumerate(plan.stages):
        at = {}
        for index, node in enumerate(nodes):
            at[(node.op, node.layer_group, node.mb)] = (index, node)
        for index, node in enumerate(nodes):
            if node.op is not OpType.BW:
                continue
            layer_group, mb = node.layer_group, node.mb
            forward = at.get((OpType.F, layer_group, mb))
            if forward is None:
                continue
            bw_index, bw_node = index, node
            f_index, f_node = forward
            if bw_index < f_index:
                raise PlanValidationError(
                    f"pre_validate 规则 4："
                    f"{locate(stage, bw_index, bw_node)} 排在它的前向"
                    f"{locate(stage, f_index, f_node)}之前。"
                    f"同一个 stage 的列表里，(layer_group={layer_group}, mb={mb}) 的 "
                    f"BW 必须排在它的 F 之后"
                )
