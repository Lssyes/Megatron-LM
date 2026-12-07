# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""卡 004 的交付核心：独立验「δ≥3 真的不再死锁」。

这是决策表 1.4a 那次范围变更（「连非阻塞一起做」）的验收第一条（技术方案 12.7 第 1 条）。
改造之前 **δ≤2 能跑、δ≥3 一律死锁**，和 S、m 都无关；按论文式 11，δ≤2 ⇔ `c ≤ (f+b)/2`,
而论文 §2.3.1 说那正好是 Eager-1F1B 已经覆盖的那一半——也就是说，改造前的 H-1F1B 只覆盖
了别人已经覆盖的区间，而唯一那条真慢链路落在跑不了的一侧。所以这一条不是走形式。

**顺序是硬的，不许反**（卡 004 第 7 件，也是我自己卡 002 立的规矩）：

1. 先证明这套扫描**在 δ≥3 真坏掉的时候会红**（`TestTheSweepWouldGoRedIfDeltaStillBroke`）。
2. **然后**才报「δ∈{1,2,3,4,5,8} 全过」（`TestDeltaSweep`）。

没有第 1 步的「全部通过」不算证据：一个只会绿的扫描和没有扫描一样。

网格由 `m >= δ(S-1)+1` 定（硬断言在 `canonical_delta_plan` 里）。不满足时启动数向量的
钳位会**悄悄改掉 δ**，而且**没有哪一层会拦住**——规则 3 只要求非增，钳位保持非增，所以
钳位后的向量照样通得过 `validate_launch_counts`（决策表 4.18 的病例，自检里有实测）。

计划是**独立**铺的（照接口文档第 13、14 节），不调 `impl-b` 的调度器；另有一条和
`manual_launch` 的对账，又是一组两份独立推导。
"""

from __future__ import annotations

import copy
import unittest

import oracle_fixtures as F
import oracle_passes as P

#: 技术方案 12.7 第 1 条点名要扫的 δ。
DELTAS = (1, 2, 3, 4, 5, 8)

#: stage 数。`m` 不固定——它必须跟着 δ 走，见文件头。
STAGES = (2, 3, 4)


def _grid():
    """`(S, m, δ)` 三元组。`m` 取该 δ 的下限，再多取一个更宽松的点。"""
    for num_stages in STAGES:
        for delta in DELTAS:
            need = F.min_microbatches_for_delta(num_stages, delta)
            for num_microbatches in (need, need + 2):
                yield num_stages, num_microbatches, delta


def _old_model_batch(nodes, start: int) -> list:
    """旧模型里"一批"是哪些下标：从 `start` 起连续的一段通信节点。

    ⚠️ **这是作废模型的一部分，所以它留在本文件里，不进 `oracle_fixtures`。**
    它原来是 `oracle_fixtures.oracle_batch_indices`，那边还同时被一条和
    `comm_flush.collect_batch` 的交叉对账用着。那条对账随 `comm_flush` 一起删了——
    **一个没有消费者的谓词，它的交叉对账不是 4.14 的实例，只是它的外观**，而留着会被读成
    "这一块是被双重核过的"。于是这个函数只剩本文件这一个用处，而按
    `TestTheSweepWouldGoRedIfDeltaStillBroke` 自己定的规矩（"刻画已作废旧模型的东西不放进
    `oracle_fixtures`，留在正式判定里会被下一个人当成现行口径"），它就该搬到这里。

    `start` 指在计算节点上时返回空列表（那里不起批）。
    """
    out = []
    k = start
    while k < len(nodes) and nodes[k].op.is_communication():
        out.append(k)
        k += 1
    return out


class TestTheSweepWouldGoRedIfDeltaStillBroke(unittest.TestCase):
    """**第 1 步**：证明这套扫描会咬人。先有这一条，「全部通过」才算证据。

    做法：拿改造**前**的那个判据（会合点 / 阻塞语义）去判同一批 δ 计划。按技术方案
    12.3 的推理，会合点语义下 δ≥3 会死锁，所以这个退化版判据应当在 δ≥3 上报问题、在
    δ≤2 上不报。**跑出这个分界，就证明扫描量的确实是「δ 大了还能不能过」这件事**，
    而不是什么都没量。

    这里的会合点模拟是本文件里的一份**一次性**退化实现（见 `_rendezvous_stuck`），
    刻意**不**放进 `oracle_fixtures`：它刻画的是已经作废的旧模型，留在正式判定里会被
    下一个人当成现行口径。
    """

    @staticmethod
    def _rendezvous_stuck(plan):
        """旧模型（会合点）下推进模拟；返回卡住的 `(stage, 下标)` 列表。

        判据是作废前那一版：一段连续的通信节点攒成一批，**这一批是个 rendezvous**，
        批里每一对都要两头都挂上才算消解；一轮下来没有任何一批能完成就是卡住。
        """
        num = len(plan.stages)
        ptr = [0] * num
        pairs = F._pair_positions(plan)
        resolved = set()
        while True:
            changed = False
            for s in range(num):
                seq = plan.stages[s]
                while ptr[s] < len(seq) and seq[ptr[s]].op.is_computation():
                    ptr[s] += 1
                    changed = True
            batches = [
                [(s, k) for k in _old_model_batch(plan.stages[s], ptr[s])]
                for s in range(num)
            ]
            posted = set()
            for batch in batches:
                posted.update(batch)
            for pair_id, slot in pairs.items():
                if len(slot["send"]) == 1 and len(slot["recv"]) == 1:
                    if slot["send"][0] in posted and slot["recv"][0] in posted:
                        resolved.add(pair_id)
            for s in range(num):
                batch = batches[s]
                if batch and all(
                    plan.stages[x[0]][x[1]].comm_pair_id in resolved for x in batch
                ):
                    ptr[s] += len(batch)
                    changed = True
            if not changed:
                break
        return [(s, ptr[s]) for s in range(num) if ptr[s] < len(plan.stages[s])]

    def _comm_plan_for(self, num_stages, num_microbatches, delta):
        """把 δ 计划补上收发节点（裁判自己插，不过 pass）。"""
        base = F.canonical_delta_plan(num_stages, num_microbatches, delta)
        return F.attach_comm_nodes(base)

    def test_the_old_rendezvous_predicate_splits_at_delta_2(self):
        """旧判据必须在 δ≤2 放行、δ≥3 卡住 —— 这就是「改造前的墙」。"""
        seen = {}
        for num_stages in STAGES:
            for delta in DELTAS:
                num_microbatches = F.min_microbatches_for_delta(num_stages, delta) + 2
                plan = self._comm_plan_for(num_stages, num_microbatches, delta)
                stuck = self._rendezvous_stuck(plan)
                seen.setdefault(delta, set()).add(bool(stuck))
                with self.subTest(S=num_stages, delta=delta, M=num_microbatches):
                    if delta <= 2:
                        self.assertEqual(
                            [], stuck, "δ<=2 在旧判据下本来就该能跑（改造前也能跑）"
                        )
                    else:
                        self.assertNotEqual(
                            [],
                            stuck,
                            "δ>=3 在旧判据下应当卡住。如果这里不卡，说明这套扫描根本"
                            "量不出「δ 大了能不能过」，那么下面那条「全部通过」就不是证据。",
                        )
        # 分界确实落在 2/3 之间，而不是处处一样。
        self.assertEqual({1: {False}, 2: {False}}, {d: seen[d] for d in (1, 2)})
        self.assertEqual(
            {3: {True}, 4: {True}, 5: {True}, 8: {True}},
            {d: seen[d] for d in (3, 4, 5, 8)},
        )


class TestDeltaSweep(unittest.TestCase):
    """**第 2 步**：δ∈{1,2,3,4,5,8} 全部通过五个 pass。

    只有上面那条绿了，这里的「全部通过」才算证据。
    """

    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def test_every_delta_passes_the_whole_pass_chain(self):
        for num_stages, num_microbatches, delta in _grid():
            plan = F.canonical_delta_plan(num_stages, num_microbatches, delta)
            config = F.make_config(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches, delta=delta):
                P.run_pipeline(plan, config)

    def test_the_swept_plans_really_have_the_delta_we_asked_for(self):
        """**从产出物反推 δ 再断言**（决策表 4.18a + 12.7 第 1 条）。

        不这么做的话，钳位把 δ 改掉了也看不出来——而「扫了等于没扫、还给出全部通过的假
        证据」正是那个坑。注意这里反推的是**跑完五个 pass 之后**那份计划，所以它顺带也
        证明了 pass 没有动调度器铺好的计算节点。
        """
        for num_stages, num_microbatches, delta in _grid():
            plan = F.canonical_delta_plan(num_stages, num_microbatches, delta)
            config = F.make_config(num_stages, num_microbatches)
            out = P.run_pipeline(plan, config)
            with self.subTest(S=num_stages, M=num_microbatches, delta=delta):
                self.assertEqual(
                    tuple([delta] * (num_stages - 1)), F.derive_deltas_from_plan(out)
                )

    def test_output_satisfies_the_shape_properties_for_every_delta(self):
        for num_stages, num_microbatches, delta in _grid():
            plan = F.canonical_delta_plan(num_stages, num_microbatches, delta)
            config = F.make_config(num_stages, num_microbatches)
            out = P.run_pipeline(plan, config)
            for prop in F.SHAPE_PROPERTY_IDS:
                label, check = F.ORACLE_PROPERTIES[prop]
                with self.subTest(
                    S=num_stages, M=num_microbatches, delta=delta, prop=prop, label=label
                ):
                    self.assertEqual([], check(out, config))

    def test_times_are_consistent_for_every_delta(self):
        for num_stages, num_microbatches, delta in _grid():
            plan = F.canonical_delta_plan(num_stages, num_microbatches, delta)
            config = F.make_config(num_stages, num_microbatches)
            out = P.run_pipeline(plan, config)
            with self.subTest(S=num_stages, M=num_microbatches, delta=delta):
                self.assertEqual([], F.oracle_check_p8_times(out, config))


class TestDeltaPlansAgreeWithManualLaunch(unittest.TestCase):
    """δ 计划和 `manual_launch` 调度器对账 —— 又一组两份独立推导。

    我按接口文档第 13、14 节独立铺；`manual_launch` 拿同一个向量走主干的展开器。
    不一致就是发现，不假定哪一边对。
    """

    def test_same_shape_as_manual_launch(self):
        from flexsched import build_options, build_plan

        for num_stages, num_microbatches, delta in _grid():
            launch = F.launch_counts_for_delta(num_stages, num_microbatches, delta)
            config = F.make_config(num_stages, num_microbatches)
            theirs = build_plan(
                "manual_launch", config, build_options("manual_launch", {"launch": launch})
            )
            mine = F.canonical_delta_plan(num_stages, num_microbatches, delta)
            shape = lambda p: [  # noqa: E731
                [(n.op.name, n.stage, n.mb, n.layer_group) for n in seq]
                for seq in p.stages
            ]
            with self.subTest(S=num_stages, M=num_microbatches, delta=delta):
                self.assertEqual(shape(mine), shape(theirs))


if __name__ == "__main__":
    unittest.main()
