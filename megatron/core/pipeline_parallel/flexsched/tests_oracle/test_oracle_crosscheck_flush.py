# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""交叉检查（一）：切批判据，两份独立推导对账。

这一条比 1F1B 对账更要紧，理由在决策表 4.7 和 4.11：**flush / 切批判据正是 zero-bubble
真正栽的地方**——它的检查器按“连续通信段”聚合、运行时按“下一个计算节点是不是正要用这个
recv”决定 flush，两套判据漂移了，于是在 7 个调用点里关掉 3 个检查，**包括最朴素的
1F1B**。而运行时（PR 6）还没写，它**必须**调同一个函数；现在把这份判据钉死，运行时就少
一个会出错的面。

对账的两边：

* `flexsched.comm_flush.collect_batch(nodes, start, forward_only)` —— `impl-a` 写的，
  `add_time` 和 `validate_comm` 都用它，将来运行时也用它。
* `oracle_fixtures.oracle_batch_indices(nodes, start)` —— 裁判自己那份，只从决策表 4.11
  那一句推出来（连续的一段通信节点是一批）。**切批规则在非阻塞模型下没有变**（12.3b：
  12.1 表第 4 行明写「仍然攒成一批 post」，变的只是「这一批不再是会合点」）。

所以这不是「我自己的两份互相印证」：裁判这边只有一份，被测那边也只有一份
（`tests/test_shared_flush_predicate.py` 扫全包断言 `def should_flush` 只有一处定义，
我另外用 `ast` 核过 `should_flush` 和 `collect_batch` 各只有一处真定义）。

**我没有读 `impl-a` 的函数体。** 按决策表 4.14 的界线：import 它、调用它、比对输出可以；
读它怎么实现的不行。比的是**行为**，不是代码——这正是“两份独立推导”的含义。
"""

from __future__ import annotations

import copy
import unittest

import oracle_fixtures as F
import oracle_passes as P
from flexsched.comm_flush import collect_batch

#: 对账用的网格。切批只看节点序列，和 `m >= S` 那条无关，所以把 `m < S` 也放进来。
SIZES = [(s, m) for s in (1, 2, 3, 4, 8) for m in (1, 2, 4, 8)]


class TestBatchSplitAgrees(unittest.TestCase):
    """同一份计划、同一个起点，两边切出来的批必须逐批逐节点一致。"""

    def _compare(self, label, plan, forward_only=False):
        """在**每一个**起点上比，不只在批的开头——这样「某个起点上行为不同」也抓得住。"""
        for stage, seq in enumerate(plan.stages):
            for start in range(len(seq)):
                mine = F.oracle_batch_indices(seq, start)
                theirs = list(collect_batch(seq, start, forward_only))
                if mine != theirs:
                    self.fail(
                        "切批不一致：%s\n"
                        "  stage %d，起点 %d（那里是 %s）\n"
                        "  裁判切出：%s —— %s\n"
                        "  impl-a 切出：%s —— %s\n"
                        "  本 stage 的序列：%s\n"
                        "这是一处**发现**，不要改任一边去迁就对方：切批判据漂移正是 "
                        "zero-bubble 栽的地方（决策表 4.7、4.11）。"
                        % (
                            label,
                            stage,
                            start,
                            seq[start].op.name,
                            mine,
                            [seq[k].op.name for k in mine],
                            theirs,
                            [seq[k].op.name for k in theirs],
                            [n.op.name for n in seq],
                        )
                    )

    def test_agrees_on_hand_written_comm_plans(self):
        for num_stages, num_microbatches in SIZES:
            with self.subTest(S=num_stages, M=num_microbatches):
                self._compare(
                    "手写的带收发计划 S=%d m=%d" % (num_stages, num_microbatches),
                    F.canonical_comm_plan(num_stages, num_microbatches),
                )

    def test_agrees_on_plans_the_passes_actually_produced(self):
        """跑完五个 pass 的真计划——运行时将来拿到的就是这种形状。"""
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())
        for num_stages, num_microbatches in SIZES:
            config = F.make_config(num_stages, num_microbatches)
            plan = P.run_pipeline(
                F.canonical_compute_plan(num_stages, num_microbatches), config
            )
            with self.subTest(S=num_stages, M=num_microbatches):
                self._compare(
                    "pass 产出的计划 S=%d m=%d" % (num_stages, num_microbatches), plan
                )

    def test_agrees_on_the_adversarial_comm_plans(self):
        """拿反例当输入：这些计划是坏的，但「怎么切批」两边照样得一致。

        坏计划是最该对账的地方——合法计划上一致、坏计划上分歧，正是假阳性/假阴性的来源。
        """
        for mutant in F.MUTANTS:
            has_comm = any(
                n.op.is_communication() for seq in mutant.plan.stages for n in seq
            )
            if not has_comm:
                continue
            with self.subTest(mutant=mutant.name):
                self._compare("反例 %s" % mutant.name, copy.deepcopy(mutant.plan))

    def test_agrees_with_forward_only_set(self):
        """`forward_only=True` 这一侧也要一致。

        裁判这边不分 forward_only（连续的通信节点就是一批，和跑不跑反向无关）。如果
        `impl-a` 在 `forward_only=True` 下切得不一样，那它是在判据里多认了一个条件，
        这件事该摆到明面上——**不一致就报**，由监工裁谁对。
        """
        for num_stages, num_microbatches in ((2, 2), (4, 4), (8, 8)):
            with self.subTest(S=num_stages, M=num_microbatches):
                self._compare(
                    "手写的带收发计划（forward_only=True）S=%d m=%d"
                    % (num_stages, num_microbatches),
                    F.canonical_comm_plan(num_stages, num_microbatches),
                    forward_only=True,
                )


class TestOracleHasOnlyOneBatchPredicate(unittest.TestCase):
    """裁判这边确实只有一份切批判据——不然上面那些对账就是自说自话。

    原来这里是一条「替身」测试：把 `oracle_batch_indices` 换成替身，跑性质 7 的会合点
    模拟，断言它真的调了那个函数。**那个模拟按 12.3a 已经整个删掉了**（非阻塞之后死锁
    退化成依赖环），所以这条改成直接数定义处数。

    用 `ast` 而不是 `grep`：`grep 'def should_flush'` 在主干上能数出 6 处，看着像重复定义，
    其实只有 1 处真的 `def`，另外 5 处在文档字符串、注释和按名字断言的测试里。**用 `ast`
    才问出真答案**（决策表 4.14 的裁决和共用事实都记了这一条）。
    """

    def test_the_referee_defines_its_batch_predicate_exactly_once(self):
        import ast
        import pathlib

        here = pathlib.Path(__file__).resolve().parent
        found = []
        for path in sorted(here.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name == "oracle_batch_indices"
                ):
                    found.append("%s:%d" % (path.name, node.lineno))
        self.assertEqual(
            1,
            len(found),
            "裁判这边的切批判据应当只有一处 def，找到 %d 处：%s。"
            "有两处就意味着和 impl-a 的 collect_batch 对账只证明了"
            "『它和我其中一份一致』，钉不死判据。" % (len(found), found),
        )


if __name__ == "__main__":
    unittest.main()
