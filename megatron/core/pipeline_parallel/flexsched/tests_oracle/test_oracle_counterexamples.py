# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""反例套：检查器该拦住的那些计划，它拦不拦，报错说不说得清。

每个反例的构造、它坏在哪、放它过去会出什么事，都写在 `oracle_fixtures.MUTANTS` 里。
这个文件只负责「喂给哪个 pass」和「怎么断言」。

喂给哪个 pass，按 `docs/接口.md` 第 9 节的分工加**决策表 4.12 的新顺序**
（`pre_validate` → `add_peer_stage` → `insert_comm_nodes` → `add_time` → `validate_comm`）：

| 反例破坏的性质 | 喂给 |
|---|---|
| 1、2、3（位置、完备、局部次序） | `pre_validate` 一个 |
| 4 之「前驱不存在」 | `add_peer_stage` 一个（见下） |
| 4 之「成环」 | `pre_validate` → `add_peer_stage` → `insert_comm_nodes` → `add_time`，按生产里的顺序 |
| 5、6、7（配对、接收早于消费、死锁） | `validate_comm` 一个 |

有三处要解释：

* **「前驱不存在」为什么绕过 pass 1。** 只要 pass 1 的那条性质成立（每个 `(layer_group,
  mb)` 的 F 和 BW 各恰好一次），`get_prev_key` 返回的 key 就**一定**在计划里——它只会
  返回同一个 mb、层组加减一的 key。所以 pass 2 那条「前驱找不到」的分支在 pass 1 之后
  是到不了的。要量它只能单独喂 pass 2。这不是钻空子：接口文档第 9 节明确要求 pass 2
  自己有这条检查并打印缺的 key，一条到不了的检查和没有一样。
* **性质 5、6、7 的反例是「已经插好收发节点」的计划**，因为这三条性质说的都是 pass 4
  之后的形状。所以它们从 `oracle` 自己手写的那份带收发的计划上改出来，不经过 pass 4。
  其中性质 7 的两个反例，pass 4 自己大概不会产出（它会把 SEND 紧贴在产出它的计算节点
  后面），但 pass 5 必须真的拦得住：手写的计划文件、将来别的 pass 4 写法，都可能产出
  这种形状，而「一个默认关掉或者拦不住的检查器等于没有」。
* **性质 6 只认 `validate_comm`，没有备选链。** 口径是**决策表 4.13**：pass 5 要查
  「每个 `RECV_*` 排在消费它的计算节点之前」，找不到消费者也报错。
  这里原来挂着一条「不行再试 `add_time`」的备选链，已经去掉：`add_time` 对一份带收发
  节点的计划另有它**正当的**说法，于是红的理由会变成一条和性质 6 毫无关系的消息，
  不读报错正文的人会误判成「`add_time` 坏了」。**一个红得不是因为它要查的那件事的测试，
  比没有这条测试更糟。**
"""

from __future__ import annotations

import copy
import unittest

import oracle_assert as A
import oracle_fixtures as F
import oracle_passes as P

#: 反例声称的 checker → 可接受的 pass 链；任意一条链抛异常就算拦住了。
CHECKER_CHAINS = {
    "pre_validate": (("pre_validate",),),
    "add_peer_stage": (("add_peer_stage",),),
    # 成环那两条要走到 `add_time`，而按决策表 4.12 它排在 `insert_comm_nodes` 之后，
    # 所以这里跑的是生产里的那一整截前缀，不是只跑 1→2→3。
    "add_time": (("pre_validate", "add_peer_stage", "insert_comm_nodes", "add_time"),),
    # 通信造成的循环等待那两条，计划**本来就带着收发节点**（它们刻画的就是收发位置的
    # 问题），所以不能再过一遍 `insert_comm_nodes`——那会把收发节点插两份。直接喂
    # `add_time`：按 12.3a，死锁退化成依赖环，归它的离散事件模拟。
    "add_time_on_comm_plan": (("add_time",),),
    "validate_comm": (("validate_comm",),),
}


def _needs_passes(test):
    if P.MISSING:
        raise unittest.SkipTest(P.why_missing())


class TestCheckerRejectsEveryCounterexample(unittest.TestCase):
    """每个反例：检查器必须抛异常，而且消息里说得出卡在哪。"""

    def setUp(self):
        _needs_passes(self)

    def test_every_counterexample_is_rejected_with_a_locating_message(self):
        for mutant in F.MUTANTS:
            chains = CHECKER_CHAINS[mutant.checker]
            with self.subTest(
                mutant=mutant.name, prop=mutant.prop, severity=mutant.severity
            ):
                errors = []
                for chain in chains:
                    plan = copy.deepcopy(mutant.plan)

                    def run(plan=plan, chain=chain):
                        for name in chain:
                            plan = P.run_pass(name, plan, mutant.config)

                    try:
                        run()
                    except Exception as exc:  # noqa: BLE001 —— 裁判不替实现选异常类型
                        errors.append("%s: %s" % (type(exc).__name__, exc))
                        break
                if not errors:
                    self.fail(
                        "反例 %s（性质 %d，%s）没有被拦住。\n"
                        "这份计划坏在：%s\n"
                        "该拦住它的是：%s（跑过的链：%s）\n"
                        "放它过去的实现会出的事：%s"
                        % (
                            mutant.name,
                            mutant.prop,
                            mutant.severity,
                            mutant.broken,
                            mutant.checker,
                            " / ".join("→".join(c) for c in chains),
                            mutant.catches,
                        )
                    )
                report = A.localizer_report(errors[0], mutant.localize_candidates())
                if report:
                    self.fail(
                        "反例 %s（性质 %d，%s）\n%s" % (mutant.name, mutant.prop, mutant.severity, report)
                    )


class TestCheckerIsNotJustRejectingEverything(unittest.TestCase):
    """反例套单独看有个洞：一个「见谁都报错」的检查器能全过。这里把它堵上。

    堵法：合法计划必须过得去。这条和 `test_oracle_positive.py` 重复是故意的——反例套
    自己就得带着这个对照，不然把正例文件删了，反例套还会显示全绿。
    """

    def setUp(self):
        _needs_passes(self)

    def test_a_legal_plan_still_passes_each_checker_used_above(self):
        for num_stages, num_microbatches in ((1, 1), (2, 2), (4, 8)):
            config = F.make_config(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches):
                plan = F.canonical_compute_plan(num_stages, num_microbatches)
                for name in ("pre_validate", "add_peer_stage", "add_time"):
                    plan = P.run_pass(name, plan, config)
                # 带收发的那份直接喂 pass 5：性质 5/6/7 的反例就是从它改出来的。
                P.run_pass(
                    "validate_comm",
                    F.canonical_comm_plan(num_stages, num_microbatches),
                    config,
                )


if __name__ == "__main__":
    unittest.main()
