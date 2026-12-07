# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""把守决策表 4.7：**攒批的判据整个项目只有一份**。

**这个文件的处境在非阻塞改造里变了，必须说清**（技术方案 12.3a、12.3b）：

* 切批规则本身**没有变**（12.3b）：一段连续的通信节点仍然攒成一批用一次
  `batch_isend_irecv` post。`comm_flush.should_flush` / `collect_batch` 一个字没改。
* 变的是**谁需要它**。原来 `validate_comm` 拿它做会合点模拟、`add_time` 拿它算每一批的
  提交时刻；现在会合点模拟整段删掉了（死锁并进依赖环），而 post 不花时间、所以批的切分
  不再影响算出来的时间。**于是 pass 链里没有任何地方需要攒批判据了。**

所以 4.7 的两半现在是这样：

====================================  ====================================
4.7 的要求                            现状
====================================  ====================================
判据只有一份定义                      **仍然把守得住**，见下面那条扫全包的测试
检查器和运行时调的是同一个函数对象    **检查器这一侧暂时没有调用点**。运行时（PR 6）
                                      还没落地，所以"两边"现在只有一边
====================================  ====================================

**这件事已在卡 004 的回执里报给监工**：是把 `comm_flush` 留成"运行时专用的契约"（现在
这样），还是另找一处检查器侧的用处，由监工裁。在那之前这个文件保住两件事：**判据只有
一处定义**（谁再写一份就变红），以及**判据本身的行为有测试**（见
`test_comm_flush.py` 的真值表，和 `oracle` 独立写的那条切批对账）。
"""

from __future__ import annotations

import pathlib
import re
import unittest

import flexsched
import plan_fixtures as fx
from flexsched import comm_flush
from flexsched.graph import OpType
from flexsched.passes import add_peer_stage, insert_comm_nodes, pre_validate

PACKAGE_ROOT = pathlib.Path(flexsched.__file__).resolve().parent


class SharedFlushPredicateTest(unittest.TestCase):
    def test_the_predicate_is_defined_exactly_once_in_the_package(self):
        definitions = []
        users = []
        for path in sorted(PACKAGE_ROOT.rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            if re.search(r"^\s*def should_flush\b", source, re.MULTILINE):
                definitions.append(path.relative_to(PACKAGE_ROOT).as_posix())
            if re.search(r"\bshould_flush\s*\(", source):
                users.append((path.relative_to(PACKAGE_ROOT).as_posix(), source))

        self.assertEqual(
            definitions,
            ["comm_flush.py"],
            "flush 判据只许有一处定义（决策表 4.7）；多出来的那份必须删掉，改成 "
            "import flexsched.comm_flush",
        )
        for name, source in users:
            if name in ("comm_flush.py", "tests/test_comm_flush.py"):
                continue
            self.assertIn(
                "comm_flush",
                source,
                f"{name} 调了 should_flush，但没有引用 comm_flush 模块",
            )

    def test_the_batching_is_defined_exactly_once_too(self):
        # 切批和判据是同一件事（12.3b 确认规则没变），同样只许有一处定义。
        batchers = [
            path.relative_to(PACKAGE_ROOT).as_posix()
            for path in sorted(PACKAGE_ROOT.rglob("*.py"))
            if re.search(
                r"^\s*def collect_batch\b", path.read_text(encoding="utf-8"), re.MULTILINE
            )
        ]
        self.assertEqual(batchers, ["comm_flush.py"])

    def test_the_batching_still_behaves_as_the_contract_says(self):
        """判据没有调用点了，但契约还在：拿一份真计划核对它切出来的批。

        1F1B(2, 2) 的 stage 0 是 `F SA F SA RG BW RG BW`：
        两个 `SEND_ACT` 各自单独成批（后面紧跟计算节点就 flush），
        `SA RG` 那一段进同一批（发送不触发第 2 条判据），`RG` 自己一批。
        """
        plan = fx.one_f_one_b_plan(2, 2)
        pre_validate(plan)
        add_peer_stage(plan)
        insert_comm_nodes(plan)
        nodes = plan.stages[0]
        batches = []
        index = 0
        while index < len(nodes):
            if nodes[index].op.is_communication():
                members = comm_flush.collect_batch(nodes, index, False)
                batches.append([nodes[i].op.name for i in members])
                index += len(members)
            else:
                index += 1
        self.assertEqual(
            batches, [["SEND_ACT"], ["SEND_ACT", "RECV_GRAD"], ["RECV_GRAD"]]
        )

    def test_no_pass_depends_on_the_batching_any_more(self):
        """记录现状：pass 链里没有谁 import `comm_flush`（12.3a 删掉了唯一的用处）。

        这条不是在要求"不许用"，而是把"4.7 的检查器那一侧现在是空的"这件事写在测试里，
        免得它悄悄留在口头上。监工裁了之后改这条。
        """
        # 只看真的 import，不看文字提及 —— 模块说明里引用它是应该的。
        importers = [
            path.relative_to(PACKAGE_ROOT).as_posix()
            for path in sorted((PACKAGE_ROOT / "passes").rglob("*.py"))
            if re.search(
                r"^\s*(from \S+ import .*\bcomm_flush\b|import .*\bcomm_flush\b)",
                path.read_text(encoding="utf-8"),
                re.MULTILINE,
            )
        ]
        self.assertEqual(importers, [])


if __name__ == "__main__":
    unittest.main()
