# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""守门的一条：五个 pass 找不到的时候，这条**失败**，不 skip。

为什么要有它：下面三个文件（反例、正例、产物验收）在找不到 pass 的时候会 skip，这样
`impl-a` 还没落地时输出干净。但 skip 在汇总里看着像过——**一个什么都没验的全绿套件比
没有套件更糟**，正是接口文档第 9 节说 zero-bubble 栽过的那个坑（默认关掉的检查器等于
没有检查器）。所以这里留一条会红的，逼着人去看回执：现在是「未验证」，不是「通过」。

它红有两种可能，报错里会说清是哪种：

* `impl-a` 还没落地 —— 预期之中，回执里记「未验证」。
* 落地了，但五个函数的名字或位置不在 `oracle_passes.CANDIDATE_MODULES` 加包内扫名的
  范围里 —— 那是实现和 `docs/接口.md` 第 9 节不一致。该动的是实现或文档，**不是这份
  裁判文件**（决策表 2.4：实现者改不动裁判测试）。
"""

from __future__ import annotations

import unittest

import oracle_passes as P


class TestPassesAreReachable(unittest.TestCase):
    def test_all_five_passes_were_found(self):
        self.assertEqual((), P.MISSING, P.why_missing())

    def test_pass_names_and_order_match_the_decision_table(self):
        # 名字和**次序**都写死在这里，免得哪天悄悄改了而测试跟着改。
        # 次序的口径是决策表 4.12：add_time 在 insert_comm_nodes 之后。
        self.assertEqual(
            (
                "pre_validate",
                "add_peer_stage",
                "insert_comm_nodes",
                "add_time",
                "validate_comm",
            ),
            P.PASS_NAMES,
        )


if __name__ == "__main__":
    unittest.main()
