# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""接口文档第 12 节那张状态表，拿路径和文件系统对账。

**这个文件存在的理由**：2026-12-07 那张表**四行同时过期**——它说"运行时执行器 还没有"，
而那时 `runtime/executor.py` 已经在真机上跑过了；它说四个调度器"在做"，而四个都已合并。
而文档卷首当时正好写着"第 12 节是状态表：什么还没有（**别照着写 import**）"，
**于是文档主动把读者送向了一张过期的表**。

一张手写的状态表**一定会**再过期一次：它描述的是会动的东西，而它自己不会动。所以现在表里
每一行都带路径，由这个文件对账——**标成"已有"的必须存在，标成"还没有"的必须不存在**。
后面那一半同样要紧：`impl-c` 那层哪天落地了，这条测试会红，于是表会被改对，而不是继续说
"还没有"。

路径是**从文档里抽出来的**，测试里没有第二份拷贝（4.20）。
"""

from __future__ import annotations

import pathlib
import re
import unittest

import flexsched

PACKAGE_DIR = pathlib.Path(flexsched.__file__).resolve().parent
DOC_PATH = PACKAGE_DIR / "docs" / "接口.md"

#: 第 12 节那张表的两种状态写法。
PRESENT = "**已有**"
ABSENT = "**还没有**"


def status_rows():
    """第 12 节"哪些东西存在"那张表的行：``(路径元组, 这一行声称存在吗, 原文)``。

    只认那一张表：从它的表头往下读，读到空行或下一个标题为止。认表头而不认"全文所有表格"，
    是为了不把别的小节里的表格也卷进来。
    """
    text = DOC_PATH.read_text(encoding="utf-8")
    marker = "| 事 | 谁做 | 路径 | 状态 |"
    if marker not in text:
        raise AssertionError(
            f"接口文档第 12 节那张带路径的状态表不见了（找不到表头 {marker!r}）。"
            f"它要是被改回不带路径的形状，这条测试就守不住它了"
        )
    after = text.split(marker, 1)[1]
    rows = []
    for line in after.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("|"):
            break
        if set(stripped) <= set("|- "):
            continue  # |---|---| 那一行
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 4:
            raise AssertionError(f"这一行不是四格：{stripped!r}")
        paths = tuple(re.findall(r"`([^`]+\.(?:py|sh))`", cells[2]))
        if PRESENT in cells[3]:
            present = True
        elif ABSENT in cells[3]:
            present = False
        else:
            raise AssertionError(
                f"状态列既没有 {PRESENT} 也没有 {ABSENT}：{stripped!r}"
            )
        rows.append((paths, present, stripped))
    return rows


class TheTableIsNotVacuousTest(unittest.TestCase):
    """**先证这张表读出来了。**

    读不出来的话下面那个循环会扫 0 行，**而扫 0 行的循环是绿的**（决策表 3.10）——
    那就又成了一个"停在缺陷看不见处"的夹具，而本文件正是为一次这样的失效才存在的。
    """

    def test_the_doc_is_there(self) -> None:
        self.assertTrue(DOC_PATH.is_file(), f"找不到接口文档：{DOC_PATH}")

    def test_rows_were_parsed(self) -> None:
        rows = status_rows()
        self.assertGreaterEqual(len(rows), 5, f"只读出 {len(rows)} 行，表格形状变了？")

    def test_every_row_names_at_least_one_path(self) -> None:
        for paths, _, raw in status_rows():
            with self.subTest(row=raw[:60]):
                self.assertTrue(paths, "这一行没有路径，于是这条测试对它无能为力")

    def test_both_states_are_represented(self) -> None:
        """两种状态都要有人用。

        **全是"已有"的话，"标成还没有的必须不存在"那一半就从来没被执行过**——那一半正是
        `impl-c` 落地时会把表叫醒的那一半。
        """
        states = {present for _, present, _ in status_rows()}
        self.assertEqual(states, {True, False}, f"只出现了 {states}")


class TheTableAgreesWithTheTreeTest(unittest.TestCase):
    def test_everything_claimed_present_exists(self) -> None:
        for paths, present, raw in status_rows():
            if not present:
                continue
            for name in paths:
                with self.subTest(path=name):
                    self.assertTrue(
                        (PACKAGE_DIR / name).exists(),
                        f"第 12 节说它已有，但文件不在：{name}（{raw[:60]}）",
                    )

    def test_nothing_claimed_absent_exists(self) -> None:
        """**这一半同样要紧。**

        落地了却还写着"还没有"，是上次那四行过期的确切形状。
        """
        for paths, present, raw in status_rows():
            if present:
                continue
            for name in paths:
                with self.subTest(path=name):
                    self.assertFalse(
                        (PACKAGE_DIR / name).exists(),
                        f"第 12 节说它还没有，但文件已经在了：{name}（{raw[:60]}）"
                        f"——把那一行改成已有",
                    )


if __name__ == "__main__":
    unittest.main()
