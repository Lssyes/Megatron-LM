# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""传输层一个进程只建一次：那个"还能不能重用"的判据。

**这个文件存在的理由**：`_build_transport` 原来每个 iteration 新建一个实例，于是
`transport.bootstrap()` 每步都真跑一次一元素的**阻塞往返**。在加了时延的那条链路上那是每个
iteration 约 23 ms 的常数，而且 δ=2 和 δ=3 两边都加——分子不变、分母变大，**12.7 第 4 条
第 ③ 款不会报警**（稀释系数 0.70 落在 `[1/2, 2]` 里）。那是一个会静默通过全部检查的系统性
低估，所以改成了按身份缓存。

改完之后风险换了个方向：**缓存判错了会拿一个绑在销毁了的进程组上的传输层去收发，症状是
挂住**——和我们花了两卡消灭的那种死锁长得一模一样。判据里那个 `is` 因此是载重的，要钉住。

`executor.py` 本机 import 不了（要 torch），所以这里按 `ast` 读它的结构，和 `test_marks.py`
里那几条同一个路子。
"""

from __future__ import annotations

import ast
import pathlib
import unittest

from flexsched.runtime import marks


def executor_source() -> str:
    return (
        pathlib.Path(marks.__file__).resolve().parent / "executor.py"
    ).read_text(encoding="utf-8")


def can_reuse_function() -> ast.FunctionDef:
    for node in ast.walk(ast.parse(executor_source())):
        if isinstance(node, ast.FunctionDef) and node.name == "_can_reuse":
            return node
    raise AssertionError("executor.py 里找不到 _can_reuse")


class ReuseJudgementTest(unittest.TestCase):
    """重用判据的形状。"""

    def setUp(self) -> None:
        self.func = can_reuse_function()
        self.body = ast.unparse(self.func)

    def test_the_process_group_is_compared_by_identity(self) -> None:
        """**进程组必须用 `is` 比，不许用 `==`。**

        销毁再按同样拓扑重建出来的组，**必须算"不一样"**：里面的 NCCL communicator 已经是
        另一个了。而 `ProcessGroup` 有没有定义 `__eq__` 我们没有证据（本机没 torch），
        所以 `==` 可能按拓扑比——那正好是要拒绝的那种。`is` 两种情况下都对。
        """
        compares = [
            (ast.unparse(node), node.ops[0])
            for node in ast.walk(self.func)
            if isinstance(node, ast.Compare) and len(node.ops) == 1
        ]
        on_the_group = [
            (text, op) for text, op in compares if "pp_group" in text
        ]
        self.assertEqual(len(on_the_group), 1, on_the_group)
        text, op = on_the_group[0]
        self.assertIsInstance(op, ast.Is, f"进程组必须用 `is` 比，实测 {text!r}")
        # 别处也不许出现把它降级成相等比的写法。
        self.assertNotIn("pp_group ==", self.body)
        self.assertNotIn("== pp_group", self.body)

    def test_a_missing_key_is_not_reusable(self) -> None:
        """第一次调用时 key 是 `None`，必须判成不能重用（否则会去索引 `None`）。"""
        self.assertIn("if key is None", self.body)
        self.assertIn("return False", self.body)

    def test_the_other_four_inputs_are_all_in_the_judgement(self) -> None:
        """`prev_rank` / `next_rank` / `dtype` / `device` 少一个，就会重用一个配错的实例。

        `device` 尤其容易漏：`P2PTransport` 在构造时就把设备存下来了，`post_recv` 按它分配
        缓冲区。
        """
        for name in ("prev_rank", "next_rank", "dtype", "device"):
            with self.subTest(name=name):
                self.assertIn(name, self.body)
        self.assertEqual(
            [argument.arg for argument in self.func.args.args],
            ["key", "pp_group", "prev_rank", "next_rank", "dtype", "device"],
        )


class CacheWiringTest(unittest.TestCase):
    """缓存怎么接进 `_build_transport` 的。"""

    def setUp(self) -> None:
        self.source = executor_source()

    def test_the_cache_is_consulted_before_constructing(self) -> None:
        self.assertLess(
            self.source.index("_can_reuse(_TRANSPORT_CACHE["),
            self.source.index("transport = P2PTransport("),
        )

    def test_the_key_is_written_with_the_same_five_things_it_is_checked_with(self) -> None:
        """写进去的 key 和判据读的必须是同一个五元组，顺序一致——错位了判据就永远为假。"""
        self.assertIn(
            '_TRANSPORT_CACHE["key"] = (pp_group, prev_rank, next_rank, dtype, device)',
            self.source,
        )

    def test_bootstrap_is_still_called_on_every_pass(self) -> None:
        """**调用点不动**：热身一次的事由"同一个实例"来实现，不是靠少调一次。

        改成"条件调用 bootstrap"会把一个 rank 跳过热身的可能性引回来，而那正是 12.5 第 2 笔账
        要消灭的东西。
        """
        tree = ast.parse(self.source)
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "transport.bootstrap"
        ]
        self.assertEqual(len(calls), 1, "热身应当恰好被无条件调一次")
        # 那一句不许被包在 `if` 里：按 `ast` 查它所有的祖先节点。
        guarded = {
            id(statement)
            for node in ast.walk(tree)
            if isinstance(node, (ast.If, ast.Try))
            for statement in ast.walk(node)
            if isinstance(statement, ast.Call)
            and ast.unparse(statement.func) == "transport.bootstrap"
        }
        self.assertEqual(guarded, set(), "transport.bootstrap() 不许被条件包起来")

    def test_the_transport_module_itself_was_not_touched(self) -> None:
        """收发语义不许动：热身的"只做一次"是 `transport.py` 里本来就有的早退。"""
        transport = (
            pathlib.Path(marks.__file__).resolve().parent / "transport.py"
        ).read_text(encoding="utf-8")
        self.assertIn("if self._bootstrapped:", transport)
        self.assertIn("return", transport)
        # 缓存逻辑**不在**传输层里：它只认自己那一个实例。
        self.assertNotIn("_TRANSPORT_CACHE", transport)


if __name__ == "__main__":
    unittest.main()
