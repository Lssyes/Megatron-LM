# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""带注解的模块都要有 `from __future__ import annotations`。

**为什么是闸而不是清单**：接口文档第 10 节原来在这里放了一份**手写清单**（"`graph.py`、
`plan_io.py` 和全部测试都有这一行；`__init__.py` 和 `conftest.py` 没有注解所以没加"），
然后它过期了——实测带这一行的非测试模块是 77 个，而没有注解的文件是 4 个不是 2 个。
清单点名了两个文件，于是**往另外两个加注解的人正好不在那句话的射程里**，而那句话存在的理由
就是抓住那种人。

**这条性质为什么要紧**：没有那一行时，`int | None`、`tuple[float, ...]` 这类注解会在
**Python 3.9 上求值**，而本仓库要求 3.9 和 3.14 都能跑（接口文档第 10 节）。少了它，
在 3.9 上是 **import 时就 `TypeError`**——不是某条测试红，是整个模块用不了。

本机只有 3.9.6，所以**本机跑测试本身就能发现缺失**……只要那个模块被 import 到。
而只被真机用到的模块（`runtime/executor.py`、`runtime/transport.py`）**本机一行都执行不到**，
所以它们正是最需要这把扫帚的地方：靠 `ast` 看文本，不靠 import。
"""

from __future__ import annotations

import ast
import pathlib
import unittest

import flexsched

PACKAGE_DIR = pathlib.Path(flexsched.__file__).resolve().parent

FUTURE_LINE = "from __future__ import annotations"


def python_files():
    return sorted(PACKAGE_DIR.rglob("*.py"))


def has_annotations(tree: ast.AST) -> bool:
    """这个模块里有没有任何注解（变量、参数、返回值）。"""
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns is not None:
                return True
            args = node.args
            every = (
                list(args.args)
                + list(args.posonlyargs)
                + list(args.kwonlyargs)
                + [a for a in (args.vararg, args.kwarg) if a is not None]
            )
            if any(arg.annotation is not None for arg in every):
                return True
    return False


def imports_future_annotations(tree: ast.AST) -> bool:
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            if any(alias.name == "annotations" for alias in node.names):
                return True
    return False


class TheSweepIsNotVacuousTest(unittest.TestCase):
    """**先证扫到了东西。** 扫 0 个文件的循环是绿的（决策表 3.10）。"""

    def test_there_are_files(self) -> None:
        self.assertGreater(len(python_files()), 40, "扫出来的 .py 太少，路径对吗")

    def test_both_kinds_exist(self) -> None:
        """带注解的和不带注解的都得有人代表。

        **全都带注解的话，"不带注解的不需要那一行"这半句就从来没被执行过**，于是这条测试
        实际上退化成"所有文件都有那一行"——那是一条更紧的、而且会在一个合法的空
        `__init__.py` 上红掉的断言。
        """
        annotated = bare = 0
        for path in python_files():
            if has_annotations(ast.parse(path.read_text(encoding="utf-8"))):
                annotated += 1
            else:
                bare += 1
        self.assertGreater(annotated, 0)
        self.assertGreater(bare, 0, "一个不带注解的文件都没有？那这条测试少守了一半")


class EveryAnnotatedModuleHasTheLineTest(unittest.TestCase):
    def test_sweep(self) -> None:
        missing = []
        for path in python_files():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            if has_annotations(tree) and not imports_future_annotations(tree):
                missing.append(str(path.relative_to(PACKAGE_DIR)))
        self.assertEqual(
            missing,
            [],
            f"这些文件有注解但缺 `{FUTURE_LINE}`，在 Python 3.9 上 import 就会 TypeError："
            f"{missing}",
        )


if __name__ == "__main__":
    unittest.main()
