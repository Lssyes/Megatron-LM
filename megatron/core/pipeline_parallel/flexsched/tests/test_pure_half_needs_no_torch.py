# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""运行时"大脑"那一半必须在**没有 torch** 的解释器里 import 得起来。

**这个文件存在的理由**：`program.py`、`buffers.py`、`dispatch.py`、`marks.py`、`p2p_order.py`
之所以是独立模块，就是为了"本机没有 torch 也能测调度决策"。那条性质原来只写在 docstring 里，
而**本机恰好没装 torch，所以哪怕哪天有人在里面 `import torch`，测试照样全绿**——
缺陷看不见的地方正是夹具停着的地方（决策表 3.10）。

这一卡要把 `marks.py` / `p2p_order.py` 里手抄的 `bool` 判据改成委派 `graph.is_usable_int`，
也就是让这两个纯模块**去 import 父包的一个模块**。那一步到底会不会把 torch 拖进来，
**不能靠推**，所以这里把它钉成测试。

**为什么开子进程**：同一个解释器里 `sys.modules` 有缓存，被别的测试先 import 过之后再 import
就是空操作，**于是检查变成空转而且是绿的**。子进程里一切从头开始，拦截器才真的拦得到。
只用标准库（`subprocess` + `sys.executable`），不引新依赖。
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import textwrap
import unittest

#: 纯 Python 那一半：这些模块都不许（直接或间接）把 torch 拉进来。
PURE_MODULES = (
    "flexsched",
    "flexsched.graph",
    "flexsched.plan_io",
    "flexsched.expander",
    "flexsched.registry",
    "flexsched.options",
    "flexsched.runtime.program",
    "flexsched.runtime.buffers",
    "flexsched.runtime.dispatch",
    "flexsched.runtime.marks",
    "flexsched.runtime.p2p_order",
)

#: 薄层那一半：**要** torch，所以在拦截器下 import 它应当失败。用它证明拦截器真的在工作。
TORCH_FACING_MODULE = "flexsched.runtime.executor"

_BLOCKER = """
import sys

class Blocker:
    def find_module(self, name, path=None):
        return self.find_spec(name, path)

    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("BLOCKED " + name)
        return None

sys.meta_path.insert(0, Blocker())
sys.path.insert(0, {root!r})
"""


def run_under_torch_blocker(body: str):
    """在一个把 torch 变成不可 import 的新解释器里跑 `body`。"""
    root = str(pathlib.Path(__file__).resolve().parents[2])
    program = _BLOCKER.format(root=root) + textwrap.dedent(body)
    return subprocess.run(
        [sys.executable, "-I", "-c", program],
        capture_output=True,
        text=True,
        timeout=120,
    )


class TheBlockerActuallyBlocksTest(unittest.TestCase):
    """**先证拦截器不是摆设。** 这一条不过，下面那些就全是空转。"""

    def test_importing_torch_fails_under_the_blocker(self) -> None:
        done = run_under_torch_blocker("import torch\n")
        self.assertNotEqual(done.returncode, 0, "拦截器没拦住 torch，下面的断言就都不算数")
        self.assertIn("BLOCKED torch", done.stderr)

    def test_the_torch_facing_half_does_need_torch(self) -> None:
        """薄层在拦截器下必须失败——否则说明 `PURE_MODULES` 那张表分错了边。"""
        done = run_under_torch_blocker(f"import {TORCH_FACING_MODULE}\n")
        self.assertNotEqual(
            done.returncode,
            0,
            f"{TORCH_FACING_MODULE} 居然不需要 torch？那它不该算薄层",
        )


class ThePureHalfImportsWithoutTorchTest(unittest.TestCase):
    def test_each_module_imports(self) -> None:
        for name in PURE_MODULES:
            with self.subTest(module=name):
                done = run_under_torch_blocker(f"import {name}\n")
                self.assertEqual(
                    done.returncode,
                    0,
                    f"{name} 在没有 torch 的解释器里 import 失败：\n{done.stderr}",
                )

    def test_all_of_them_together_leave_torch_out_of_sys_modules(self) -> None:
        """逐个过了还不够：合起来 import 之后 `sys.modules` 里也不许有 torch。"""
        body = "\n".join(f"import {name}" for name in PURE_MODULES)
        body += textwrap.dedent(
            """

            import sys
            leaked = [name for name in sys.modules if name.split(".")[0] == "torch"]
            if leaked:
                raise SystemExit("torch leaked into sys.modules: " + repr(leaked))
            """
        )
        done = run_under_torch_blocker(body)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_the_shared_predicate_is_reachable_from_the_pure_side(self) -> None:
        """`graph.is_usable_int` 必须在没有 torch 的世界里用得上。

        **这就是 `marks` / `p2p_order` 能委派给它的前提**：它们是纯模块，而
        `from ..graph import is_usable_int` 会先执行 `flexsched/__init__.py`。那个 `__init__`
        只 import `expander` / `graph` / `options` / `plan_io` / `registry` / `schedulers`，
        全是纯 Python；而 `runtime/__init__.py` **故意不 import `executor`**。
        """
        done = run_under_torch_blocker(
            """
            from flexsched.graph import is_usable_int
            assert is_usable_int(3) is True
            assert is_usable_int(True) is False
            assert is_usable_int(False) is False
            assert is_usable_int("3") is False
            """
        )
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
