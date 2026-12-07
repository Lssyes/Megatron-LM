# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""注册位：上游分派处唯一要读的那个开关。

**这个文件存在的理由**：那三行上游钩子只有一个保险——`is_active()` 默认是 `False`。它今天
**靠构造**成立（模块级 `_ACTIVE = None`，全包只有入口脚本一个 `activate` 调用点，没有环境
变量或命令行参数能自动激活），但在这之前**没有任何测试钉住它**（`review` 的 P2-8，我自己
上一轮也报过同一条）。意外返回 `True` 会**悄悄替掉上游的调度选择**，而且对所有用户生效。

`dispatch.py` 是纯 Python，所以这件事本机完全测得到——没有理由不测。
"""

from __future__ import annotations

import unittest

from flexsched.graph import Node, OpType, Plan
from flexsched.runtime import dispatch


def make_plan(produced_by: str = "test") -> Plan:
    return Plan(
        num_stages=1,
        num_microbatches=1,
        num_layer_groups=1,
        produced_by=produced_by,
        stages=[[Node(op=OpType.F, stage=0, mb=0, layer_group=0)]],
    )


def fake_schedule(**kwargs) -> list:  # pragma: no cover - 只当个可比较的对象用
    return []


class DispatchTestCase(unittest.TestCase):
    """每条测试前后都把注册位清干净——它是模块级状态，泄漏会污染别的测试。"""

    def setUp(self) -> None:
        dispatch.deactivate()

    def tearDown(self) -> None:
        dispatch.deactivate()


class TestDefaultIsInactive(DispatchTestCase):
    def test_is_active_is_false_by_default(self) -> None:
        """**上游行为的唯一保险。** 没设过注册位时它必须是假。"""
        self.assertFalse(dispatch.is_active())

    def test_active_raises_instead_of_returning_something_empty(self) -> None:
        """没设过就抛，不返回 `None` 或空对象——否则调用方会拿到一个"看起来激活了"的东西。"""
        with self.assertRaises(RuntimeError) as caught:
            dispatch.active()
        self.assertIn("还没设", str(caught.exception))

    def test_active_schedule_also_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            dispatch.active_schedule()


class TestActivate(DispatchTestCase):
    def test_activate_then_read_back(self) -> None:
        plan = make_plan()
        dispatch.activate(plan, fake_schedule)
        self.assertTrue(dispatch.is_active())
        self.assertIs(dispatch.active().plan, plan)
        self.assertIs(dispatch.active_schedule(), fake_schedule)

    def test_activating_twice_raises_rather_than_overwriting(self) -> None:
        """两处都想设 = 入口脚本写错了，而"在跑哪份计划"不能含糊。"""
        dispatch.activate(make_plan("first"), fake_schedule)
        with self.assertRaises(RuntimeError) as caught:
            dispatch.activate(make_plan("second"), fake_schedule)
        message = str(caught.exception)
        self.assertIn("已经设过", message)
        self.assertIn("first", message, "报错要说出现在跑的是哪份计划")
        # 失败的那次不许把原来那份换掉
        self.assertEqual(dispatch.active().plan.produced_by, "first")

    def test_deactivate_restores_the_default(self) -> None:
        """清空之后上游分派必须回到它原来那条路。"""
        dispatch.activate(make_plan(), fake_schedule)
        dispatch.deactivate()
        self.assertFalse(dispatch.is_active())
        with self.assertRaises(RuntimeError):
            dispatch.active()

    def test_deactivate_is_idempotent(self) -> None:
        dispatch.deactivate()
        dispatch.deactivate()
        self.assertFalse(dispatch.is_active())

    def test_provenance_is_kept_for_diagnostics(self) -> None:
        dispatch.activate(make_plan(), fake_schedule, scheduler="1f1b", launch="4,1")
        self.assertEqual(
            dispatch.active().provenance, {"scheduler": "1f1b", "launch": "4,1"}
        )


class TestNothingActivatesItself(unittest.TestCase):
    def test_importing_the_whole_package_does_not_activate(self) -> None:
        """导入整个包（注册表 + 五个调度器）之后注册位必须仍然是空的。

        这是那三行钩子的爆炸半径：钩子会先 import `flexsched/__init__.py`，而它 import 了
        `expander` / `graph` / `options` / `plan_io` / `registry` 和五个 scheduler。
        """
        import flexsched  # noqa: F401

        self.assertFalse(dispatch.is_active())

    def test_the_slot_module_does_not_need_torch(self) -> None:
        """上游那三行用延迟 import 读它，所以它必须是纯 Python。"""
        import pathlib
        import sys

        self.assertNotIn("torch", sys.modules)
        source = pathlib.Path(dispatch.__file__).read_text(encoding="utf-8")
        for forbidden in ("import torch", "from torch"):
            self.assertNotIn(forbidden, source)

    def test_no_env_var_or_argument_can_activate_it(self) -> None:
        """没有任何环境变量或命令行参数能自动激活——只有入口脚本显式调 `activate`。

        `--flexsched-plan-file` 只是被**定义**了，没有任何代码读它去激活。
        """
        import pathlib

        package = pathlib.Path(dispatch.__file__).resolve().parent.parent
        callers = []
        for path in sorted(package.rglob("*.py")):
            if path.name == "dispatch.py" or "tests" in path.parts:
                continue
            if "activate(" in path.read_text(encoding="utf-8"):
                callers.append(path.relative_to(package).as_posix())
        # 判据是"**没有意料之外的调用方**"，不是"入口脚本必须存在"——后者会让这条测试
        # 依赖别的提交先落地（本系列里 examples/ 在后面一个提交才加），而它要守的从来是
        # "别处不许偷偷激活"。
        self.assertLessEqual(
            set(callers),
            {"examples/pretrain_gpt_flexsched.py"},
            f"除了入口脚本之外不该有别的地方调 activate，实测 {callers}",
        )


if __name__ == "__main__":
    unittest.main()
