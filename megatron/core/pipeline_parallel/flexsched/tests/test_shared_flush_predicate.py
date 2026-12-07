# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""把守决策表 4.7：**检查器和运行时调的是同一个 flush 判据函数**。

三条互补的测试：

1. `test_checker_holds_the_very_same_function_object`：检查器模块里拿到的
   `should_flush` 和 `flexsched.comm_flush.should_flush` 是**同一个对象**（同一个
   `id`）。
2. `test_checker_actually_calls_it`：把 `flexsched.comm_flush.should_flush` 换成一个
   会记账的包装，再跑一遍 `validate_comm`，断言它真的被调到了，而且参数是通信节点。
   这一条保证检查器不是"import 了但自己另算一套"。
3. `test_the_predicate_is_defined_exactly_once_in_the_package`：扫一遍本包的全部
   `.py`，断言 `def should_flush` 只有一处定义，而且凡是出现 `should_flush(` 的模块
   都是通过 `comm_flush` 拿的。**运行时（PR 6）落地后，这一条会同样挡住"运行时里又
   写了一份"** —— 那正是 zero-bubble 栽过的地方（决策表 4.7）。
"""

from __future__ import annotations

import pathlib
import re
import unittest

import plan_fixtures as fx
import flexsched
from flexsched import comm_flush
from flexsched.passes import comm_validate, run_passes, timing

PACKAGE_ROOT = pathlib.Path(flexsched.__file__).resolve().parent


class SharedFlushPredicateTest(unittest.TestCase):
    def test_checker_holds_the_very_same_function_object(self):
        self.assertIs(comm_validate.comm_flush, comm_flush)
        self.assertIs(comm_validate.comm_flush.should_flush, comm_flush.should_flush)
        self.assertEqual(
            id(comm_validate.comm_flush.should_flush), id(comm_flush.should_flush)
        )

    def test_the_timing_pass_holds_the_same_one_too(self):
        # add_time 也要按同一份判据切批（它要算每一批的提交时刻），所以同样只许
        # 通过 comm_flush 这个模块拿。
        self.assertIs(timing.comm_flush, comm_flush)
        self.assertIs(timing.comm_flush.collect_batch, comm_flush.collect_batch)
        self.assertIs(comm_validate.comm_flush.collect_batch, comm_flush.collect_batch)

    def test_both_passes_go_through_the_shared_batching(self):
        plan = fx.one_f_one_b_plan(2, 2)
        callers = []
        original = comm_flush.collect_batch

        def recording(nodes, start, forward_only):
            callers.append(forward_only)
            return original(nodes, start, forward_only)

        comm_flush.collect_batch = recording
        try:
            run_passes(plan, fx.config_for(plan))
        finally:
            comm_flush.collect_batch = original

        # add_time 和 validate_comm 各自切过批，而且两边都按 forward_only=False 切
        # —— 切得不一样，时间和死锁判定就会对不上（决策表 4.7）。
        self.assertGreaterEqual(len(callers), 2)
        self.assertEqual(set(callers), {False})

    def test_checker_actually_calls_it(self):
        plan = fx.one_f_one_b_plan(2, 2)
        calls = []
        original = comm_flush.should_flush

        def recording(node, next_node, next_compute, forward_only):
            calls.append((node, next_node, next_compute, forward_only))
            return original(node, next_node, next_compute, forward_only)

        comm_flush.should_flush = recording
        try:
            run_passes(plan, fx.config_for(plan))
        finally:
            comm_flush.should_flush = original

        self.assertGreater(len(calls), 0)
        for node, _, _, forward_only in calls:
            self.assertTrue(node.op.is_communication())
            self.assertIs(forward_only, False)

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
        # 切批和判据是同一件事，同样只许有一处定义。
        batchers = [
            path.relative_to(PACKAGE_ROOT).as_posix()
            for path in sorted(PACKAGE_ROOT.rglob("*.py"))
            if re.search(r"^\s*def collect_batch\b", path.read_text(encoding="utf-8"),
                         re.MULTILINE)
        ]
        self.assertEqual(batchers, ["comm_flush.py"])
        for name, source in users:
            if name in ("comm_flush.py", "tests/test_comm_flush.py"):
                continue
            self.assertIn(
                "comm_flush",
                source,
                f"{name} 调了 should_flush，但没有引用 comm_flush 模块",
            )


if __name__ == "__main__":
    unittest.main()
