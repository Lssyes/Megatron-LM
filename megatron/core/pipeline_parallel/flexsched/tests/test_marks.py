# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""NVTX range：名字的格式、名字在哪里算出来、以及我们调的是谁的 push/pop。

**这个文件存在的理由**，三条：

1. **名字的格式是载重的**（3.17）。监工的轨迹解析器按 `marks.range_name` 产出的格式写，所以
   格式必须有断言钉着，**不能只写在 docstring 里**——docstring 改了没人会发现，解析器只会悄悄
   少认一半 range，然后那张叠图看着像对的。
2. **名字必须在构建动作串时就算好**，执行路上只读字段、不做字符串格式化。这一条在
   `build_stage_program` 上直接测得到（纯 Python）。
3. **我们调的必须是上游那两个 helper**（`megatron.core.utils.nvtx_range_push` /
   `nvtx_range_pop`），**不是 `torch.cuda.nvtx`**。这一条值得钉住：直接调 torch 就绕开了上游
   的 `_nvtx_enabled`，于是本包多出第二个开关——用户设了一个忘了另一个，而两种症状都长得像
   "profile 失败了"。`executor.py` 本机 import 不了（要 torch），所以这一条**按 `ast` 读它的
   结构**来查，而不是 import 它。
"""

from __future__ import annotations

import ast
import pathlib
import re
import tokenize
import unittest

from flexsched.runtime import marks
from flexsched.runtime.program import ActionKind, build_stage_program


def real_plan(num_stages: int, num_microbatches: int):
    """走**真实的 pass**产出一份带收发节点的 1F1B 计划（不是本地夹具）。"""
    from flexsched import GraphConfig, build_options, build_plan
    from flexsched.passes import run_passes

    config = GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=(1.0,) * num_stages,
        cost_b=(2.0,) * num_stages,
        cost_comm=(0.5,) * (num_stages - 1),
        num_layer_groups=num_stages,
    )
    launch = [min(num_stages - stage, num_microbatches) for stage in range(num_stages)]
    return run_passes(
        build_plan("manual_launch", config, build_options("manual_launch", {"launch": launch})),
        config,
    )


def executor_source() -> str:
    return (
        pathlib.Path(marks.__file__).resolve().parent / "executor.py"
    ).read_text(encoding="utf-8")


class RangeNameFormatTest(unittest.TestCase):
    """**这组断言就是契约本身。** 改了它们就是改了解析器的输入格式。"""

    def test_the_ten_names_verbatim(self) -> None:
        """十个 op 各产出什么，逐字钉住。"""
        self.assertEqual(marks.range_name(marks.F, 0, 3), "F/s0/mb3")
        self.assertEqual(marks.range_name(marks.BW, 0, 3), "BW/s0/mb3")
        self.assertEqual(
            marks.range_name(marks.POST_SEND_ACT, 1, 0), "POST_SEND_ACT/s1/mb0"
        )
        self.assertEqual(
            marks.range_name(marks.POST_SEND_GRAD, 1, 0), "POST_SEND_GRAD/s1/mb0"
        )
        self.assertEqual(
            marks.range_name(marks.POST_RECV_ACT, 2, 7), "POST_RECV_ACT/s2/mb7"
        )
        self.assertEqual(
            marks.range_name(marks.POST_RECV_GRAD, 2, 7), "POST_RECV_GRAD/s2/mb7"
        )
        self.assertEqual(
            marks.range_name(marks.WAIT_RECV_ACT, 1, 13), "WAIT_RECV_ACT/s1/mb13"
        )
        self.assertEqual(
            marks.range_name(marks.WAIT_RECV_GRAD, 1, 13), "WAIT_RECV_GRAD/s1/mb13"
        )
        self.assertEqual(
            marks.range_name(marks.WAIT_SEND_ACT, 3, 2), "WAIT_SEND_ACT/s3/mb2"
        )
        self.assertEqual(
            marks.range_name(marks.WAIT_SEND_GRAD, 3, 2), "WAIT_SEND_GRAD/s3/mb2"
        )

    def test_every_op_parses_back_the_way_the_parser_will_do_it(self) -> None:
        """解析器要做的就是 `split("/")` 加两次 `int()`——每个 op 都走一遍。"""
        for op in marks.RANGE_OPS:
            for stage, mb in ((0, 0), (1, 13), (7, 128)):
                with self.subTest(op=op, stage=stage, mb=mb):
                    name = marks.range_name(op, stage, mb)
                    pieces = name.split("/")
                    self.assertEqual(len(pieces), 3, f"必须恰好三段：{name!r}")
                    got_op, got_stage, got_mb = pieces
                    self.assertEqual(got_op, op)
                    self.assertTrue(got_stage.startswith("s"), name)
                    self.assertTrue(got_mb.startswith("mb"), name)
                    self.assertEqual(int(got_stage[1:]), stage)
                    self.assertEqual(int(got_mb[2:]), mb)

    def test_names_are_machine_parsable_ascii(self) -> None:
        """没有中文、没有空格、全 ASCII——卡 008 的硬要求。"""
        for op in marks.RANGE_OPS:
            with self.subTest(op=op):
                name = marks.range_name(op, 0, 0)
                self.assertTrue(name.isascii(), name)
                self.assertNotIn(" ", name)
                self.assertNotIn("\t", name)
                # op 段只许大写字母和下划线：解析器可以拿它当 key 直接查表。
                self.assertRegex(op, r"^[A-Z_]+$")

    def test_no_leading_zeros(self) -> None:
        """`s0` / `mb0` 而不是 `s00`：解析器用 `int()`，但人也会 grep。"""
        self.assertEqual(marks.range_name(marks.F, 0, 0), "F/s0/mb0")
        self.assertEqual(marks.range_name(marks.F, 10, 100), "F/s10/mb100")

    def test_the_ten_ops_are_the_whole_set(self) -> None:
        """`RANGE_OPS` 必须正好是那十个、互不相同——解析器按这张表建查找表。"""
        self.assertEqual(len(marks.RANGE_OPS), 10)
        self.assertEqual(len(set(marks.RANGE_OPS)), 10)
        self.assertEqual(
            set(marks.RANGE_OPS),
            {
                "F",
                "BW",
                "POST_SEND_ACT",
                "POST_SEND_GRAD",
                "POST_RECV_ACT",
                "POST_RECV_GRAD",
                "WAIT_RECV_ACT",
                "WAIT_RECV_GRAD",
                "WAIT_SEND_ACT",
                "WAIT_SEND_GRAD",
            },
        )

    def test_the_cards_four_prefixes_survive_the_disambiguation(self) -> None:
        """加了 `_ACT` / `_GRAD` 之后，卡 008 那四个前缀仍然前缀匹配得上。

        监工的解析器可以写 `name.startswith("WAIT_RECV")`，不必知道我们把二义性拆开了。
        """
        for prefix in ("WAIT_RECV", "WAIT_SEND", "POST_SEND", "POST_RECV"):
            with self.subTest(prefix=prefix):
                hits = [op for op in marks.RANGE_OPS if op.startswith(prefix)]
                self.assertEqual(len(hits), 2, hits)

    def test_does_not_collide_with_upstream_range_names(self) -> None:
        """上游不给 `msg` 时用点分函数路径，不含 `/`；按 `"/" in name` 能把我们的挑出来。"""
        for op in marks.RANGE_OPS:
            with self.subTest(op=op):
                self.assertIn("/", marks.range_name(op, 0, 0))


class RangeNameRefusesBadInputTest(unittest.TestCase):
    """坏输入当场报错，而不是产出一个解析器读不出来的名字。"""

    def test_unknown_op(self) -> None:
        with self.assertRaises(ValueError) as caught:
            marks.range_name("FORWARD", 0, 0)
        self.assertIn("FORWARD", str(caught.exception))

    def test_non_int_stage_or_mb(self) -> None:
        for stage, mb in ((None, 0), ("0", 0), (0.0, 0), (0, None), (0, "3"), (0, 1.5)):
            with self.subTest(stage=stage, mb=mb):
                with self.assertRaises(TypeError):
                    marks.range_name(marks.F, stage, mb)

    def test_bool_is_not_an_int_here(self) -> None:
        """`isinstance(True, int)` 为真，不单独挡的话 `True` 会变成一个**看着对**的名字。

        不挡的话 `range_name(F, True, 0)` 产出 `'F/s1/mb0'`——解析器会把它当 stage 1，而
        调用方的意思根本不是 1。
        """
        for stage, mb in ((True, 0), (False, 0), (0, True)):
            with self.subTest(stage=stage, mb=mb):
                with self.assertRaises(TypeError):
                    marks.range_name(marks.F, stage, mb)

    def test_negative(self) -> None:
        for stage, mb in ((-1, 0), (0, -1)):
            with self.subTest(stage=stage, mb=mb):
                with self.assertRaises(ValueError):
                    marks.range_name(marks.F, stage, mb)


class PinnedRangeNameTest(unittest.TestCase):
    """名字池：`build_stage_program` 每个 iteration 都跑，所以 formatting 只许做一轮。"""

    def test_same_key_returns_the_same_object(self) -> None:
        """不是"相等的两个字符串"，而是**同一个对象**。"""
        first = marks.pinned_range_name(marks.F, 0, 5)
        second = marks.pinned_range_name(marks.F, 0, 5)
        self.assertIs(first, second)

    def test_agrees_with_the_pure_function(self) -> None:
        for op in marks.RANGE_OPS:
            with self.subTest(op=op):
                self.assertEqual(
                    marks.pinned_range_name(op, 2, 9), marks.range_name(op, 2, 9)
                )

    def test_bad_input_still_raises(self) -> None:
        """池子不能变成绕过校验的后门。"""
        with self.assertRaises(ValueError):
            marks.pinned_range_name("nope", 0, 0)


class NamesAreComputedWhenTheProgramIsBuiltTest(unittest.TestCase):
    """**"执行路上不做字符串格式化"那条要求的正面断言**：名字已经在动作上了。"""

    def test_every_action_carries_the_right_names(self) -> None:
        """三段四微批，逐条动作对名字——中段那个 stage 十种情形全有。"""
        plan = real_plan(num_stages=3, num_microbatches=4)
        program = build_stage_program(plan, 1)
        expected = {
            ActionKind.RECV_FORWARD: (marks.POST_RECV_ACT, None),
            ActionKind.SEND_FORWARD: (marks.POST_SEND_ACT, None),
            ActionKind.RECV_BACKWARD: (marks.POST_RECV_GRAD, None),
            ActionKind.SEND_BACKWARD: (marks.POST_SEND_GRAD, None),
            ActionKind.FORWARD: (marks.F, marks.WAIT_RECV_ACT),
            ActionKind.BACKWARD: (marks.BW, marks.WAIT_RECV_GRAD),
            ActionKind.DEALLOCATE: (None, marks.WAIT_SEND_ACT),
            ActionKind.ENABLE_GRAD_SYNC: (None, None),
        }
        seen = set()
        for action in program.actions:
            work_op, wait_op = expected[action.kind]
            with self.subTest(kind=action.kind.name, mb=action.mb):
                for op, got in ((work_op, action.nvtx_work_name), (wait_op, action.nvtx_wait_name)):
                    if op is None:
                        self.assertIsNone(got)
                    else:
                        self.assertEqual(got, marks.range_name(op, 1, action.mb))
                        seen.add(op)
        # 中段那个 stage 该用到的九个 op（第十个 WAIT_SEND_GRAD 在收尾那一圈，不在动作串里）
        self.assertEqual(len(seen), 9, sorted(seen))
        self.assertNotIn(marks.WAIT_SEND_GRAD, seen)

    def test_the_first_stage_has_no_wait_recv_act(self) -> None:
        """首段不收激活，所以它的 `FORWARD` 没有等待名字——填了却没人打是个陷阱。"""
        program = build_stage_program(real_plan(3, 4), 0)
        forwards = [a for a in program.actions if a.kind is ActionKind.FORWARD]
        self.assertTrue(forwards)
        for action in forwards:
            self.assertIsNone(action.nvtx_wait_name)
            self.assertEqual(action.nvtx_work_name, marks.range_name(marks.F, 0, action.mb))

    def test_the_last_stage_has_no_wait_recv_grad_and_no_wait_send_act(self) -> None:
        """末段不收梯度、也不发激活。"""
        program = build_stage_program(real_plan(3, 4), 2)
        for action in program.actions:
            if action.kind is ActionKind.BACKWARD:
                self.assertIsNone(action.nvtx_wait_name)
                self.assertEqual(
                    action.nvtx_work_name, marks.range_name(marks.BW, 2, action.mb)
                )
            if action.kind is ActionKind.DEALLOCATE:
                self.assertIsNone(action.nvtx_wait_name)

    def test_wait_and_work_are_two_different_names(self) -> None:
        """卡 008 的重点：`WAIT_RECV_*` 没有折进计算 range——两个名字是分开的两个。"""
        program = build_stage_program(real_plan(3, 4), 1)
        for action in program.actions:
            if action.kind in (ActionKind.FORWARD, ActionKind.BACKWARD):
                with self.subTest(kind=action.kind.name, mb=action.mb):
                    self.assertIsNotNone(action.nvtx_wait_name)
                    self.assertIsNotNone(action.nvtx_work_name)
                    self.assertNotEqual(action.nvtx_wait_name, action.nvtx_work_name)

    def test_the_names_are_the_pooled_objects(self) -> None:
        """构建时走的是名字池，所以**第二个 iteration 不再格式化**（同一个对象）。"""
        plan = real_plan(2, 3)
        first = build_stage_program(plan, 0)
        second = build_stage_program(plan, 0)
        for left, right in zip(first.actions, second.actions):
            with self.subTest(kind=left.kind.name, mb=left.mb):
                if left.nvtx_work_name is not None:
                    self.assertIs(left.nvtx_work_name, right.nvtx_work_name)
                if left.nvtx_wait_name is not None:
                    self.assertIs(left.nvtx_wait_name, right.nvtx_wait_name)

    def test_a_wait_name_exists_exactly_when_the_executor_will_ask_for_it(self) -> None:
        """**这一条守的是"profile 代码不许把真机跑崩"。**

        执行器三处等待各自有一个本来就在的门：`if program.receives_activations` /
        `if program.receives_gradients` / `if buffers.holds(SEND_ACT_HANDLE, mb)`。门开了而
        名字是 `None`，`_nvtx_range` 就会抛 `AssertionError`——**一个只在真机上出现、而且是
        标记代码自己造成的崩**。所以"名字在不在"必须和那三个门一一对应。

        反过来也要查：门关着却有名字，就是一个**没人打的 range**，解析器会一直等它。
        """
        for num_stages in (2, 3, 4):
            plan = real_plan(num_stages, num_stages + 2)
            for stage in range(num_stages):
                program = build_stage_program(plan, stage)
                gates = {
                    ActionKind.FORWARD: program.receives_activations,
                    ActionKind.BACKWARD: program.receives_gradients,
                    # `sends_activations` 和 `buffers.holds(...)` 等价：发激活的节点每个微批
                    # 一个（`_uniform_presence` 保证），而 `_check_send_precedes_deallocate`
                    # 保证那次 put 排在这次 take 之前。
                    ActionKind.DEALLOCATE: program.sends_activations,
                }
                for action in program.actions:
                    if action.kind not in gates:
                        continue
                    with self.subTest(S=num_stages, stage=stage, kind=action.kind.name):
                        self.assertEqual(
                            action.nvtx_wait_name is not None, gates[action.kind]
                        )

    def test_every_name_on_an_action_agrees_with_its_own_stage_and_mb(self) -> None:
        """名字里的 `s{}` / `mb{}` 必须和这条动作自己的 stage / 微批号一致。

        不一致的后果是**解析器把一段活 join 到别的微批上**，而那种错在图上长得像调度错了。
        """
        for num_stages in (2, 3, 4):
            plan = real_plan(num_stages, num_stages + 1)
            for stage in range(num_stages):
                program = build_stage_program(plan, stage)
                for action in program.actions:
                    for name in (action.nvtx_work_name, action.nvtx_wait_name):
                        if name is None:
                            continue
                        with self.subTest(stage=stage, kind=action.kind.name, name=name):
                            op, got_stage, got_mb = name.split("/")
                            self.assertIn(op, marks.RANGE_OPS)
                            self.assertEqual(int(got_stage[1:]), stage)
                            self.assertEqual(int(got_mb[2:]), action.mb)


class NoSynchronizationTest(unittest.TestCase):
    """卡 008 最要紧的那条约束：**不许引入任何同步**。"""

    def test_neither_module_ever_synchronizes(self) -> None:
        """一处同步都不许有——加一次就把非阻塞改造的效果整个抹掉，图会漂亮而且全错。"""
        for source in (
            pathlib.Path(marks.__file__).read_text(encoding="utf-8"),
            executor_source(),
        ):
            tree = ast.parse(source)
            calls = [
                ast.unparse(node.func)
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
            ]
            for call in calls:
                with self.subTest(call=call):
                    self.assertNotIn("synchronize", call)

    def test_marks_module_does_not_import_torch(self) -> None:
        """`marks.py` 必须留在纯 Python 那一半，否则名字这一半就本机测不了了。"""
        tree = ast.parse(pathlib.Path(marks.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("torch", alias.name)
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn("torch", node.module or "")


class ExecutorUsesTheUpstreamHelperTest(unittest.TestCase):
    """把 `executor.py` 当**结构**读（`ast`，不 import——它要 torch）。"""

    def setUp(self) -> None:
        self.source = executor_source()
        self.tree = ast.parse(self.source)

    def test_it_imports_the_two_upstream_helpers(self) -> None:
        imported = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and node.module == "megatron.core.utils":
                imported.update(alias.name for alias in node.names)
        self.assertIn("nvtx_range_push", imported)
        self.assertIn("nvtx_range_pop", imported)

    def test_it_never_calls_torch_cuda_nvtx_directly(self) -> None:
        """**这一条防的是以后有人"顺手"改回直接调 torch，从而绕开上游那个开关。**

        绕开的后果：本包多出第二个开关，用户设了一个忘了另一个——而忘了我们那个的症状是
        "图是空的"，忘了上游那个的症状是"根本没进 profile 窗口"，两种都长得像"profile 失败了"。
        """
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                self.assertNotIn("torch.cuda.nvtx", ast.unparse(node.func))

    def test_push_and_pop_get_the_same_msg(self) -> None:
        """两头传同一个 `msg`，这样上游 `nvtx_range_pop` 的一致性跟踪才起作用。"""
        pushes = [
            node
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "nvtx_range_push"
        ]
        pops = [
            node
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "nvtx_range_pop"
        ]
        self.assertEqual(len(pushes), 1, "push 只该有一处（那个上下文管理器里）")
        self.assertEqual(len(pops), 1, "pop 只该有一处")
        self.assertEqual(
            [(kw.arg, ast.unparse(kw.value)) for kw in pushes[0].keywords],
            [("msg", "name")],
        )
        self.assertEqual(
            [(kw.arg, ast.unparse(kw.value)) for kw in pops[0].keywords],
            [("msg", "name")],
        )


class WhatTheRangesWrapTest(unittest.TestCase):
    """每个 range 到底包住了什么——按 `ast` 查 `with _nvtx_range(...)` 的结构。"""

    def setUp(self) -> None:
        tree = ast.parse(executor_source())
        self.blocks = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.With):
                continue
            for item in node.items:
                expr = item.context_expr
                if (
                    isinstance(expr, ast.Call)
                    and isinstance(expr.func, ast.Name)
                    and expr.func.id == "_nvtx_range"
                ):
                    self.blocks.append(
                        (
                            ast.unparse(expr.args[0]),
                            tuple(ast.unparse(statement) for statement in node.body),
                        )
                    )

    def test_there_are_ten_marked_regions(self) -> None:
        """四个 post、两个计算、三个等待、一个收尾——少一个就是漏打了。"""
        self.assertEqual(len(self.blocks), 10, [arg for arg, _ in self.blocks])

    def test_the_names_all_come_from_the_action_or_the_pool(self) -> None:
        """**执行路上不许有字符串格式化**：range 的名字只能是读字段或查池子。"""
        for arg, _ in self.blocks:
            with self.subTest(arg=arg):
                self.assertIn(
                    arg,
                    {
                        "action.nvtx_work_name",
                        "action.nvtx_wait_name",
                        "marks.pinned_range_name(_TAIL_WAIT_OPS[slot], program.stage, mb)",
                    },
                )
                self.assertNotIn("f'", arg)
                self.assertNotIn(".format(", arg)
                self.assertNotIn("%", arg)

    def test_the_wait_ranges_wrap_nothing_but_the_wait(self) -> None:
        """**卡 008 的重点。** 等待的 range 里只有 `handle.wait()` 那一句，别无他物。

        折进消费者的计算 range 里，预测图里那条斜箭头的水平跨度就没有可对的东西了。
        """
        waits = [body for arg, body in self.blocks if arg == "action.nvtx_wait_name"]
        self.assertEqual(len(waits), 3, waits)  # FORWARD、BACKWARD、DEALLOCATE
        for body in waits:
            with self.subTest(body=body):
                self.assertEqual(len(body), 1, "等待的 range 里只许有一句")
                self.assertRegex(body[0], r"^\w+\.wait\(\)$")

    def test_the_compute_ranges_wrap_exactly_the_compute_call(self) -> None:
        """`F` 包住 `forward_step`、`BW` 包住 `backward_step`，各自只有那一句。"""
        for call in ("forward_step(", "backward_step("):
            with self.subTest(call=call):
                hits = [
                    body
                    for arg, body in self.blocks
                    if arg == "action.nvtx_work_name" and call in "".join(body)
                ]
                self.assertEqual(len(hits), 1, hits)
                self.assertEqual(len(hits[0]), 1, "计算的 range 里只许有那一次调用")

    def test_the_post_ranges_wrap_exactly_the_post_call(self) -> None:
        """`POST_*` 只包住 `isend` / `irecv` 那一次调用本身。

        ⚠️ 这句原来写"所以时长应当 ≈0"——那是错的（实测中位 ~116 µs，见
        `TheExpectedMagnitudesCarryProvenanceTest`）。本条断言的是 range **包住什么**，
        和它**多长**无关。
        """
        posts = [
            body
            for arg, body in self.blocks
            if arg == "action.nvtx_work_name" and "transport.post_" in "".join(body)
        ]
        self.assertEqual(len(posts), 4, posts)
        for body in posts:
            with self.subTest(body=body):
                self.assertEqual(len(body), 1)

    def test_no_range_nests_inside_another(self) -> None:
        """本包的 range 最多一层深——嵌套是读图的依据，不能自己先套起来。"""
        for arg, body in self.blocks:
            with self.subTest(arg=arg):
                self.assertNotIn("_nvtx_range", "".join(body))


class TailWaitTableTest(unittest.TestCase):
    """收尾那一圈不在动作串里，所以它的两个名字单独查一下。"""

    def test_both_tail_ops_are_wired(self) -> None:
        source = executor_source()
        self.assertIn("Slot.SEND_GRAD_HANDLE: marks.WAIT_SEND_GRAD", source)
        self.assertIn("Slot.SEND_ACT_HANDLE: marks.WAIT_SEND_ACT", source)

    def test_the_tenth_op_is_only_reachable_from_there(self) -> None:
        """`WAIT_SEND_GRAD` 不在动作上（发完梯度没有别的等待点），只在收尾那一圈。"""
        program = build_stage_program(real_plan(3, 4), 1)
        names = {a.nvtx_work_name for a in program.actions} | {
            a.nvtx_wait_name for a in program.actions
        }
        for name in names:
            if name is not None:
                self.assertFalse(name.startswith(marks.WAIT_SEND_GRAD), name)
        self.assertIn("marks.WAIT_SEND_GRAD", executor_source())


class TheExpectedMagnitudesCarryProvenanceTest(unittest.TestCase):
    """`marks` 那张表里的"预期时长"必须是**带出处的实测值**，不能是猜的量级。

    **为什么这是载重的**（3.17 窄版）：那一栏在告诉读图的人**该预期什么**。写错了，
    下一个人测出**正确**的值会以为自己测错了——那不是"少一条信息"，是**主动误报**
    （3.27a）。本仓库已经有过这个病例：那张表原来把 ``POST_*`` 写成"≈0，不为零才是出事了"，
    而实测单次 post 中位 ~116 µs。

    还有一个具体的坑要钉住：**同一提交上两跑的 POST 中位不同**——`-t nvtx,cuda,nccl` 那跑是
    135.75 µs，其中约 19.8 µs 是 API 跟踪自身的开销；只跟踪 nvtx 那跑是 115.98 µs
    （两跑同规模 S=2 m=4 δ=3、4 层，只差 trace 开关——那 19.8 µs 的归因就靠这一点）。
    **算模型要用 116，不是 136**，所以这里断言文档里把这件事说清了。
    """

    def setUp(self) -> None:
        self.source = pathlib.Path(marks.__file__).read_text(encoding="utf-8")

    def test_post_is_no_longer_described_as_about_zero(self) -> None:
        table = self.source.split("## 二、")[0]
        # 原来那一行以 "``SEND_ACT``          ≈0" 结尾；只查那个尾巴，不抄整行。
        self.assertNotIn("``SEND_ACT``          ≈0", table)
        for claim in ("115.98 µs", "~8.3 µs"):
            with self.subTest(claim=claim):
                self.assertIn(claim, table)

    def test_the_merged_median_carries_its_scale(self) -> None:
        """⚠️ **出处光有提交号不够，必须含规模。**

        这条口径是实测逼出来的：同一个提交、同一个 op（`RECV_GRAD`），S=2/m=4/δ=3 是
        121.6 µs，S=3/m=6 是 85.1 µs，**差 43%**。只写提交号的出处**看起来**完整，
        而它答不了"这个数是在什么形状上量的"。
        """
        table = self.source.split("## 二、")[0]
        for mark in ("S=2 / m=4 / δ=3", "规模"):
            with self.subTest(mark=mark):
                self.assertIn(mark, table)

    def test_the_per_op_spread_is_stated(self) -> None:
        """**这一行是那次细化真正的产出**：不是更准的数，是"给一个数"本身能错多少。"""
        table = self.source.split("## 二、")[0]
        self.assertIn("1.30–1.48×", table)
        self.assertIn("~25%", table)

    def test_no_single_per_op_number_is_handed_out_as_the_answer(self) -> None:
        """四跑的逐 op 表要在（它是证据），而"不写四个逐 op 数"的理由也要在。

        理由必须是**那个观察**（`RECV_GRAD` 换规模差 43%），不是一句"谨慎起见"。
        """
        table = self.source.split("## 二、")[0]
        self.assertIn("43%", table)
        self.assertIn("不写四个逐 op 数", table)
        for value in ("116.3", "137.1", "102.9", "82.8"):
            with self.subTest(value=value):
                self.assertIn(value, table)

    def test_the_four_run_subfact_is_not_overstated(self) -> None:
        """唯一经得起四跑的子事实要在，**而且那句更强的说法要被明确否掉**。

        "`RECV_ACT` 始终低于合并中位 15.7–24.7%"四跑成立；
        "`RECV_ACT` 是最便宜的那个 op"**四跑不成立**（δ=1 那跑 `RECV_GRAD` 102.9 更低）。
        两句话很像，所以文档里必须把后者写明是错的——否则下一个人会用那句强的。
        """
        table = self.source.split("## 二、")[0]
        self.assertIn("15.7–24.7%", table)
        self.assertIn("四跑不成立", table)
        self.assertIn("机制未量", table)

    def test_cross_run_absolute_comparison_carries_its_unexplained_part(self) -> None:
        """⚠️ **能摆出来的最严格的对照也不干净**：同 op、**同 stage**、trace 开关也相同
        （两跑都只 nvtx），跨跑仍差约 **14%**，而且**四个里三个在同一 stage 上都掉了 11–14%**
        ——stage 构成解释不了它。

        **没有这一行，下一个人会拿两跑的绝对值去算差，而那个差里有一部分不是他要的信号。**
        它同时是"该发布跑内跨度、不发布跨跑逐 op 数"的**定量**理由：跑内跨度是**跑内**
        统计量，**免疫**这个位移。机制未量（层数从 4 变 3，还是机器负载），所以不许替它编。
        """
        table = self.source.split("## 二、")[0]
        for mark in ("14%", "同 stage", "−14.3%", "11–14%", "免疫", "机制同样未量"):
            with self.subTest(mark=mark):
                self.assertIn(mark, table)

    def test_the_sliding_denominator_is_named_as_a_trap(self) -> None:
        """⚠️ **"相对该跑合并中位"这个取法本线上用过两次，两次都把人带偏。**

        **拿一个随配置变化的统计量去归一化，会制造不存在的方差**：合并中位四跑从 137.9 滑到
        110.0 µs，于是 ``SEND_ACT`` **绝对值只动 +3.1%**（114.46 → 118.03）却显示成
        −1.3% → +7.3%，看着像符号翻转，**翻的是分母**。两边都因此把这个 op 记成"不可复现"。

        所以这里断言那个陷阱**被点名**了，而不是只把结论换掉——换了结论不换取法，
        下一个人会再用一次。
        """
        table = self.source.split("## 二、")[0]
        for mark in ("137.9", "110.0", "+3.1%", "翻的是分母", "制造出不存在的方差"):
            with self.subTest(mark=mark):
                self.assertIn(mark, table)

    def test_provenance_also_names_the_trace_switch_and_the_layers(self) -> None:
        """⚠️ **光有规模不够**：那 14% 的位移连 trace 开关都控住了，所以口径里两样都要。

        层数也进了出处，因为它是那 14% 的**两个候选解释之一**（4 层 S=2 → 3 层 S=3）——
        出处不写层数，下一个人就答不了"这两跑差的到底是什么"。
        """
        table = self.source.split("## 二、")[0]
        for mark in ("trace 开关", "4 层", "层数"):
            with self.subTest(mark=mark):
                self.assertIn(mark, table)

    def test_the_measurements_name_their_source(self) -> None:
        for mark in ("卡 019", "2f3986d16", "只跟踪 nvtx"):
            with self.subTest(mark=mark):
                self.assertIn(mark, self.source)

    def test_the_trace_inflated_number_is_marked_as_such(self) -> None:
        """136 可以出现，但必须连着"别拿它算模型"一起出现。"""
        self.assertIn("135.75", self.source)
        self.assertIn("不要用 136", self.source)

    def test_unmeasured_splits_say_so(self) -> None:
        """没分别测过的拆分写"未测"，不写一个猜的量级。"""
        self.assertIn("未测", self.source)

    def test_the_model_bound_is_stated_with_both_uses_separated(self) -> None:
        """那个 0 的偏差界要在，而且"闸"和"绝对 makespan"两种用法要分开说。"""
        for claim in ("0.19", "1.05%", "1.6 pp", "12.6 pp"):
            with self.subTest(claim=claim):
                self.assertIn(claim, self.source)


class EveryCitationOfTheMeasuredPostCarriesScaleAndTraceFlagsTest(unittest.TestCase):
    """⚠️ **一个实测数的出处不是提交号，是"在什么形状、什么开关下量的"。**

    这条口径是两次实测逼出来的，不是风格偏好：同一个提交**换规模**，``POST_RECV_GRAD``
    差 **43%**；而**连同 op、同 stage、trace 开关都相同**，跨跑仍差约 **14%**。
    所以引用 ~116 那个数的地方（出处本身在 ``runtime/marks.py`` 第 1 节），要么自己带上
    **规模和 trace 开关**，要么**指向**带了的那一处。

    **为什么要机器扫**：上一轮这件事是手扫的，扫出五处只带提交号的引用；手扫下一次还得再来
    一遍，而且"**只查一种措辞的扫描仍然是窄扫描，哪怕它覆盖了每个文件**"（4.7d）——所以这里
    查的是**模式集**。

    **只读散文**（docstring、注释、markdown），用 `ast` + `tokenize` 取，不按行 grep：
    本类自己的正则字面量和下面那些断言串里就有 "115.98"，按行扫会命中自己。

    ⚠️ **匹配前先把空白压成一格、把注释符去掉**：`program.py` 那条引用的"只跟踪 nvtx"正好
    断在行尾（``只跟踪`` / ``# nvtx``），不压就看不见——**这正是上一轮咬过一次的那个形状**。

    ⚠️ **两个有意的放行，写明白免得被当成漏**：
    ① **指向出处算合格**——"详见 ``marks.py`` 第 1 节"本身就是一个完整的出处，比抄一遍好；
    ② **``marks.py`` 自己这一关扫不住**：它整个模块 docstring 是**一块**，而块里到处是指向
    第 1 节的内部引用，所以它永远被 ① 放行。第 1 节由上面那三条内容断言盯着
    （``test_the_merged_median_carries_its_scale`` /
    ``test_provenance_also_names_the_trace_switch_and_the_layers`` /
    ``test_the_measurements_name_their_source``），切片只取 "## 二、" 之前那一段。
    """

    CITATION = re.compile(r"115\.98|~116 µs|116 µs|用 116|116 那个数")
    FLAG = re.compile(r"只跟踪 nvtx|只 nvtx|nvtx,cuda,nccl|nvtx-only|-t nvtx")
    SCALE = re.compile(r"S=2|S=3|规模")
    POINTER = re.compile(r"第 1 节|第 1、6 节|TheExpectedMagnitudesCarryProvenance")

    @staticmethod
    def _prose_blocks(path: pathlib.Path) -> list[str]:
        """文件里的散文块。markdown 整篇按 ±3 行开窗，Python 只取 docstring 和注释块。"""
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".md":
            lines = text.splitlines()
            return [
                "\n".join(lines[max(0, i - 3): i + 4]) for i in range(len(lines))
            ]
        blocks: list[str] = []
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node)
                if doc:
                    blocks.append(doc)
        # 连续的注释行并成一块：program.py 那条引用就是跨行的注释。
        with path.open("rb") as handle:
            comments = [
                (token.start[0], token.string)
                for token in tokenize.tokenize(handle.readline)
                if token.type == tokenize.COMMENT
            ]
        run: list[str] = []
        last = None
        for line, body in comments:
            if last is not None and line != last + 1:
                blocks.append("\n".join(run))
                run = []
            run.append(body)
            last = line
        if run:
            blocks.append("\n".join(run))
        return blocks

    def test_no_citation_of_the_measured_post_stands_on_a_commit_id_alone(self) -> None:
        root = pathlib.Path(marks.__file__).resolve().parent.parent
        gaps: list[str] = []
        for path in sorted(root.rglob("*")):
            if path.suffix not in {".py", ".md"} or not path.is_file():
                continue
            for block in self._prose_blocks(path):
                probe = re.sub(r"\s+", " ", block.replace("#", " "))
                if not self.CITATION.search(probe):
                    continue
                if self.POINTER.search(probe):
                    continue
                if self.FLAG.search(probe) and self.SCALE.search(probe):
                    continue
                head = block.strip().splitlines()[0][:70]
                gaps.append(
                    "{}: flag={} scale={} :: {}".format(
                        path.relative_to(root),
                        bool(self.FLAG.search(probe)),
                        bool(self.SCALE.search(probe)),
                        head,
                    )
                )
        self.assertEqual([], gaps, "引用 ~116 却不带规模和 trace 开关、也不指向出处：\n" + "\n".join(gaps))

    def test_the_scan_has_teeth(self) -> None:
        """⚠️ **这条扫描自己要能红。** 上一个门有过"图案排除了表格行、而表格行正是动机"的洞（3.34）。

        所以这里把一块**带全出处**的散文剥掉规模、再剥掉开关，各自确认它会被判成缺口。
        """
        good = "单次 post 中位 115.98 µs（只跟踪 nvtx，规模 S=2 / m=4 / δ=3、4 层）"
        self.assertTrue(self.CITATION.search(good))
        self.assertTrue(self.FLAG.search(good) and self.SCALE.search(good))
        without_scale = "单次 post 中位 115.98 µs（只跟踪 nvtx，提交 2f3986d16）"
        self.assertFalse(self.SCALE.search(without_scale))
        without_flag = "单次 post 中位 115.98 µs（S=2 / m=4 / δ=3、4 层，提交 2f3986d16）"
        self.assertFalse(self.FLAG.search(without_flag))
        self.assertFalse(self.POINTER.search(without_flag))
        # 跨行断的出处压完空白要认得出来——不认，这个门就有一个和 4.7d 同形的盲点。
        wrapped = "提交 `2f3986d16`，只跟踪\n    # nvtx，**规模 S=2 / m=4 / δ=3**"
        self.assertFalse(self.FLAG.search(wrapped))
        self.assertTrue(self.FLAG.search(re.sub(r"\s+", " ", wrapped.replace("#", " "))))


if __name__ == "__main__":
    unittest.main()
