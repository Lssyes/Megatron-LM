# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""运行时大脑：动作串的顺序，和从计划导出的那几个数。

**关于这里的测试夹具**：本文件自带一个按决策表 4.8 插收发节点的小夹具 `with_comm_nodes()`。
`impl-a` 的 pass 4 **已经在主干里**，所以 `TestAgainstTheRealPasses` 拿**真实 pass 输出**跑了
一遍，并断言两者产出的动作串逐条相同——夹具因此只是本地的便利，不是另一套口径。
"""

from __future__ import annotations

import unittest

from flexsched.expander import expand_launch_counts
from flexsched.graph import GraphConfig, Node, OpType, Plan
from flexsched.runtime.program import Action, ActionKind, build_stage_program


def make_config(num_stages: int, num_microbatches: int) -> GraphConfig:
    return GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=(1.0,) * num_stages,
        cost_b=(2.0,) * num_stages,
        cost_comm=(0.5,) * (num_stages - 1),
        num_layer_groups=num_stages,
    )


def one_f_one_b_plan(num_stages: int, num_microbatches: int) -> Plan:
    """只有计算节点的 1F1B 计划，直接走共用展开器。"""
    config = make_config(num_stages, num_microbatches)
    launch = tuple(
        min(num_stages - stage, num_microbatches) for stage in range(num_stages)
    )
    return expand_launch_counts(config, launch, f"1f1b(S={num_stages},m={num_microbatches})")


def with_comm_nodes(plan: Plan) -> Plan:
    """**测试夹具**：给一份只有计算节点的线性计划插上收发节点。

    照决策表 4.8：通信节点的 `layer_group` 取它在**本 stage** 上相邻的那个计算节点的。
    一对收发共享一个 `comm_pair_id`。

    位置：`RECV_ACT` 插在消费它的 `F` 之前，`SEND_ACT` 插在产出它的 `F` 之后；
    `RECV_GRAD` 插在消费它的 `BW` 之前，`SEND_GRAD` 插在产出它的 `BW` 之后。
    """
    pair_ids = {}

    def pair_id(kind: str, mb: int, low_stage: int) -> int:
        key = (kind, mb, low_stage)
        if key not in pair_ids:
            pair_ids[key] = len(pair_ids)
        return pair_ids[key]

    stages = []
    for stage, nodes in enumerate(plan.stages):
        out: list[Node] = []
        for node in nodes:
            if node.op is OpType.F:
                if stage > 0:
                    out.append(
                        Node(
                            op=OpType.RECV_ACT,
                            stage=stage,
                            mb=node.mb,
                            layer_group=node.layer_group,
                            comm_peer_stage=stage - 1,
                            comm_pair_id=pair_id("act", node.mb, stage - 1),
                        )
                    )
                out.append(node)
                if stage < plan.num_stages - 1:
                    out.append(
                        Node(
                            op=OpType.SEND_ACT,
                            stage=stage,
                            mb=node.mb,
                            layer_group=node.layer_group,
                            comm_peer_stage=stage + 1,
                            comm_pair_id=pair_id("act", node.mb, stage),
                        )
                    )
            elif node.op is OpType.BW:
                if stage < plan.num_stages - 1:
                    out.append(
                        Node(
                            op=OpType.RECV_GRAD,
                            stage=stage,
                            mb=node.mb,
                            layer_group=node.layer_group,
                            comm_peer_stage=stage + 1,
                            comm_pair_id=pair_id("grad", node.mb, stage),
                        )
                    )
                out.append(node)
                if stage > 0:
                    out.append(
                        Node(
                            op=OpType.SEND_GRAD,
                            stage=stage,
                            mb=node.mb,
                            layer_group=node.layer_group,
                            comm_peer_stage=stage - 1,
                            comm_pair_id=pair_id("grad", node.mb, stage - 1),
                        )
                    )
            else:
                out.append(node)
        stages.append(out)
    return Plan(
        num_stages=plan.num_stages,
        num_microbatches=plan.num_microbatches,
        num_layer_groups=plan.num_layer_groups,
        produced_by=plan.produced_by,
        stages=stages,
    )


def spell(program) -> str:
    """动作串写成一行，便于逐条核对。"""
    parts = []
    for action in program.actions:
        short = {
            ActionKind.RECV_FORWARD: "rF",
            ActionKind.SEND_FORWARD: "sF",
            ActionKind.RECV_BACKWARD: "rB",
            ActionKind.SEND_BACKWARD: "sB",
            ActionKind.FORWARD: "F",
            ActionKind.BACKWARD: "B",
            ActionKind.DEALLOCATE: "d",
            ActionKind.ENABLE_GRAD_SYNC: "GS",
        }[action.kind]
        parts.append(short if action.mb is None else f"{short}{action.mb}")
    return " ".join(parts)


class TestActionStream(unittest.TestCase):
    def test_two_stages_four_microbatches(self) -> None:
        """两段四微批，逐个动作写出来。这就是冒烟测试要跑的那个形状。"""
        plan = with_comm_nodes(one_f_one_b_plan(2, 4))
        first = build_stage_program(plan, 0)
        last = build_stage_program(plan, 1)

        # stage 0：计算节点是 F0 F1 BW0 F2 BW1 F3 BW2 BW3。
        # `d<k>` 紧挨在 `B<k>` 前面（12.2），所以 `sF0` 和 `d0` 之间隔着 F1/sF1/rB0 —— 那段
        # 就是非阻塞发送买到的重叠窗口。
        self.assertEqual(
            spell(first),
            "F0 sF0 F1 sF1 rB0 d0 B0 F2 sF2 rB1 d1 B1 F3 sF3 rB2 d2 B2 rB3 d3 GS B3",
        )
        # stage 1：没有 SEND_ACT，所以 deallocate 紧跟前向；没有 RECV_GRAD。
        self.assertEqual(
            spell(last),
            "rF0 F0 d0 B0 sB0 rF1 F1 d1 B1 sB1 rF2 F2 d2 B2 sB2 rF3 F3 d3 GS B3 sB3",
        )

    def test_grad_sync_is_enabled_once_right_before_the_last_backward(self) -> None:
        for num_stages, num_microbatches in ((1, 1), (2, 4), (3, 8), (4, 2), (8, 16)):
            plan = with_comm_nodes(one_f_one_b_plan(num_stages, num_microbatches))
            for stage in range(num_stages):
                with self.subTest(S=num_stages, m=num_microbatches, stage=stage):
                    program = build_stage_program(plan, stage)
                    kinds = [action.kind for action in program.actions]
                    self.assertEqual(kinds.count(ActionKind.ENABLE_GRAD_SYNC), 1)
                    position = kinds.index(ActionKind.ENABLE_GRAD_SYNC)
                    # 紧接着就是本 stage 的最后一个反向
                    self.assertEqual(kinds[position + 1], ActionKind.BACKWARD)
                    self.assertEqual(program.actions[position + 1].mb, program.last_backward_mb)
                    self.assertNotIn(ActionKind.BACKWARD, kinds[position + 2 :])

    def test_every_microbatch_is_forwarded_and_backwarded_once(self) -> None:
        for num_stages, num_microbatches in ((1, 3), (2, 4), (3, 8), (4, 2)):
            plan = with_comm_nodes(one_f_one_b_plan(num_stages, num_microbatches))
            for stage in range(num_stages):
                with self.subTest(S=num_stages, m=num_microbatches, stage=stage):
                    program = build_stage_program(plan, stage)
                    forwards = [a.mb for a in program.actions if a.kind is ActionKind.FORWARD]
                    backwards = [a.mb for a in program.actions if a.kind is ActionKind.BACKWARD]
                    self.assertEqual(sorted(forwards), list(range(num_microbatches)))
                    self.assertEqual(sorted(backwards), list(range(num_microbatches)))

    def test_deallocate_once_per_microbatch_and_before_its_backward(self) -> None:
        for num_stages, num_microbatches in ((1, 3), (2, 4), (3, 8), (4, 2)):
            plan = with_comm_nodes(one_f_one_b_plan(num_stages, num_microbatches))
            for stage in range(num_stages):
                with self.subTest(S=num_stages, m=num_microbatches, stage=stage):
                    program = build_stage_program(plan, stage)
                    seen: dict = {}
                    for index, action in enumerate(program.actions):
                        if action.kind is ActionKind.DEALLOCATE:
                            self.assertNotIn(action.mb, seen)
                            seen[action.mb] = index
                        elif action.kind is ActionKind.BACKWARD:
                            self.assertIn(action.mb, seen)
                            self.assertLess(seen[action.mb], index)
                    self.assertEqual(sorted(seen), list(range(num_microbatches)))

    def test_deallocate_sits_immediately_before_its_backward(self) -> None:
        """**P1-5 的防回归**：`DEALLOCATE` 必须紧挨在同微批 `BACKWARD` 的前面。

        为什么这一条值得单独钉：`DEALLOCATE` 那一步要等那次 isend 的 handle（12.2），
        所以**它的位置就是等待点的位置**。摆在发送的紧后面，重叠窗口就是 0——那等于一个
        带额外步骤的阻塞发送，整个非阻塞改造白做，而 12.7 第 4 条会把它读成"δ 没用"。
        真正的 deadline 是 `BACKWARD`（`custom_backward` 要那块张量已经被 deallocate）。
        """
        for num_stages, num_microbatches in ((2, 4), (3, 4), (3, 8)):
            plan = with_comm_nodes(one_f_one_b_plan(num_stages, num_microbatches))
            for stage in range(num_stages):
                actions = build_stage_program(plan, stage).actions
                for index, action in enumerate(actions):
                    if action.kind is not ActionKind.DEALLOCATE:
                        continue
                    with self.subTest(S=num_stages, m=num_microbatches, stage=stage,
                                      mb=action.mb):
                        after = [a for a in actions[index + 1:]
                                 if a.kind is not ActionKind.ENABLE_GRAD_SYNC]
                        self.assertTrue(after, "deallocate 之后必须还有反向")
                        self.assertIs(after[0].kind, ActionKind.BACKWARD)
                        self.assertEqual(after[0].mb, action.mb)

    def test_there_is_a_real_overlap_window_between_send_and_deallocate(self) -> None:
        """**P1-5 的另一半**：发送和它的 deallocate 之间必须真的隔着别的活。

        隔着的那些活就是重叠窗口——非阻塞发送能买到的东西全在这里。δ 越大窗口越宽，
        所以这一条也顺便证明"δ 确实换来了重叠"。
        """
        plan = with_comm_nodes(one_f_one_b_plan(3, 8))
        program = build_stage_program(plan, 1)
        actions = program.actions
        windows = []
        for index, action in enumerate(actions):
            if action.kind is not ActionKind.DEALLOCATE:
                continue
            sends = [position for position, earlier in enumerate(actions[:index])
                     if earlier.kind is ActionKind.SEND_FORWARD and earlier.mb == action.mb]
            self.assertEqual(len(sends), 1, f"mb {action.mb} 的发送不止一次或没有")
            windows.append(index - sends[0] - 1)
        self.assertTrue(windows, "这个 stage 应当既发激活又 deallocate")
        self.assertTrue(
            all(width > 0 for width in windows),
            f"每个微批的发送和 deallocate 之间都要有活可做，实测窗口宽度 {windows}",
        )

    def test_communication_actions_carry_the_peer(self) -> None:
        plan = with_comm_nodes(one_f_one_b_plan(3, 2))
        middle = build_stage_program(plan, 1)
        for action in middle.actions:
            if action.kind in (ActionKind.RECV_FORWARD, ActionKind.SEND_BACKWARD):
                self.assertEqual(action.peer_stage, 0)
            if action.kind in (ActionKind.SEND_FORWARD, ActionKind.RECV_BACKWARD):
                self.assertEqual(action.peer_stage, 2)
            if action.kind.name.startswith(("RECV", "SEND")):
                self.assertIsNotNone(action.comm_pair_id)

    def test_single_stage_has_no_communication(self) -> None:
        program = build_stage_program(one_f_one_b_plan(1, 3), 0)
        self.assertEqual(spell(program), "F0 d0 B0 F1 d1 B1 F2 d2 GS B2")
        self.assertFalse(program.receives_activations)
        self.assertFalse(program.sends_activations)
        self.assertFalse(program.receives_gradients)
        self.assertFalse(program.sends_gradients)


class TestDerivedNumbers(unittest.TestCase):
    def test_max_outstanding_backprops_equals_the_launch_count(self) -> None:
        """在飞峰值 = 该 stage 的启动数 = 上游的 num_warmup + 1。"""
        for num_stages, num_microbatches in ((1, 1), (1, 5), (2, 4), (3, 8), (4, 2), (8, 16)):
            launch = tuple(
                min(num_stages - stage, num_microbatches) for stage in range(num_stages)
            )
            plan = with_comm_nodes(one_f_one_b_plan(num_stages, num_microbatches))
            for stage in range(num_stages):
                with self.subTest(S=num_stages, m=num_microbatches, stage=stage):
                    program = build_stage_program(plan, stage)
                    self.assertEqual(program.max_outstanding_backprops, launch[stage])
                    upstream_warmup = min(num_stages - stage - 1, num_microbatches)
                    # m >= S 时和上游的 num_warmup + 1 相等（m < S 的差别见接口文档第 13 节）
                    if num_microbatches >= num_stages:
                        self.assertEqual(
                            program.max_outstanding_backprops, upstream_warmup + 1
                        )

    def test_first_forward_and_last_backward(self) -> None:
        plan = with_comm_nodes(one_f_one_b_plan(3, 8))
        for stage in range(3):
            program = build_stage_program(plan, stage)
            with self.subTest(stage=stage):
                self.assertEqual(program.first_forward_mb, 0)
                self.assertEqual(program.last_backward_mb, 7)

    def test_checkpoint_activations_microbatch_is_none_when_not_configured(self) -> None:
        program = build_stage_program(with_comm_nodes(one_f_one_b_plan(2, 4)), 0)
        self.assertIsNone(program.checkpoint_activations_microbatch(0, None))

    def test_checkpoint_activations_microbatch_matches_upstream(self) -> None:
        """照上游的式子逐个微批对一遍（上游 schedules.py:2411-2417）。"""
        num_stages, num_microbatches, partial = 4, 8, 1
        plan = with_comm_nodes(one_f_one_b_plan(num_stages, num_microbatches))
        for stage in range(num_stages):
            program = build_stage_program(plan, stage)
            window = program.max_outstanding_backprops
            for mb in range(num_microbatches):
                with self.subTest(stage=stage, mb=mb):
                    self.assertEqual(
                        program.checkpoint_activations_microbatch(mb, partial),
                        (mb % window) >= partial,
                    )

    def test_who_sends_and_receives(self) -> None:
        plan = with_comm_nodes(one_f_one_b_plan(3, 4))
        first, middle, last = (build_stage_program(plan, stage) for stage in range(3))

        self.assertFalse(first.receives_activations)
        self.assertTrue(first.sends_activations)
        self.assertTrue(first.receives_gradients)
        self.assertFalse(first.sends_gradients)

        self.assertTrue(all((middle.receives_activations, middle.sends_activations,
                             middle.receives_gradients, middle.sends_gradients)))

        self.assertTrue(last.receives_activations)
        self.assertFalse(last.sends_activations)
        self.assertFalse(last.receives_gradients)
        self.assertTrue(last.sends_gradients)


class TestRejects(unittest.TestCase):
    def test_stage_out_of_range(self) -> None:
        plan = one_f_one_b_plan(2, 2)
        for bad in (-1, 2, 9):
            with self.subTest(stage=bad):
                with self.assertRaises(ValueError) as caught:
                    build_stage_program(plan, bad)
                self.assertIn("越界", str(caught.exception))

    def test_node_with_the_wrong_stage(self) -> None:
        plan = one_f_one_b_plan(2, 2)
        plan.stages[0][0].stage = 1
        with self.assertRaises(ValueError) as caught:
            build_stage_program(plan, 0)
        self.assertIn("外层下标就是 stage", str(caught.exception))

    def test_communication_node_without_a_peer(self) -> None:
        plan = with_comm_nodes(one_f_one_b_plan(2, 2))
        for node in plan.stages[0]:
            if node.op is OpType.SEND_ACT:
                node.comm_peer_stage = None
                break
        with self.assertRaises(ValueError) as caught:
            build_stage_program(plan, 0)
        self.assertIn("comm_peer_stage", str(caught.exception))

    def test_communication_node_pointing_at_itself(self) -> None:
        plan = with_comm_nodes(one_f_one_b_plan(2, 2))
        for node in plan.stages[0]:
            if node.op is OpType.SEND_ACT:
                node.comm_peer_stage = 0
                break
        with self.assertRaises(ValueError) as caught:
            build_stage_program(plan, 0)
        self.assertIn("就是自己", str(caught.exception))

    def test_partial_communication_coverage(self) -> None:
        """有些微批有收发、有些没有：那会变成"某个微批静默少收一次"。"""
        plan = with_comm_nodes(one_f_one_b_plan(2, 4))
        plan.stages[1] = [node for node in plan.stages[1] if not (
            node.op is OpType.RECV_ACT and node.mb == 2
        )]
        with self.assertRaises(ValueError) as caught:
            build_stage_program(plan, 1)
        self.assertIn("要么每个微批一个，要么一个都没有", str(caught.exception))

    def test_stage_without_any_backward(self) -> None:
        plan = one_f_one_b_plan(2, 2)
        plan.stages[0] = [node for node in plan.stages[0] if node.op is not OpType.BW]
        with self.assertRaises(ValueError) as caught:
            build_stage_program(plan, 0)
        self.assertIn("没有前向或没有反向", str(caught.exception))

    def test_sending_after_deallocate_is_refused(self) -> None:
        """把 `SEND_ACT` 挪到 `BW` 之后：那会把一块已经被 deallocate 的张量发出去。

        `DEALLOCATE` 现在是在每个 `BW` 的紧前面生成的，所以"反向之前没 deallocate"已经不可能
        发生了（原来那条检查会变成永不触发）。仍然可能的是这一条，而它的后果是静默错数据。
        """
        plan = with_comm_nodes(one_f_one_b_plan(2, 2))
        nodes = plan.stages[0]
        sends = [node for node in nodes if node.op is OpType.SEND_ACT]
        nodes.remove(sends[0])
        nodes.append(sends[0])
        with self.assertRaises(ValueError) as caught:
            build_stage_program(plan, 0)
        self.assertIn("deallocate 之后才发激活", str(caught.exception))


class TestDeltaCoverage(unittest.TestCase):
    """**δ≥2 的计划也要进运行时大脑**（`review` 的 P2-6，决策表 3.10）。

    原来所有 `build_stage_program` 的夹具都走 `build_plan("1f1b", ...)`，那是 **δ=1**——
    而 δ≥3 恰恰是整个非阻塞改造存在的理由，也是 `delta3` 冒烟那一路要跑的。夹具坐在
    "缺陷不可能显形"的那个点上，所以这里按 12.7 的网格把 δ 扫开。
    """

    #: 12.7 验收第 1 条那张网格；m 取 `δ(S-1)+1`，刚好容得下最大的启动数。
    GRID = tuple((S, delta) for S in (2, 3, 4) for delta in (1, 2, 3, 4, 5, 8))

    def programs(self):
        from flexsched import build_options, build_plan
        from flexsched.passes import run_passes

        for num_stages, delta in self.GRID:
            num_microbatches = delta * (num_stages - 1) + 1
            config = make_config(num_stages, num_microbatches)
            launch = [1 + delta * (num_stages - 1 - r) for r in range(num_stages)]
            plan = run_passes(
                build_plan(
                    "manual_launch", config, build_options("manual_launch", {"launch": launch})
                ),
                config,
            )
            for stage in range(num_stages):
                yield num_stages, delta, num_microbatches, stage, build_stage_program(plan, stage)

    def test_the_whole_grid_builds(self) -> None:
        """δ 到 8 都能产出动作串——这是运行时一侧对 12.7 第 1 条的那一半。"""
        seen = 0
        for num_stages, delta, num_microbatches, stage, program in self.programs():
            with self.subTest(S=num_stages, delta=delta, stage=stage):
                self.assertEqual(len(program.actions) > 0, True)
                forwards = [a for a in program.actions if a.kind is ActionKind.FORWARD]
                self.assertEqual(len(forwards), num_microbatches)
            seen += 1
        self.assertEqual(seen, sum(S for S, _ in self.GRID))

    def test_depth_equals_the_declared_launch_count(self) -> None:
        """在飞深度要等于该段的启动数——δ 真的进到大脑里了，不是只过了 pass 链。"""
        for num_stages, delta, _m, stage, program in self.programs():
            expected = 1 + delta * (num_stages - 1 - stage)
            with self.subTest(S=num_stages, delta=delta, stage=stage):
                self.assertEqual(program.max_outstanding_backprops, expected)

    def test_the_overlap_window_grows_with_delta(self) -> None:
        """**δ 买到的就是这个**：首段在第一次等待之前能连发几个。

        δ=1 时发一个就得等，δ=3 时能连发 4 个。这一条把"非阻塞改造到底有没有效果"
        变成一个本机可测的数。
        """
        widths = {}
        for num_stages, delta, _m, stage, program in self.programs():
            if num_stages != 2 or stage != 0:
                continue
            kinds = [a.kind for a in program.actions]
            first_wait = kinds.index(ActionKind.DEALLOCATE)
            widths[delta] = sum(
                1 for kind in kinds[:first_wait] if kind is ActionKind.SEND_FORWARD
            )
        self.assertEqual(widths[1], 2, f"δ=1 的窗口应当最窄，实测 {widths}")
        for delta in (2, 3, 4, 5, 8):
            self.assertGreater(
                widths[delta], widths[1], f"δ={delta} 的窗口该比 δ=1 宽，实测 {widths}"
            )


class ForwardOrderTest(unittest.TestCase):
    """"这是第几个前向"从**位置**数，不从微批号猜。

    **为什么这组测试存在**：`checkpoint_activations_microbatch` 原来直接拿微批号当"第几个
    前向"，依据是"展开器保证每个 stage 的前向按微批号递增发"。手写计划这条路**绕开展开器**，
    而 `F1, F0, …` 这种计划整条 pass 链都放行（走手写计划那张卡时实测），于是那个依据在那条
    路上不成立——窗口按错的序号算，**而且不报错**。
    """

    def test_in_order_plans_are_unchanged(self) -> None:
        """展开器产出的计划里 `forward_order` 就是 `(0, 1, 2, ...)`，所以行为逐位不变。

        这一条钉的是"这次重构没改任何已有行为"：对按序的计划，新的
        `forward_index(mb) % peak` 和原来的 `mb % peak` 必须给出同一个答案。
        """
        for num_stages in (2, 3, 4):
            for num_microbatches in (num_stages, num_stages + 3):
                plan = with_comm_nodes(one_f_one_b_plan(num_stages, num_microbatches))
                for stage in range(num_stages):
                    program = build_stage_program(plan, stage)
                    with self.subTest(S=num_stages, m=num_microbatches, stage=stage):
                        self.assertEqual(
                            program.forward_order, tuple(range(num_microbatches))
                        )
                        for mb in range(num_microbatches):
                            self.assertEqual(program.forward_index(mb), mb)
                            for limit in (None, 0, 1, 2):
                                expected = (
                                    None
                                    if limit is None
                                    else mb % program.max_outstanding_backprops >= limit
                                )
                                self.assertEqual(
                                    program.checkpoint_activations_microbatch(mb, limit),
                                    expected,
                                )

    def test_an_out_of_order_plan_gets_the_right_ordinal(self) -> None:
        """手写计划把 stage 0 的前向写成 `F1, F0`：第 0 个前向是 mb 1，第 1 个是 mb 0。

        **按微批号算会给出相反的答案**，这一条就是在钉那个差别。
        """
        plan = one_f_one_b_plan(2, 2)
        nodes = plan.stages[0]
        forwards = [index for index, node in enumerate(nodes) if node.op is OpType.F]
        self.assertEqual(len(forwards), 2, "夹具假设 stage 0 有两个前向")
        nodes[forwards[0]], nodes[forwards[1]] = nodes[forwards[1]], nodes[forwards[0]]
        program = build_stage_program(with_comm_nodes(plan), 0)

        self.assertEqual(program.forward_order, (1, 0))
        self.assertEqual(program.forward_index(1), 0)
        self.assertEqual(program.forward_index(0), 1)

        peak = program.max_outstanding_backprops
        self.assertEqual(program.checkpoint_activations_microbatch(1, 1), 0 % peak >= 1)
        self.assertEqual(program.checkpoint_activations_microbatch(0, 1), 1 % peak >= 1)
        # 按微批号算会把这两个答案调个头——那正是修掉的那个 bug。
        self.assertNotEqual(
            program.checkpoint_activations_microbatch(1, 1),
            program.checkpoint_activations_microbatch(0, 1),
        )

    def test_the_switch_being_off_still_short_circuits(self) -> None:
        """没开部分重计算时仍然返回 `None`。这一条说明那个 bug 的**作用范围**。"""
        program = build_stage_program(with_comm_nodes(one_f_one_b_plan(2, 2)), 0)
        self.assertIsNone(program.checkpoint_activations_microbatch(0, None))

    def test_an_unknown_microbatch_is_refused(self) -> None:
        program = build_stage_program(with_comm_nodes(one_f_one_b_plan(2, 2)), 0)
        with self.assertRaises(ValueError) as caught:
            program.forward_index(99)
        self.assertIn("99", str(caught.exception))
