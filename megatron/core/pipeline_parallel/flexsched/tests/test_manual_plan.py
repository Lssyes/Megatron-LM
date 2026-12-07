# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`manual_plan`：`Plan` 透传、三个计数的自检，以及"一行 IO 都没有"。

`manual_plan` 是 `PlanScheduler`（决策表 2.11，接口文档第 16.4 节）：options 里带的是**已经
解析好的 `Plan` 对象，不是路径**。所以本文件里那段 jsonl 是直接写成字符串的，用
`plan_from_jsonl` 变成 `Plan`——**整个测试不碰文件系统**，正好也是读计划文件那一层把
`{"plan": <Plan>}` 交过来时的形状。
"""

from __future__ import annotations

import unittest

from flexsched import plan_from_jsonl, plan_to_jsonl
from flexsched.graph import GraphConfig, Node, OpType, Plan
from flexsched.registry import build_options, build_plan, get_options_cls, get_scheduler
from flexsched.schedulers import manual_plan as manual_plan_module
from flexsched.schedulers.manual_plan import ManualPlan, ManualPlanOptions

#: 一份人手写的计划：两段、两个层组、一个微批，F/BW 各一次，次序正确。
#: 后六个字段全是 `null`——它们是 pass 的地盘（接口文档第 3 节）。
HANDWRITTEN_JSONL = """\
{"num_stages": 2, "num_microbatches": 1, "num_layer_groups": 2, "produced_by": "handwritten by a person"}
{"op": "F", "stage": 0, "mb": 0, "layer_group": 0, "recv_peer_stage": null, "send_peer_stage": null, "comm_peer_stage": null, "comm_pair_id": null, "start_time": null, "end_time": null}
{"op": "F", "stage": 1, "mb": 0, "layer_group": 1, "recv_peer_stage": null, "send_peer_stage": null, "comm_peer_stage": null, "comm_pair_id": null, "start_time": null, "end_time": null}
{"op": "BW", "stage": 1, "mb": 0, "layer_group": 1, "recv_peer_stage": null, "send_peer_stage": null, "comm_peer_stage": null, "comm_pair_id": null, "start_time": null, "end_time": null}
{"op": "BW", "stage": 0, "mb": 0, "layer_group": 0, "recv_peer_stage": null, "send_peer_stage": null, "comm_peer_stage": null, "comm_pair_id": null, "start_time": null, "end_time": null}
"""


def make_config(
    num_stages: int = 2, num_microbatches: int = 1, num_layer_groups: int = None
) -> GraphConfig:
    if num_layer_groups is None:
        num_layer_groups = num_stages
    return GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=(1.0,) * num_stages,
        cost_b=(2.0,) * num_stages,
        cost_comm=(0.5,) * (num_stages - 1),
        num_layer_groups=num_layer_groups,
    )


def handwritten_plan() -> Plan:
    """每次给一份新的，免得某条测试改了它影响别的测试。"""
    return plan_from_jsonl(HANDWRITTEN_JSONL)


def make_plan(
    num_stages: int = 2, num_microbatches: int = 1, num_layer_groups: int = None
) -> Plan:
    """按计数造一份最小的、F/BW 齐全的计划，用来试自检。"""
    if num_layer_groups is None:
        num_layer_groups = num_stages
    stages = []
    for stage in range(num_stages):
        nodes = [
            Node(op=OpType.F, stage=stage, mb=mb, layer_group=stage)
            for mb in range(num_microbatches)
        ]
        nodes += [
            Node(op=OpType.BW, stage=stage, mb=mb, layer_group=stage)
            for mb in range(num_microbatches)
        ]
        stages.append(nodes)
    return Plan(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        num_layer_groups=num_layer_groups,
        produced_by="handwritten by a person",
        stages=stages,
    )


class TestPassThrough(unittest.TestCase):
    def test_the_very_same_plan_comes_back(self) -> None:
        plan = handwritten_plan()
        options = ManualPlanOptions(plan=plan)
        self.assertIs(ManualPlan().create_schedule(make_config(), options), plan)

    def test_through_build_plan(self) -> None:
        plan = handwritten_plan()
        result = build_plan("manual_plan", make_config(), ManualPlanOptions(plan=plan))
        self.assertEqual(result, plan)
        self.assertEqual(result.num_stages, 2)
        self.assertEqual(result.num_microbatches, 1)
        self.assertEqual(result.num_layer_groups, 2)
        self.assertEqual(
            [node.op for node in result.stages[0]], [OpType.F, OpType.BW]
        )
        self.assertEqual(
            [node.op for node in result.stages[1]], [OpType.F, OpType.BW]
        )

    def test_the_plan_is_not_modified(self) -> None:
        """透传就是透传：走一趟 `build_plan`，计划一个字段都没变。"""
        before = plan_to_jsonl(handwritten_plan())
        plan = handwritten_plan()
        build_plan("manual_plan", make_config(), ManualPlanOptions(plan=plan))
        self.assertEqual(plan_to_jsonl(plan), before)

    def test_pass_fields_stay_none(self) -> None:
        """后六个字段仍然是 `None`——`manual_plan` 不填它们，那是 pass 的地盘。"""
        result = build_plan(
            "manual_plan", make_config(), ManualPlanOptions(plan=handwritten_plan())
        )
        for nodes in result.stages:
            for node in nodes:
                for field_name in (
                    "recv_peer_stage",
                    "send_peer_stage",
                    "comm_peer_stage",
                    "comm_pair_id",
                    "start_time",
                    "end_time",
                ):
                    self.assertIsNone(getattr(node, field_name))

    def test_a_bigger_handwritten_plan_goes_through(self) -> None:
        plan = make_plan(num_stages=4, num_microbatches=8)
        result = build_plan("manual_plan", make_config(4, 8), ManualPlanOptions(plan=plan))
        self.assertIs(result, plan)

    def test_is_a_pure_function(self) -> None:
        config = make_config(4, 8)
        options = ManualPlanOptions(plan=make_plan(4, 8))
        self.assertEqual(
            build_plan("manual_plan", config, options),
            build_plan("manual_plan", config, options),
        )


class TestSelfCheckAgainstConfig(unittest.TestCase):
    """三个计数和 `config` 对不上就**报错**，不是警告。"""

    def test_num_stages_mismatch_raises(self) -> None:
        options = ManualPlanOptions(plan=make_plan(num_stages=3, num_microbatches=4))
        with self.assertRaises(ValueError) as caught:
            ManualPlan().create_schedule(make_config(4, 4), options)
        message = str(caught.exception)
        self.assertIn("num_stages", message)
        # 消息里把两个数都带上。
        self.assertIn("3", message)
        self.assertIn("4", message)

    def test_num_microbatches_mismatch_raises(self) -> None:
        options = ManualPlanOptions(plan=make_plan(num_stages=2, num_microbatches=3))
        with self.assertRaises(ValueError) as caught:
            ManualPlan().create_schedule(make_config(2, 8), options)
        message = str(caught.exception)
        self.assertIn("num_microbatches", message)
        self.assertIn("3", message)
        self.assertIn("8", message)

    def test_num_layer_groups_mismatch_raises(self) -> None:
        """第一版 `num_layer_groups == num_stages`，但它是独立字段，也要对得上。

        对不上会让 pass 2 拿错的 `n_layer_groups` 去调 `get_prev_key`，推出错的依赖。
        """
        options = ManualPlanOptions(
            plan=make_plan(num_stages=2, num_microbatches=1, num_layer_groups=5)
        )
        with self.assertRaises(ValueError) as caught:
            ManualPlan().create_schedule(make_config(2, 1), options)
        self.assertIn("num_layer_groups", str(caught.exception))

    def test_matching_counts_pass(self) -> None:
        for num_stages, num_microbatches in ((1, 1), (2, 1), (3, 8), (8, 16)):
            with self.subTest(S=num_stages, m=num_microbatches):
                options = ManualPlanOptions(plan=make_plan(num_stages, num_microbatches))
                ManualPlan().create_schedule(
                    make_config(num_stages, num_microbatches), options
                )

    def test_the_check_also_fires_through_build_plan(self) -> None:
        options = ManualPlanOptions(plan=make_plan(num_stages=3, num_microbatches=4))
        with self.assertRaises(ValueError):
            build_plan("manual_plan", make_config(4, 4), options)


class TestNoPathsAndNoIo(unittest.TestCase):
    """决策表 2.11：调度器一个 IO 都不做，路径永远不进调度器。"""

    def test_a_path_string_is_rejected(self) -> None:
        for bad in ("plans/demo.jsonl", "/tmp/demo.jsonl", b"plans/demo.jsonl"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as caught:
                    ManualPlanOptions(plan=bad)
                self.assertIn("plan", str(caught.exception))

    def test_other_non_plan_values_are_rejected(self) -> None:
        for bad in (None, 3, {"num_stages": 2}, [[], []]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ManualPlanOptions(plan=bad)

    def test_the_module_imports_nothing_that_can_do_io(self) -> None:
        """模块的全局名字里不该出现任何能读文件的东西。

        比"源码里不出现 `open(`"靠得住：它查的是真的被 import 进来的名字。
        """
        names = vars(manual_plan_module)
        for forbidden in (
            "open",
            "os",
            "io",
            "pathlib",
            "Path",
            "plan_io",
            "read_plan",
            "write_plan",
            "json",
            "torch",
        ):
            with self.subTest(name=forbidden):
                self.assertNotIn(forbidden, names)


class TestProducedBy(unittest.TestCase):
    """手写计划的 `produced_by` 保持它自己那一个，不被 `build_plan` 覆盖。

    接口文档第 15 节那句"`produced_by` 由 `build_plan` 写成 `<name>(<options repr>)`"说的是
    `Scheduler` 那条路。走 `PlanScheduler` 这条路时 `build_plan` 把 `Plan` 原样交出去——实测
    如此，这一类把它钉住，将来要是变了这里会红。
    """

    def test_header_produced_by_survives(self) -> None:
        result = build_plan(
            "manual_plan", make_config(), ManualPlanOptions(plan=handwritten_plan())
        )
        self.assertEqual(result.produced_by, "handwritten by a person")
        self.assertNotIn("ManualPlanOptions", result.produced_by)


class TestThroughTheRegistry(unittest.TestCase):
    def test_registered_under_manual_plan(self) -> None:
        self.assertEqual(get_scheduler("manual_plan").name, "manual_plan")

    def test_it_is_a_plan_scheduler_not_a_launch_count_one(self) -> None:
        scheduler = get_scheduler("manual_plan")
        self.assertTrue(hasattr(scheduler, "create_schedule"))
        self.assertFalse(hasattr(scheduler, "launch_counts"))

    def test_options_cls_is_reachable_by_name_and_declares_its_field(self) -> None:
        self.assertIs(get_options_cls("manual_plan"), ManualPlanOptions)
        self.assertEqual(tuple(ManualPlanOptions.field_names()), ("plan",))

    def test_build_options_takes_an_already_parsed_plan_object(self) -> None:
        """接口文档第 16.3 节：`raw` 的值不限于 YAML 标量，可以是现成的对象。

        这正是读计划文件那一层交过来的形状。
        """
        plan = handwritten_plan()
        options = build_options("manual_plan", {"plan": plan})
        self.assertIsInstance(options, ManualPlanOptions)
        self.assertIs(options.plan, plan)

    def test_an_unknown_field_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_options("manual_plan", {"plan": handwritten_plan(), "plan_file": "x"})

    def test_a_missing_field_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_options("manual_plan", {})


if __name__ == "__main__":
    unittest.main()
