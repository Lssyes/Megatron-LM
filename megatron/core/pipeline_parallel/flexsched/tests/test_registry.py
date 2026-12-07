# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""注册表、两个 Protocol 的分派，和 `build_plan` 这个统一入口。"""

from __future__ import annotations

import unittest
from dataclasses import dataclass

from flexsched import registry
from flexsched.graph import GraphConfig, Node, OpType, Plan
from flexsched.options import SchedulerOptions
from flexsched.registry import (
    SCHEDULERS,
    build_plan,
    get_cost_fields,
    get_scheduler,
    register,
)


@dataclass(frozen=True)
class FakeOptions(SchedulerOptions):
    """空 options，给下面那些假调度器用。"""


def make_config(num_stages: int = 2, num_microbatches: int = 4) -> GraphConfig:
    return GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=(1.0,) * num_stages,
        cost_b=(2.0,) * num_stages,
        cost_comm=(0.5,) * (num_stages - 1),
        num_layer_groups=num_stages,
    )


class FakeLaunchScheduler:
    """只算向量的那种，走共用展开器。"""

    name = "fake_launch"
    options_cls = FakeOptions
    cost_fields = ()

    def launch_counts(self, config: GraphConfig, options) -> tuple[int, ...]:
        return tuple(min(config.num_stages - r, config.num_microbatches)
                     for r in range(config.num_stages))


class FakePlanScheduler:
    """直接产出整份计划的那种，跳过展开器。"""

    name = "fake_plan"
    options_cls = FakeOptions
    cost_fields = ()

    def create_schedule(self, config: GraphConfig, options) -> Plan:
        return Plan(
            num_stages=1,
            num_microbatches=1,
            num_layer_groups=1,
            produced_by="straight from the scheduler",
            stages=[[Node(op=OpType.F, stage=0, mb=0, layer_group=0)]],
        )


class FakeBothScheduler:
    name = "fake_both"
    options_cls = FakeOptions
    cost_fields = ()

    def launch_counts(self, config, options):  # pragma: no cover - 只为触发报错
        return ()

    def create_schedule(self, config, options):  # pragma: no cover - 只为触发报错
        return None


class FakeNeitherScheduler:
    name = "fake_neither"
    options_cls = FakeOptions
    cost_fields = ()


class RegistryTestCase(unittest.TestCase):
    """每条测试跑完都把注册表还原，免得互相污染。"""

    def setUp(self) -> None:
        self._saved = dict(SCHEDULERS)

    def tearDown(self) -> None:
        SCHEDULERS.clear()
        SCHEDULERS.update(self._saved)


class TestRegister(RegistryTestCase):
    def test_builtin_is_registered(self) -> None:
        """导入本包就把内置调度器注册上了。"""
        self.assertIn("1f1b", SCHEDULERS)

    def test_register_then_get(self) -> None:
        register("fake_launch", FakeLaunchScheduler())
        self.assertIsInstance(get_scheduler("fake_launch"), FakeLaunchScheduler)

    def test_duplicate_name_raises(self) -> None:
        """一个名字只能注册一次，不是后者覆盖前者。"""
        register("fake_launch", FakeLaunchScheduler())
        with self.assertRaises(ValueError) as caught:
            register("fake_launch", FakeLaunchScheduler())
        self.assertIn("已经注册过", str(caught.exception))

    def test_registering_over_a_builtin_raises(self) -> None:
        with self.assertRaises(ValueError):
            register("1f1b", FakeLaunchScheduler())

    def test_name_mismatch_raises(self) -> None:
        """复制一个现成调度器最容易漏改 `name`，这里当场拦住。"""
        with self.assertRaises(ValueError) as caught:
            register("something_else", FakeLaunchScheduler())
        self.assertIn("不一致", str(caught.exception))

    def test_unknown_name_raises_and_lists_what_exists(self) -> None:
        with self.assertRaises(KeyError) as caught:
            get_scheduler("no_such_scheduler")
        message = str(caught.exception)
        self.assertIn("no_such_scheduler", message)
        self.assertIn("1f1b", message)

    def test_registry_is_a_plain_dict_keyed_by_name(self) -> None:
        self.assertIsInstance(SCHEDULERS, dict)
        for name, scheduler in SCHEDULERS.items():
            self.assertEqual(scheduler.name, name)


class TestBuildPlan(RegistryTestCase):
    def test_launch_scheduler_goes_through_the_expander(self) -> None:
        register("fake_launch", FakeLaunchScheduler())
        plan = build_plan("fake_launch", make_config(2, 4), options=None)
        self.assertEqual(plan.num_stages, 2)
        self.assertEqual([len(nodes) for nodes in plan.stages], [8, 8])
        self.assertTrue(all(n.op.is_computation() for nodes in plan.stages for n in nodes))

    def test_plan_scheduler_is_called_directly(self) -> None:
        register("fake_plan", FakePlanScheduler())
        plan = build_plan("fake_plan", make_config(), options=None)
        self.assertEqual(plan.produced_by, "straight from the scheduler")
        self.assertEqual(len(plan.stages), 1)

    def test_produced_by_is_name_and_options_repr(self) -> None:
        register("fake_launch", FakeLaunchScheduler())
        plan = build_plan("fake_launch", make_config(), options=None)
        self.assertEqual(plan.produced_by, "fake_launch(None)")

    def test_both_methods_raises(self) -> None:
        register("fake_both", FakeBothScheduler())
        with self.assertRaises(TypeError) as caught:
            build_plan("fake_both", make_config(), options=None)
        self.assertIn("同时有", str(caught.exception))

    def test_neither_method_raises(self) -> None:
        register("fake_neither", FakeNeitherScheduler())
        with self.assertRaises(TypeError) as caught:
            build_plan("fake_neither", make_config(), options=None)
        self.assertIn("既没有", str(caught.exception))

    def test_unknown_name_raises(self) -> None:
        with self.assertRaises(KeyError):
            build_plan("no_such_scheduler", make_config(), options=None)


class TestCostFields(RegistryTestCase):
    """每个调度器都要声明它从 `GraphConfig` 里用到哪些代价字段。"""

    def test_one_f_one_b_declares_none(self) -> None:
        self.assertEqual(get_cost_fields("1f1b"), ())

    def test_every_registered_scheduler_declares_it(self) -> None:
        for name in SCHEDULERS:
            with self.subTest(name=name):
                self.assertIsInstance(get_cost_fields(name), tuple)

    def test_unknown_name(self) -> None:
        with self.assertRaises(KeyError):
            get_cost_fields("no_such_scheduler")

    def test_a_scheduler_may_declare_cost_fields(self) -> None:
        """`h1f1b` 会这么声明：它要逐链路的 cost_comm，外加算分母的 cost_f / cost_b。"""

        class CostUsing:
            name = "cost_using"
            options_cls = FakeOptions
            cost_fields = ("cost_f", "cost_b", "cost_comm")

            def launch_counts(self, config, options):  # pragma: no cover
                return ()

        register("cost_using", CostUsing())
        self.assertEqual(get_cost_fields("cost_using"), ("cost_f", "cost_b", "cost_comm"))

    def test_missing_declaration_is_refused(self) -> None:
        """没有默认值：默默当成"不用"会让用户写的 costs 被静默忽略。"""

        class Undeclared:
            name = "undeclared"
            options_cls = FakeOptions

            def launch_counts(self, config, options):  # pragma: no cover
                return ()

        with self.assertRaises(ValueError) as caught:
            register("undeclared", Undeclared())
        self.assertIn("cost_fields", str(caught.exception))

    def test_a_bare_string_is_refused(self) -> None:
        """`cost_fields = "cost_comm"` 会被按字符拆开，所以必须是元组。"""

        class Stringy:
            name = "stringy"
            options_cls = FakeOptions
            cost_fields = "cost_comm"

            def launch_counts(self, config, options):  # pragma: no cover
                return ()

        with self.assertRaises(ValueError) as caught:
            register("stringy", Stringy())
        message = str(caught.exception)
        self.assertIn("元组", message)
        self.assertIn("按字符拆开", message)

    def test_a_list_is_refused(self) -> None:
        class Listy:
            name = "listy"
            options_cls = FakeOptions
            cost_fields = ["cost_comm"]

            def launch_counts(self, config, options):  # pragma: no cover
                return ()

        with self.assertRaises(ValueError):
            register("listy", Listy())

    def test_a_name_that_is_not_a_cost_field_is_refused(self) -> None:
        for bad in (("num_stages",), ("cost_comm", "nonsense"), ("costs",)):
            with self.subTest(cost_fields=bad):

                class Wrong:
                    name = "wrong"
                    options_cls = FakeOptions
                    cost_fields = bad

                    def launch_counts(self, config, options):  # pragma: no cover
                        return ()

                with self.assertRaises(ValueError) as caught:
                    register("wrong", Wrong())
                self.assertIn("cost_fields", str(caught.exception))

    def test_cost_field_names_match_graph_config(self) -> None:
        """可挑的名字必须真的是 `GraphConfig` 的字段，不然声明就指不到东西。"""
        import dataclasses

        from flexsched.graph import COST_FIELD_NAMES, GraphConfig

        actual = {field.name for field in dataclasses.fields(GraphConfig)}
        for field_name in COST_FIELD_NAMES:
            self.assertIn(field_name, actual)


class TestNoIfChain(unittest.TestCase):
    def test_build_plan_does_not_branch_on_scheduler_names(self) -> None:
        """决策表 4.5：用注册表，不用 if 链。

        判据：`registry.py` 的源码里不许出现任何内置调度器的名字字面量——分派只能靠注册表
        和两个 Protocol，不能靠"是不是叫这个名字"。
        """
        import inspect

        source = inspect.getsource(registry)
        for name in SCHEDULERS:
            self.assertNotIn(f'"{name}"', source)
            self.assertNotIn(f"'{name}'", source)


if __name__ == "__main__":
    unittest.main()
