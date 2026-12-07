# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`SchedulerOptions.from_dict`，以及按名字拿 options 类、按名字构造 options。"""

from __future__ import annotations

import unittest
from dataclasses import dataclass, field

from flexsched.graph import Node, OpType, Plan
from flexsched.options import SchedulerOptions
from flexsched.registry import SCHEDULERS, build_options, get_options_cls, register
from flexsched.schedulers.one_f_one_b import OneFOneBOptions


@dataclass(frozen=True)
class EmptyOptions(SchedulerOptions):
    """没有任何字段。"""


@dataclass(frozen=True)
class LaunchOptions(SchedulerOptions):
    """一个必填字段，自己在 `__post_init__` 里查值。"""

    launch: tuple

    def __post_init__(self) -> None:
        if not isinstance(self.launch, tuple):
            raise ValueError(f"launch 必须是元组，拿到 {type(self.launch).__name__}")
        if not self.launch:
            raise ValueError("launch 不能是空的")


@dataclass(frozen=True)
class MixedOptions(SchedulerOptions):
    """一个必填、一个有默认值、一个有 default_factory。"""

    required: int
    optional: int = 7
    made: tuple = field(default_factory=tuple)


@dataclass(frozen=True)
class PlanOptions(SchedulerOptions):
    """字段的值是一个已经解析好的对象，不是标量——`manual_plan` 就是这个形状。"""

    plan: Plan


class TestFieldNames(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(EmptyOptions.field_names(), ())

    def test_declaration_order(self) -> None:
        self.assertEqual(MixedOptions.field_names(), ("required", "optional", "made"))


class TestFromDict(unittest.TestCase):
    def test_empty_options_from_empty_dict(self) -> None:
        self.assertEqual(EmptyOptions.from_dict({}), EmptyOptions())

    def test_required_field(self) -> None:
        got = LaunchOptions.from_dict({"launch": (5, 2, 1)})
        self.assertEqual(got, LaunchOptions(launch=(5, 2, 1)))

    def test_defaults_may_be_omitted(self) -> None:
        got = MixedOptions.from_dict({"required": 1})
        self.assertEqual(got, MixedOptions(required=1, optional=7, made=()))

    def test_defaults_may_be_given(self) -> None:
        got = MixedOptions.from_dict({"required": 1, "optional": 2, "made": (3,)})
        self.assertEqual(got, MixedOptions(required=1, optional=2, made=(3,)))

    def test_value_may_be_an_already_parsed_object(self) -> None:
        """`manual_plan` 的 `plan` 字段拿到的是现成的 `Plan`，不是路径。"""
        plan = Plan(
            num_stages=1,
            num_microbatches=1,
            num_layer_groups=1,
            produced_by="test",
            stages=[[Node(op=OpType.F, stage=0, mb=0, layer_group=0)]],
        )
        self.assertIs(PlanOptions.from_dict({"plan": plan}).plan, plan)

    def test_unknown_field_is_rejected_by_name(self) -> None:
        with self.assertRaises(ValueError) as caught:
            LaunchOptions.from_dict({"launch": (1,), "plan_file": "x.jsonl"})
        message = str(caught.exception)
        self.assertIn("plan_file", message)
        self.assertIn("LaunchOptions", message)
        self.assertIn("launch", message)

    def test_unknown_field_on_empty_options(self) -> None:
        """没有参数的调度器被写了参数，也要报错，不能默默忽略。"""
        with self.assertRaises(ValueError) as caught:
            EmptyOptions.from_dict({"whatever": 1})
        self.assertIn("whatever", str(caught.exception))

    def test_missing_required_field_is_reported_by_name(self) -> None:
        with self.assertRaises(ValueError) as caught:
            LaunchOptions.from_dict({})
        message = str(caught.exception)
        self.assertIn("缺必填字段", message)
        self.assertIn("launch", message)

    def test_missing_only_lists_the_ones_without_defaults(self) -> None:
        with self.assertRaises(ValueError) as caught:
            MixedOptions.from_dict({})
        message = str(caught.exception)
        self.assertIn("required", message)
        self.assertNotIn("optional", message)
        self.assertNotIn("made", message)

    def test_post_init_checks_the_value(self) -> None:
        """键齐了之后，类型和取值由子类的 `__post_init__` 查，报错带字段名。"""
        for bad in ([5, 2, 1], "521", 5):
            with self.subTest(launch=bad):
                with self.assertRaises(ValueError) as caught:
                    LaunchOptions.from_dict({"launch": bad})
                self.assertIn("launch", str(caught.exception))

    def test_post_init_checks_the_range(self) -> None:
        with self.assertRaises(ValueError) as caught:
            LaunchOptions.from_dict({"launch": ()})
        self.assertIn("launch", str(caught.exception))

    def test_rejects_a_non_mapping(self) -> None:
        for bad in ([("launch", (1,))], None, "launch=1", 3):
            with self.subTest(raw=bad):
                with self.assertRaises(ValueError) as caught:
                    LaunchOptions.from_dict(bad)
                self.assertIn("dict", str(caught.exception))

    def test_result_is_frozen_and_hashable(self) -> None:
        options = LaunchOptions.from_dict({"launch": (1,)})
        self.assertEqual(len({options, LaunchOptions.from_dict({"launch": (1,)})}), 1)


@dataclass(frozen=True)
class NormalisingOptions(SchedulerOptions):
    """计划文件里来的是 list，这里规范化成元组——`manual_launch` 和 `h1f1b` 都要这么做。"""

    launch: tuple

    def __post_init__(self) -> None:
        self._as_tuple("launch")
        for index, value in enumerate(self.launch):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"launch[{index}] 必须是 int，拿到 {value!r}")


class TestAsTuple(unittest.TestCase):
    def test_list_becomes_a_tuple(self) -> None:
        got = NormalisingOptions.from_dict({"launch": [5, 2, 1]})
        self.assertEqual(got.launch, (5, 2, 1))
        self.assertIsInstance(got.launch, tuple)

    def test_tuple_is_left_alone(self) -> None:
        self.assertEqual(NormalisingOptions.from_dict({"launch": (5, 2, 1)}).launch, (5, 2, 1))

    def test_result_is_still_hashable(self) -> None:
        """规范化之后 options 仍然可哈希——这是用元组的理由。"""
        first = NormalisingOptions.from_dict({"launch": [1]})
        self.assertEqual(len({first, NormalisingOptions.from_dict({"launch": (1,)})}), 1)

    def test_other_iterables_work(self) -> None:
        got = NormalisingOptions.from_dict({"launch": range(3, 0, -1)})
        self.assertEqual(got.launch, (3, 2, 1))

    def test_a_string_is_rejected_not_split(self) -> None:
        """`tuple("521")` 会悄悄变成 `('5','2','1')`，所以字符串必须拒。"""
        with self.assertRaises(ValueError) as caught:
            NormalisingOptions.from_dict({"launch": "521"})
        self.assertIn("launch", str(caught.exception))

    def test_a_scalar_is_rejected(self) -> None:
        for bad in (5, None, 3.5):
            with self.subTest(launch=bad):
                with self.assertRaises(ValueError) as caught:
                    NormalisingOptions.from_dict({"launch": bad})
                self.assertIn("launch", str(caught.exception))

    def test_element_checks_still_run_after_normalising(self) -> None:
        with self.assertRaises(ValueError) as caught:
            NormalisingOptions.from_dict({"launch": [5, "2", 1]})
        self.assertIn("launch[1]", str(caught.exception))


class TestByName(unittest.TestCase):
    """读计划文件的那一层只有一个名字字符串和一个 dict，这是它要用的两个接口。"""

    def test_get_options_cls(self) -> None:
        self.assertIs(get_options_cls("1f1b"), OneFOneBOptions)

    def test_build_options(self) -> None:
        self.assertEqual(build_options("1f1b", {}), OneFOneBOptions())

    def test_build_options_rejects_unknown_field(self) -> None:
        with self.assertRaises(ValueError) as caught:
            build_options("1f1b", {"launch": [5, 2, 1]})
        self.assertIn("launch", str(caught.exception))

    def test_unknown_scheduler_name(self) -> None:
        for call in (get_options_cls, lambda name: build_options(name, {})):
            with self.subTest(call=call):
                with self.assertRaises(KeyError):
                    call("no_such_scheduler")

    def test_every_registered_scheduler_has_a_usable_options_cls(self) -> None:
        """没有参数的调度器也有空 options 类，所以调用方不用特判。"""
        for name in SCHEDULERS:
            with self.subTest(name=name):
                options_cls = get_options_cls(name)
                self.assertTrue(issubclass(options_cls, SchedulerOptions))
                self.assertIsInstance(options_cls.field_names(), tuple)


class TestRegisterValidatesOptionsCls(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = dict(SCHEDULERS)

    def tearDown(self) -> None:
        SCHEDULERS.clear()
        SCHEDULERS.update(self._saved)

    def test_missing_options_cls(self) -> None:
        class NoOptions:
            name = "no_options"

            def launch_counts(self, config, options):  # pragma: no cover
                return ()

        with self.assertRaises(ValueError) as caught:
            register("no_options", NoOptions())
        self.assertIn("options_cls", str(caught.exception))

    def test_options_cls_that_is_not_a_class(self) -> None:
        class NotAClass:
            name = "not_a_class"
            options_cls = EmptyOptions()  # 实例，不是类

            def launch_counts(self, config, options):  # pragma: no cover
                return ()

        with self.assertRaises(ValueError) as caught:
            register("not_a_class", NotAClass())
        self.assertIn("必须是一个类", str(caught.exception))

    def test_options_cls_not_subclassing_the_base(self) -> None:
        @dataclass(frozen=True)
        class Unrelated:
            pass

        class Stray:
            name = "stray"
            options_cls = Unrelated
            cost_fields = ()

            def launch_counts(self, config, options):  # pragma: no cover
                return ()

        with self.assertRaises(ValueError) as caught:
            register("stray", Stray())
        self.assertIn("SchedulerOptions", str(caught.exception))

    def test_options_cls_that_forgot_the_dataclass_decorator(self) -> None:
        """光继承不加 `@dataclass`：声明的字段 `from_dict` 一个都看不见，注册时就拦住。

        注意 `dataclasses.is_dataclass()` 在这里是 **True**——`__dataclass_fields__` 是从
        基类继承来的。所以判据是"声明了字段却不可见"，不是"是不是 dataclass"。
        """

        class ForgotDecorator(SchedulerOptions):
            launch: tuple

        class Forgetful:
            name = "forgetful"
            options_cls = ForgotDecorator
            cost_fields = ()

            def launch_counts(self, config, options):  # pragma: no cover
                return ()

        self.assertEqual(ForgotDecorator.field_names(), ())  # 字段真的看不见
        with self.assertRaises(ValueError) as caught:
            register("forgetful", Forgetful())
        message = str(caught.exception)
        self.assertIn("@dataclass", message)
        self.assertIn("launch", message)

    def test_undecorated_but_empty_subclass_is_fine(self) -> None:
        """没声明任何字段的子类，加不加装饰器行为一样，不该拦。"""

        class EmptyNoDecorator(SchedulerOptions):
            pass

        class Harmless:
            name = "harmless"
            options_cls = EmptyNoDecorator
            cost_fields = ()

            def launch_counts(self, config, options):  # pragma: no cover
                return ()

        register("harmless", Harmless())
        self.assertEqual(build_options("harmless", {}), EmptyNoDecorator())


if __name__ == "__main__":
    unittest.main()
