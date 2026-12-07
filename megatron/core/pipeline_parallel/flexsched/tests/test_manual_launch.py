# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`manual_launch`：人手写的启动数向量透传。

两头都要把守住：

- **合法向量原样透传**，而且铺出来的节点和那个向量对得上（预热段长度 = ``launch[r] - 1``）；
- **非法向量确实被拦住**。本调度器自己不校验（那是 `validate_launch_counts` 的事，见
  `../docs/接口.md` 第 13 节），所以这里测的是"走 `build_plan` 进去真的会报 `ValueError`"，
  不是在调度器里再抄一遍规则。
"""

from __future__ import annotations

import unittest

from flexsched.graph import GraphConfig, OpType
from flexsched.registry import build_options, build_plan, get_options_cls, get_scheduler
from flexsched.schedulers.manual_launch import ManualLaunch, ManualLaunchOptions


def make_config(num_stages: int, num_microbatches: int) -> GraphConfig:
    return GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=(1.0,) * num_stages,
        cost_b=(2.0,) * num_stages,
        cost_comm=(0.5,) * (num_stages - 1),
        num_layer_groups=num_stages,
    )


class TestPassThrough(unittest.TestCase):
    def test_vector_is_returned_as_given(self) -> None:
        for launch in ((1,), (2, 1), (3, 2, 1), (5, 2, 1), (4, 4, 2, 1), (2, 2, 2, 1)):
            with self.subTest(launch=launch):
                config = make_config(len(launch), 16)
                options = ManualLaunchOptions(launch=launch)
                self.assertEqual(
                    tuple(ManualLaunch().launch_counts(config, options)), launch
                )

    def test_does_not_look_at_the_config(self) -> None:
        """同一个向量配不同的 `config`，交出来的还是那个向量。"""
        options = ManualLaunchOptions(launch=(3, 2, 1))
        for num_microbatches in (3, 8, 64):
            with self.subTest(m=num_microbatches):
                self.assertEqual(
                    tuple(
                        ManualLaunch().launch_counts(
                            make_config(3, num_microbatches), options
                        )
                    ),
                    (3, 2, 1),
                )

    def test_a_handwritten_vector_can_be_anything_non_increasing(self) -> None:
        """手写的向量不必是任何内置公式——这就是 `manual_launch` 存在的理由。

        ``{6, 2, 2, 1}`` 既不是 `1f1b` 的 `δ=1`、也不是 `eager_1f1b` 的 `δ=2`，
        而且中间有一对相邻相等项。
        """
        config = make_config(4, 8)
        plan = build_plan("manual_launch", config, ManualLaunchOptions(launch=(6, 2, 2, 1)))
        # 预热段长度就是 launch[r] - 1：stage 0 开头 5 个 F，stage 1、2 各 1 个，stage 3 没有。
        for stage, expected_warmup in enumerate((5, 1, 1, 0)):
            with self.subTest(stage=stage):
                head = [node.op for node in plan.stages[stage]]
                self.assertEqual(head[:expected_warmup], [OpType.F] * expected_warmup)
                self.assertIs(head[expected_warmup], OpType.F)
                self.assertIs(head[expected_warmup + 1], OpType.BW)
        # 每个 stage 仍然 F/BW 各 m 个。
        for nodes in plan.stages:
            self.assertEqual(len([n for n in nodes if n.op is OpType.F]), 8)
            self.assertEqual(len([n for n in nodes if n.op is OpType.BW]), 8)


class TestOptionsNormalisation(unittest.TestCase):
    """从 YAML 来的是 `list`，options 的 `__post_init__` 负责规范成 `tuple`。"""

    def test_a_list_becomes_a_tuple(self) -> None:
        options = ManualLaunchOptions(launch=[3, 2, 1])
        self.assertIsInstance(options.launch, tuple)
        self.assertEqual(options.launch, (3, 2, 1))

    def test_a_tuple_stays_a_tuple(self) -> None:
        options = ManualLaunchOptions(launch=(3, 2, 1))
        self.assertIsInstance(options.launch, tuple)
        self.assertEqual(options.launch, (3, 2, 1))

    def test_normalised_through_build_options(self) -> None:
        """读计划文件那一层只会说一句 `build_options(name, raw)`。"""
        options = build_options("manual_launch", {"launch": [3, 2, 1]})
        self.assertEqual(options, ManualLaunchOptions(launch=(3, 2, 1)))
        self.assertIsInstance(options.launch, tuple)

    def test_a_list_and_a_tuple_give_equal_options(self) -> None:
        self.assertEqual(
            ManualLaunchOptions(launch=[3, 2, 1]), ManualLaunchOptions(launch=(3, 2, 1))
        )

    def test_the_scheduler_hands_out_a_tuple_even_for_list_input(self) -> None:
        """规范化在 options 里做，所以调度器不用转，拿到的就已经是元组。"""
        options = ManualLaunchOptions(launch=[3, 2, 1])
        handed_out = ManualLaunch().launch_counts(make_config(3, 8), options)
        self.assertIsInstance(handed_out, tuple)

    def test_a_non_sequence_is_rejected_with_the_field_name(self) -> None:
        for bad in (3, 3.0, None, "321", {"a": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as caught:
                    ManualLaunchOptions(launch=bad)
                self.assertIn("launch", str(caught.exception))

    def test_options_cls_is_reachable_by_name_and_declares_its_field(self) -> None:
        self.assertIs(get_options_cls("manual_launch"), ManualLaunchOptions)
        self.assertEqual(tuple(ManualLaunchOptions.field_names()), ("launch",))

    def test_an_unknown_field_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_options("manual_launch", {"launch": [3, 2, 1], "nope": 1})

    def test_a_missing_field_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_options("manual_launch", {})


class TestIllegalVectorsAreRejected(unittest.TestCase):
    """本调度器不校验；这一类证明非法向量**确实**被展开器那边拦住了。"""

    def test_each_broken_rule_raises(self) -> None:
        cases = (
            ("长度不等于 S", 3, 16, (2, 1)),
            ("长度不等于 S（多了）", 3, 16, (4, 3, 2, 1)),
            ("末项不是 1", 3, 16, (3, 2, 2)),
            ("上升", 3, 16, (1, 2, 1)),
            ("中间上升", 4, 16, (4, 2, 3, 1)),
            ("有一项是 0", 3, 16, (3, 0, 1)),
            ("有一项是负数", 3, 16, (3, -1, 1)),
            ("有一项超过 m", 3, 2, (3, 2, 1)),
            ("不是 int 而是 float", 3, 16, (3.0, 2, 1)),
            ("不是 int 而是 bool", 2, 16, (True, 1)),
        )
        for label, num_stages, num_microbatches, launch in cases:
            with self.subTest(label=label, launch=launch):
                config = make_config(num_stages, num_microbatches)
                with self.assertRaises(ValueError):
                    build_plan("manual_launch", config, ManualLaunchOptions(launch=launch))

    def test_the_error_names_the_offending_item(self) -> None:
        """规则的报错消息里带"是第几项、值是多少"（接口文档第 13 节）。"""
        config = make_config(3, 16)
        with self.assertRaises(ValueError) as caught:
            build_plan("manual_launch", config, ManualLaunchOptions(launch=(1, 2, 1)))
        message = str(caught.exception)
        self.assertIn("2", message)


class TestThroughTheRegistry(unittest.TestCase):
    def test_registered_under_manual_launch(self) -> None:
        self.assertEqual(get_scheduler("manual_launch").name, "manual_launch")

    def test_build_plan_produces_a_full_plan(self) -> None:
        config = make_config(3, 8)
        plan = build_plan("manual_launch", config, ManualLaunchOptions(launch=(5, 2, 1)))
        self.assertEqual(plan.num_stages, 3)
        self.assertEqual(plan.num_microbatches, 8)
        self.assertEqual(plan.num_layer_groups, 3)
        self.assertEqual(
            plan.produced_by, "manual_launch(ManualLaunchOptions(launch=(5, 2, 1)))"
        )

    def test_reproduces_another_schedulers_vector(self) -> None:
        """手写 ``{5, 2, 1}``（论文 §2.3.1 那个算例）得到的计划，和 `h1f1b` 算出来的一样。

        除了 `produced_by`（它记的是生成者，故意不同），节点表应当逐个相等。
        """
        config = GraphConfig(
            num_stages=3,
            num_microbatches=16,
            cost_f=(1.0,) * 3,
            cost_b=(2.0,) * 3,
            cost_comm=(2.0, 0.0),
            num_layer_groups=3,
        )
        from flexsched.schedulers.h1f1b import H1F1BOptions

        automatic = build_plan("h1f1b", config, H1F1BOptions())
        handwritten = build_plan(
            "manual_launch", config, ManualLaunchOptions(launch=(5, 2, 1))
        )
        self.assertNotEqual(automatic.produced_by, handwritten.produced_by)
        self.assertEqual(automatic.stages, handwritten.stages)

    def test_is_a_pure_function(self) -> None:
        config = make_config(4, 8)
        options = ManualLaunchOptions(launch=(4, 3, 2, 1))
        self.assertEqual(
            build_plan("manual_launch", config, options),
            build_plan("manual_launch", config, options),
        )


if __name__ == "__main__":
    unittest.main()
