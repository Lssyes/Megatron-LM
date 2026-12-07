# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`GraphConfig` 的三条长度约束和不可变、可哈希。"""

from __future__ import annotations

import dataclasses
import unittest

from flexsched.graph import GraphConfig


def make_config(**overrides: object) -> GraphConfig:
    """四段、三条链路的一份合法配置，便于逐字段改坏。"""
    kwargs = {
        "num_stages": 4,
        "num_microbatches": 8,
        "cost_f": (1.0, 1.0, 1.0, 1.0),
        "cost_b": (2.0, 2.0, 2.0, 2.0),
        "cost_comm": (0.5, 9.0, 0.5),
        "num_layer_groups": 4,
    }
    kwargs.update(overrides)
    return GraphConfig(**kwargs)  # type: ignore[arg-type]


class TestGraphConfigValid(unittest.TestCase):
    def test_declaration_order(self) -> None:
        self.assertEqual(
            [f.name for f in dataclasses.fields(GraphConfig)],
            [
                "num_stages",
                "num_microbatches",
                "cost_f",
                "cost_b",
                "cost_comm",
                "num_layer_groups",
            ],
        )

    def test_accepts_a_valid_heterogeneous_config(self) -> None:
        """逐 stage 的代价和逐链路的 cost_comm：一条慢链路夹在中间。"""
        config = make_config(cost_f=(1.0, 2.0, 3.0, 4.0), cost_comm=(0.5, 218.7, 0.5))
        self.assertEqual(config.cost_f[3], 4.0)
        self.assertEqual(config.cost_comm[1], 218.7)
        self.assertEqual(len(config.cost_comm), config.num_stages - 1)

    def test_single_stage_has_no_links(self) -> None:
        config = make_config(
            num_stages=1, cost_f=(1.0,), cost_b=(2.0,), cost_comm=(), num_layer_groups=1
        )
        self.assertEqual(config.cost_comm, ())

    def test_frozen_and_hashable(self) -> None:
        config = make_config()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            config.num_stages = 5
        self.assertEqual(len({make_config(), make_config()}), 1)


class TestGraphConfigRejects(unittest.TestCase):
    def test_num_stages_below_one(self) -> None:
        for bad in (0, -1):
            with self.subTest(num_stages=bad):
                with self.assertRaises(ValueError) as caught:
                    make_config(num_stages=bad, cost_f=(), cost_b=(), cost_comm=())
                self.assertIn("num_stages", str(caught.exception))

    def test_num_microbatches_below_one(self) -> None:
        for bad in (0, -1):
            with self.subTest(num_microbatches=bad):
                with self.assertRaises(ValueError) as caught:
                    make_config(num_microbatches=bad)
                self.assertIn("num_microbatches", str(caught.exception))

    def test_cost_f_wrong_length(self) -> None:
        for bad in ((1.0, 1.0, 1.0), (1.0,) * 5, ()):
            with self.subTest(cost_f=bad):
                with self.assertRaises(ValueError) as caught:
                    make_config(cost_f=bad)
                self.assertIn("cost_f", str(caught.exception))

    def test_cost_b_wrong_length(self) -> None:
        with self.assertRaises(ValueError) as caught:
            make_config(cost_b=(2.0, 2.0))
        self.assertIn("cost_b", str(caught.exception))

    def test_cost_comm_wrong_length(self) -> None:
        """最容易写错的一处：cost_comm 是逐链路的，长度 num_stages - 1。"""
        for bad in ((0.5, 0.5, 0.5, 0.5), (0.5,), ()):
            with self.subTest(cost_comm=bad):
                with self.assertRaises(ValueError) as caught:
                    make_config(cost_comm=bad)
                self.assertIn("cost_comm", str(caught.exception))

    def test_single_float_cost_comm_is_rejected(self) -> None:
        """借来的 zero-bubble 代码里 cost_comm 是单个 float，这里必须拦住。"""
        with self.assertRaises(ValueError) as caught:
            make_config(cost_comm=218.7)
        self.assertIn("cost_comm", str(caught.exception))

    def test_negative_costs_are_rejected(self) -> None:
        """负耗时没有意义，而且放进式 (11) 会算出比 1 小的 δ，变成静默的错调度。"""
        for field_name, bad in (
            ("cost_f", (1.0, -1.0, 1.0, 1.0)),
            ("cost_b", (2.0, 2.0, 2.0, -0.1)),
            ("cost_comm", (0.5, -9.0, 0.5)),
        ):
            with self.subTest(field=field_name):
                with self.assertRaises(ValueError) as caught:
                    make_config(**{field_name: bad})
                message = str(caught.exception)
                self.assertIn(field_name, message)
                self.assertIn("负数", message)

    def test_error_names_the_offending_index(self) -> None:
        with self.assertRaises(ValueError) as caught:
            make_config(cost_comm=(0.5, -9.0, 0.5))
        self.assertIn("cost_comm[1]", str(caught.exception))

    def test_nan_and_inf_are_rejected(self) -> None:
        """NaN 的比较全是假、inf 会让 math.ceil 抛 OverflowError——都要在这里就拦住。"""
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError) as caught:
                    make_config(cost_comm=(0.5, bad, 0.5))
                self.assertIn("cost_comm[1]", str(caught.exception))

    def test_non_numbers_are_rejected(self) -> None:
        for bad in ("1.0", None, (), True):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError) as caught:
                    make_config(cost_f=(1.0, bad, 1.0, 1.0))
                self.assertIn("cost_f[1]", str(caught.exception))

    def test_zero_costs_are_allowed(self) -> None:
        """`cost_comm` 全 0 是合法的（链路快到可忽略），H-1F1B 在那种输入下退化成 1f1b。"""
        config = make_config(cost_comm=(0.0, 0.0, 0.0))
        self.assertEqual(config.cost_comm, (0.0, 0.0, 0.0))

    def test_integers_are_allowed(self) -> None:
        config = make_config(cost_f=(1, 2, 3, 4))
        self.assertEqual(config.cost_f, (1, 2, 3, 4))

    def test_lists_are_rejected(self) -> None:
        """必须是元组：列表不可哈希，会让 GraphConfig 失去可哈希这条性质。"""
        for name in ("cost_f", "cost_b", "cost_comm"):
            with self.subTest(field=name):
                with self.assertRaises(ValueError) as caught:
                    make_config(**{name: [1.0, 1.0, 1.0, 1.0]})
                self.assertIn(name, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
