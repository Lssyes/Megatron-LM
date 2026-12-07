# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""启动数向量的校验，和共用展开器的展开规则。"""

from __future__ import annotations

import unittest

from flexsched.expander import expand_launch_counts, validate_launch_counts
from flexsched.graph import GraphConfig, OpType


def make_config(num_stages: int, num_microbatches: int) -> GraphConfig:
    """代价都填 1，本卡用不到它们，只有长度约束要满足。"""
    return GraphConfig(
        num_stages=num_stages,
        num_microbatches=num_microbatches,
        cost_f=(1.0,) * num_stages,
        cost_b=(2.0,) * num_stages,
        cost_comm=(0.5,) * (num_stages - 1),
        num_layer_groups=num_stages,
    )


def spell(nodes) -> str:
    """把一个 stage 的节点列表写成 `F0 F1 BW0 …`，便于逐个核对次序。"""
    return " ".join(f"{node.op.name}{node.mb}" for node in nodes)


class TestValidateLaunchCounts(unittest.TestCase):
    def test_accepts_and_returns_a_tuple(self) -> None:
        got = validate_launch_counts(make_config(3, 8), [3, 2, 1])
        self.assertEqual(got, (3, 2, 1))
        self.assertIsInstance(got, tuple)

    def test_accepts_equal_neighbours(self) -> None:
        """**非增，不是严格递减**：截断会合法地造出相等项。"""
        self.assertEqual(validate_launch_counts(make_config(4, 2), [2, 2, 2, 1]), (2, 2, 2, 1))

    def test_accepts_single_stage(self) -> None:
        self.assertEqual(validate_launch_counts(make_config(1, 5), [1]), (1,))

    def test_rejects_wrong_length(self) -> None:
        for bad in ([3, 1], [4, 3, 2, 1], []):
            with self.subTest(launch=bad):
                with self.assertRaises(ValueError) as caught:
                    validate_launch_counts(make_config(3, 8), bad)
                self.assertIn("长度", str(caught.exception))

    def test_rejects_last_not_one(self) -> None:
        for bad in ([3, 2, 2], [2, 2, 2]):
            with self.subTest(launch=bad):
                with self.assertRaises(ValueError) as caught:
                    validate_launch_counts(make_config(3, 8), bad)
                self.assertIn("最后一段", str(caught.exception))

    def test_rejects_increasing(self) -> None:
        """哪怕只有一处上升也不行。"""
        for bad in ([1, 2, 1], [2, 3, 1], [1, 1, 2, 1]):
            with self.subTest(launch=bad):
                config = make_config(len(bad), 8)
                with self.assertRaises(ValueError) as caught:
                    validate_launch_counts(config, bad)
                self.assertIn("非增", str(caught.exception))

    def test_rejects_out_of_range(self) -> None:
        for bad in ([0, 0, 1], [9, 2, 1], [-1, 2, 1]):
            with self.subTest(launch=bad):
                with self.assertRaises(ValueError) as caught:
                    validate_launch_counts(make_config(3, 8), bad)
                self.assertIn("越界", str(caught.exception))

    def test_rejects_non_int(self) -> None:
        for bad in ([3.0, 2, 1], ["3", 2, 1], [True, 1]):
            with self.subTest(launch=bad):
                config = make_config(len(bad), 8)
                with self.assertRaises(ValueError) as caught:
                    validate_launch_counts(config, bad)
                self.assertIn("int", str(caught.exception))

    def test_error_names_the_offending_index(self) -> None:
        with self.assertRaises(ValueError) as caught:
            validate_launch_counts(make_config(3, 8), [9, 2, 1])
        self.assertIn("launch[0]", str(caught.exception))


class TestExpandSelfChecks(unittest.TestCase):
    """卡上列的自检：F/BW 各 m 个、F(j) 在 BW(j) 之前、三段长度对。"""

    CASES = ((1, 1), (1, 5), (2, 1), (2, 4), (3, 8), (4, 2), (4, 16), (8, 3))

    def each_case(self):
        for num_stages, num_microbatches in self.CASES:
            config = make_config(num_stages, num_microbatches)
            launch = tuple(
                min(num_stages - stage, num_microbatches) for stage in range(num_stages)
            )
            yield config, launch, expand_launch_counts(config, launch, "test")

    def test_forward_and_backward_counts(self) -> None:
        for config, _launch, plan in self.each_case():
            for stage, nodes in enumerate(plan.stages):
                with self.subTest(S=config.num_stages, m=config.num_microbatches, stage=stage):
                    forwards = [n for n in nodes if n.op is OpType.F]
                    backwards = [n for n in nodes if n.op is OpType.BW]
                    self.assertEqual(len(forwards), config.num_microbatches)
                    self.assertEqual(len(backwards), config.num_microbatches)
                    self.assertEqual(
                        sorted(n.mb for n in forwards), list(range(config.num_microbatches))
                    )
                    self.assertEqual(
                        sorted(n.mb for n in backwards), list(range(config.num_microbatches))
                    )

    def test_forward_precedes_backward_of_the_same_microbatch(self) -> None:
        for config, _launch, plan in self.each_case():
            for stage, nodes in enumerate(plan.stages):
                with self.subTest(S=config.num_stages, m=config.num_microbatches, stage=stage):
                    for mb in range(config.num_microbatches):
                        forward = next(
                            i for i, n in enumerate(nodes) if n.op is OpType.F and n.mb == mb
                        )
                        backward = next(
                            i for i, n in enumerate(nodes) if n.op is OpType.BW and n.mb == mb
                        )
                        self.assertLess(forward, backward)

    def test_segment_lengths(self) -> None:
        """预热 w 个 F、稳态 2(m-w) 个、收尾 w 个 BW。"""
        for config, launch, plan in self.each_case():
            for stage, nodes in enumerate(plan.stages):
                warmup = launch[stage] - 1
                remaining = config.num_microbatches - warmup
                with self.subTest(S=config.num_stages, m=config.num_microbatches, stage=stage):
                    self.assertEqual(len(nodes), 2 * config.num_microbatches)
                    head = nodes[:warmup]
                    body = nodes[warmup : warmup + 2 * remaining]
                    tail = nodes[warmup + 2 * remaining :]
                    self.assertTrue(all(n.op is OpType.F for n in head))
                    self.assertEqual([n.mb for n in head], list(range(warmup)))
                    self.assertEqual([n.op for n in body][0::2], [OpType.F] * remaining)
                    self.assertEqual([n.op for n in body][1::2], [OpType.BW] * remaining)
                    self.assertTrue(all(n.op is OpType.BW for n in tail))
                    self.assertEqual(len(tail), warmup)

    def test_stage_and_layer_group(self) -> None:
        """第一版非交错：`stage` 就是外层下标，`layer_group == stage`。"""
        for config, _launch, plan in self.each_case():
            self.assertEqual(len(plan.stages), config.num_stages)
            for stage, nodes in enumerate(plan.stages):
                for node in nodes:
                    self.assertEqual(node.stage, stage)
                    self.assertEqual(node.layer_group, stage)

    def test_pass_filled_fields_are_left_alone(self) -> None:
        """展开器只填四个字段，其余六个留给 pass。"""
        for _config, _launch, plan in self.each_case():
            for nodes in plan.stages:
                for node in nodes:
                    self.assertIsNone(node.recv_peer_stage)
                    self.assertIsNone(node.send_peer_stage)
                    self.assertIsNone(node.comm_peer_stage)
                    self.assertIsNone(node.comm_pair_id)
                    self.assertIsNone(node.start_time)
                    self.assertIsNone(node.end_time)

    def test_only_computation_nodes(self) -> None:
        """展开器不写通信节点，那是 pass 4 的事。"""
        for _config, _launch, plan in self.each_case():
            for nodes in plan.stages:
                for node in nodes:
                    self.assertTrue(node.op.is_computation(), node.op)


class TestExpandSegmentsByHand(unittest.TestCase):
    """卡上逐段核对的那两个例子，逐个节点写出来。"""

    def test_last_stage_has_no_warmup_and_no_cooldown(self) -> None:
        """r = S-1，N = 1，w = 0：稳态 m 次 F/BW 交替。"""
        config = make_config(3, 4)
        plan = expand_launch_counts(config, [3, 2, 1], "test")
        self.assertEqual(spell(plan.stages[2]), "F0 BW0 F1 BW1 F2 BW2 F3 BW3")

    def test_first_stage_of_three_with_eight_microbatches(self) -> None:
        """S=3、m=8、N=3、w=2：`F0 F1` 然后 `F2 BW0 / F3 BW1 / …`，末尾两个 BW。"""
        plan = expand_launch_counts(make_config(3, 8), [3, 2, 1], "test")
        self.assertEqual(
            spell(plan.stages[0]),
            "F0 F1 F2 BW0 F3 BW1 F4 BW2 F5 BW3 F6 BW4 F7 BW5 BW6 BW7",
        )

    def test_single_stage(self) -> None:
        plan = expand_launch_counts(make_config(1, 3), [1], "test")
        self.assertEqual(spell(plan.stages[0]), "F0 BW0 F1 BW1 F2 BW2")

    def test_truncated_boundary(self) -> None:
        """截断的边界：S=4、m=2，向量 {2,2,2,1}，展开后每段仍然 F/BW 各 2 个。"""
        plan = expand_launch_counts(make_config(4, 2), [2, 2, 2, 1], "test")
        self.assertEqual(
            [spell(nodes) for nodes in plan.stages],
            ["F0 F1 BW0 BW1", "F0 F1 BW0 BW1", "F0 F1 BW0 BW1", "F0 BW0 F1 BW1"],
        )


class TestExpandPlanHeader(unittest.TestCase):
    def test_header_fields(self) -> None:
        plan = expand_launch_counts(make_config(3, 8), [3, 2, 1], "1f1b(OneFOneBOptions())")
        self.assertEqual(plan.num_stages, 3)
        self.assertEqual(plan.num_microbatches, 8)
        self.assertEqual(plan.num_layer_groups, 3)
        self.assertEqual(plan.produced_by, "1f1b(OneFOneBOptions())")

    def test_produced_by_is_recorded_verbatim(self) -> None:
        """原样记下，不解析、不改写。"""
        plan = expand_launch_counts(make_config(1, 1), [1], "whatever I was given")
        self.assertEqual(plan.produced_by, "whatever I was given")

    def test_invalid_vector_is_rejected_before_anything_is_built(self) -> None:
        with self.assertRaises(ValueError):
            expand_launch_counts(make_config(3, 8), [1, 2, 1], "test")


if __name__ == "__main__":
    unittest.main()
