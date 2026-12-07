# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`run_passes`：五个 pass 串起来，而且**没有任何关掉检查的开关**（决策表 4.7）。"""

from __future__ import annotations

import inspect
import unittest

import plan_fixtures as fx
from flexsched.graph import OpType
from flexsched.passes import run_passes
from flexsched.passes.errors import (
    CommDeadlockError,
    DependencyCycleError,
    PlanValidationError,
)
from flexsched.plan_io import plan_from_jsonl, plan_to_jsonl

SHAPES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


class RunPassesTest(unittest.TestCase):
    def test_every_shape_goes_through(self):
        for num_stages, num_microbatches in SHAPES:
            with self.subTest(num_stages=num_stages, num_microbatches=num_microbatches):
                plan = fx.one_f_one_b_plan(num_stages, num_microbatches)
                self.assertIs(run_passes(plan, fx.config_for(plan)), plan)
                for stage, nodes in enumerate(plan.stages):
                    for node in nodes:
                        # 顺序改成"先插收发、再算时间"之后（决策表 4.12），
                        # **通信节点也有时间**。
                        self.assertIsNotNone(node.start_time)
                        self.assertIsNotNone(node.end_time)
                        self.assertGreater(node.end_time, node.start_time)
                        if not node.op.is_computation():
                            self.assertIsNotNone(node.comm_pair_id)
                            self.assertIsNotNone(node.comm_peer_stage)
                            self.assertNotEqual(node.comm_peer_stage, stage)

    def test_the_result_survives_a_jsonl_round_trip(self):
        # 跑完 pass 的计划要能落盘、读回来还一样（plan_io 是 design 的，这里只验证
        # pass 填出来的字段没有超出它认得的范围）。
        plan = fx.one_f_one_b_plan(4, 4)
        run_passes(plan, fx.config_for(plan))
        text = plan_to_jsonl(plan)
        self.assertEqual(plan_from_jsonl(text), plan)

    def test_the_pass_order_is_the_one_the_decision_table_fixed(self):
        # 决策表 4.12：pre_validate → add_peer_stage → insert_comm_nodes → add_time
        # → validate_comm。这里按调用先后记一笔，谁改顺序都会看到这条。
        called = []
        import flexsched.passes.run as run_module

        originals = {}
        for name in (
            "pre_validate",
            "add_peer_stage",
            "insert_comm_nodes",
            "add_time",
            "validate_comm",
        ):
            originals[name] = getattr(run_module, name)

        def record(name):
            def wrapper(*args, **kwargs):
                called.append(name)
                return originals[name](*args, **kwargs)

            return wrapper

        for name in originals:
            setattr(run_module, name, record(name))
        try:
            plan = fx.one_f_one_b_plan(2, 2)
            run_module.run_passes(plan, fx.config_for(plan))
        finally:
            for name, original in originals.items():
                setattr(run_module, name, original)

        self.assertEqual(
            called,
            [
                "pre_validate",
                "add_peer_stage",
                "insert_comm_nodes",
                "add_time",
                "validate_comm",
            ],
        )

    def test_stalling_on_dependencies_and_on_communication_are_told_apart(self):
        """"扫不动"的根因分两种，异常类型要分得清。

        `add_time` 排在插收发节点之后，于是一个卡住的计算节点**看起来**是卡在它前面那个
        `RECV_*` 上。所以类型不能按"队首是计算还是通信"来判，而是按"把通信节点摘掉还走不
        走得通"：走不通是依赖环（本 pass 的职责），走得通是收发配不上（pass 5 的职责）。
        """
        cycle = fx.cycle_plan()
        with self.assertRaises(DependencyCycleError) as caught:
            run_passes(cycle, fx.config_for(cycle))
        self.assertIn("依赖有环", str(caught.exception))

        reordered = fx.one_f_one_b_plan(2, 2)
        reordered.stages[1] = [
            fx.find(reordered, 1, OpType.F, 1),
            fx.find(reordered, 1, OpType.F, 0),
            fx.find(reordered, 1, OpType.BW, 0),
            fx.find(reordered, 1, OpType.BW, 1),
        ]
        with self.assertRaises(CommDeadlockError) as caught:
            run_passes(reordered, fx.config_for(reordered))
        self.assertIn("不是依赖环", str(caught.exception))

    def test_no_switch_to_turn_the_checker_off(self):
        # 决策表 4.7：不许有 validate=False 这类开关。签名只认计划和 config。
        parameters = list(inspect.signature(run_passes).parameters)
        self.assertEqual(parameters, ["plan", "config"])

    def test_a_half_finished_plan_never_comes_back(self):
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[0].remove(fx.find(plan, 0, OpType.BW, 1))
        with self.assertRaises(PlanValidationError):
            run_passes(plan, fx.config_for(plan))

    def test_each_pass_still_guards_its_own_counterexample(self):
        # 两类反例经由 run_passes 时，抛的还是各自那个 pass 的异常类型。
        wrong_stage = fx.one_f_one_b_plan(2, 2)
        wrong_stage.stages[1][0].stage = 0
        with self.assertRaises(PlanValidationError):
            run_passes(wrong_stage, fx.config_for(wrong_stage))

        cycle = fx.cycle_plan()
        with self.assertRaises(DependencyCycleError):
            run_passes(cycle, fx.config_for(cycle))

    def test_a_reordered_stage_is_caught_as_a_communication_deadlock(self):
        """stage 1 把两个微批的前向排反：pass 3 走得通，pass 5 判死锁。

        这不是假阳性：stage 0 先发 mb0 的激活并等它配上，stage 1 先挂 mb1 的接收并等
        它配上，两个批里没有一对对得上。它和 `fx.cycle_plan()` 的区别正好说明两个
        检查器各管一段 —— 一个管依赖，一个管收发。
        """
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[1] = [
            fx.find(plan, 1, OpType.F, 1),
            fx.find(plan, 1, OpType.F, 0),
            fx.find(plan, 1, OpType.BW, 0),
            fx.find(plan, 1, OpType.BW, 1),
        ]
        with self.assertRaises(CommDeadlockError):
            run_passes(plan, fx.config_for(plan))


if __name__ == "__main__":
    unittest.main()
