# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`run_passes`：五个 pass 串起来，而且**没有任何关掉检查的开关**（决策表 4.7）。"""

from __future__ import annotations

import inspect
import unittest

import plan_fixtures as fx
from flexsched.graph import OpType
from flexsched.passes import run_passes
from flexsched.passes.errors import DependencyCycleError, PlanValidationError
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
                        # **通信节点也有时间**；非阻塞之后它们的时长是 0（12.3c 第 3 条）。
                        self.assertIsNotNone(node.start_time)
                        self.assertIsNotNone(node.end_time)
                        if node.op.is_computation():
                            self.assertGreater(node.end_time, node.start_time)
                        else:
                            self.assertEqual(node.end_time, node.start_time)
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

    def test_a_cycle_through_a_communication_edge_is_called_a_deadlock(self):
        """环上有通信边时，报错要**明说这份计划会死锁**，并指出那条边。

        手写流水线调度方案的人撞上的就是死锁；"依赖图上有环"是机器的说法。异常类型只有
        `DependencyCycleError` 一个（原来那个 `CommDeadlockError` 已删：永不被抛出的异常
        类是陷阱），**可读性靠消息补回来**。
        """
        cycle = fx.cycle_plan()
        with self.assertRaises(DependencyCycleError) as caught:
            run_passes(cycle, fx.config_for(cycle))
        message = str(caught.exception)
        self.assertIn("这份计划会死锁", message)
        self.assertIn("环上的通信边：", message)
        # 那条边要说出 comm_pair_id 和两端分别是谁。
        self.assertIn("comm_pair_id=0", message)
        self.assertIn("收这端是 stage 0", message)
        self.assertIn("发那端是 stage 1", message)
        self.assertIn("op=RECV_GRAD", message)
        self.assertIn("op=SEND_GRAD", message)
        # 环本身也走一圈列出来。
        self.assertIn("互等的环（按 stage 走一圈）：", message)
        self.assertIn("stage 0 → stage 1", message)
        self.assertIn("stage 1 → stage 0", message)

    def test_a_reordered_stage_is_no_longer_a_deadlock(self):
        """阻塞模型下判通信死锁的那份"把两个微批的前向排反"的计划，现在应当通过。

        它当初卡在"stage 0 先发 mb0 的激活并等整批配上、stage 1 先挂 mb1 的接收并等整批
        配上"。非阻塞之后两边的 post 都不阻塞，各自走到消费点时数据已经在路上。
        """
        plan = fx.one_f_one_b_plan(2, 2)
        plan.stages[1] = [
            fx.find(plan, 1, OpType.F, 1),
            fx.find(plan, 1, OpType.F, 0),
            fx.find(plan, 1, OpType.BW, 0),
            fx.find(plan, 1, OpType.BW, 1),
        ]
        self.assertIs(run_passes(plan, fx.config_for(plan)), plan)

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

if __name__ == "__main__":
    unittest.main()
