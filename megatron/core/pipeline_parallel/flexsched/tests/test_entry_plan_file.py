# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""入口脚本的 `--flexsched-plan-file` 那条路。

**这个文件能测到什么、测不到什么，先说清**（按 3.21：检查不能和它该把守的动作在同一次执行里
才算数，而这里**只**守得住前半段）：

* **本机测得到**：入口脚本的两个纯函数 —— `chosen_scheduler`（谁赢、什么组合要报错）和
  `build_schedule_plan`（读文件 → `manual_plan` 的 options → `build_plan` → 五道 pass）。
  它们不碰 torch，所以能直接调。
* **本机测不到**：那条命令真的跑起来。`main()` 要 torch 和两张卡。
  **端到端那一跑是 `examples/run_plan_file_two_stage.sh` + 真机**，不是这个文件。
  **别拿这里的绿当"命令行通了"的证据。**

入口脚本能在这里跑的理由，和一处要解释的手脚：

它模块体只有一句 `sys.path` 插入，重的 import 全在函数体里。**但那些函数用的是绝对路径**
`megatron.core.pipeline_parallel.flexsched`，而 `megatron/core/__init__.py` 第 3 行就
`import torch`——所以直接调会在本机炸。

于是这里**把已经 import 好的那几个真模块，按绝对名字也挂进 `sys.modules`**。
⚠️ **这不是"为了本机能测而假冒 torch"**（那条禁令针对的是 `transport.py` 那种 NCCL 语义）：
`flexsched` 和 `megatron.core.pipeline_parallel.flexsched` 是**同一批源文件**，这里挂进去的是
**同一个模块对象**，被测代码跑的是真实现。绕开的只有 `megatron/core/__init__.py` 那句
`import torch`，而它不是这几个函数的被测内容。

要是哪天这几个函数真的开始 import torch 那边的东西，这个别名**帮不上忙、测试会当场红**——
不会悄悄变绿。
"""

from __future__ import annotations

import importlib.util
import pathlib
import unittest

from flexsched import GraphConfig, read_plan

PACKAGE_DIR = pathlib.Path(__file__).resolve().parent.parent
ENTRY_PATH = PACKAGE_DIR / "examples" / "pretrain_gpt_flexsched.py"
SHIPPED_PLAN = PACKAGE_DIR / "examples" / "plans" / "two_stage_1f1b.jsonl"


def alias_package_under_its_absolute_name() -> list:
    """把真实的 `flexsched` 子树按 `megatron.core.pipeline_parallel.flexsched` 也挂一份。

    父层挂成**占位模块**（它们只是名字，不会被执行），叶子挂的是**真模块对象**。

    返回**本次新插进 `sys.modules` 的键**，调用方负责在用完之后删掉它们。
    ⚠️ **必须删**：`sys.modules` 是全局的，而 `test_skeleton` 有一条测试断言"导入 flexsched
    不该把 `megatron` 拉进来"——它读的是全局 `sys.modules`，所以这里留下的键会让**另一个
    文件里的测试**红。第一版就是这么红的（而且是"我这条测试污染了别人"，不是那条测试写错）。
    """
    import sys
    import types

    added = []

    import flexsched
    import flexsched.passes
    import flexsched.runtime
    import flexsched.runtime.dispatch
    import flexsched.runtime.program

    base = "megatron.core.pipeline_parallel"
    for name in ("megatron", "megatron.core", base):
        if name not in sys.modules:
            placeholder = types.ModuleType(name)
            placeholder.__path__ = []  # 当包看，这样子模块查找不去碰磁盘
            sys.modules[name] = placeholder
            added.append(name)
    real = {
        f"{base}.flexsched": flexsched,
        f"{base}.flexsched.passes": flexsched.passes,
        f"{base}.flexsched.runtime": flexsched.runtime,
        f"{base}.flexsched.runtime.dispatch": flexsched.runtime.dispatch,
        f"{base}.flexsched.runtime.program": flexsched.runtime.program,
    }
    for name, module in real.items():
        if name not in sys.modules:
            sys.modules[name] = module
            added.append(name)
    return added


def drop_aliases(names) -> None:
    import sys

    for name in names:
        sys.modules.pop(name, None)


class EntryScriptCase(unittest.TestCase):
    """需要入口脚本的测试都从这里继承：别名进来，用完**一定**删掉。"""

    def load_entry(self):
        added = alias_package_under_its_absolute_name()
        self.addCleanup(drop_aliases, added)
        spec = importlib.util.spec_from_file_location("flexsched_entry", ENTRY_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_the_aliases_do_not_outlive_the_test(self) -> None:
        """**这条测试在守上面那个 `addCleanup`。**

        别名漏在 `sys.modules` 里会让 `test_skeleton` 那条"导入 flexsched 不该拉进 megatron"
        红掉——而那种红看起来像是**别人的**测试坏了。
        """
        import sys

        self.load_entry()
        self.doCleanups()
        self.assertNotIn("megatron", sys.modules)


class Args:
    """`parse_and_validate_args` 返回的那个对象的替身，只有本脚本读的那几个字段。

    **这不是在假冒 torch 的行为**：入口脚本读的是普通属性，没有可以假错的语义。
    """

    def __init__(self, **over):
        self.flexsched_scheduler = None
        self.flexsched_launch = None
        self.flexsched_costs = None
        self.flexsched_plan_file = None
        self.pipeline_model_parallel_size = 2
        self.global_batch_size = 4
        self.micro_batch_size = 1
        self.data_parallel_size = 1
        for name, value in over.items():
            setattr(self, name, value)


class ShippedPlanTest(unittest.TestCase):
    """仓库里带的那份手写计划必须是真能用的——它是 `gpu` 那一跑的输入。"""

    def test_it_is_there_and_parses(self) -> None:
        self.assertTrue(SHIPPED_PLAN.is_file(), f"缺少示例计划：{SHIPPED_PLAN}")
        plan = read_plan(SHIPPED_PLAN)
        self.assertEqual((plan.num_stages, plan.num_microbatches), (2, 4))

    def test_it_keeps_its_own_produced_by(self) -> None:
        """手写计划的出处是写它的人，`manual_plan` 不覆盖它。"""
        self.assertIn("hand-written", read_plan(SHIPPED_PLAN).produced_by)


class ChosenSchedulerTest(EntryScriptCase):
    """谁赢，以及哪些组合必须报错。"""

    def setUp(self) -> None:
        self.entry = self.load_entry()

    def test_no_flags_means_the_default(self) -> None:
        self.assertEqual(self.entry.chosen_scheduler(Args()), self.entry.DEFAULT_SCHEDULER)

    def test_a_plan_file_selects_manual_plan(self) -> None:
        got = self.entry.chosen_scheduler(Args(flexsched_plan_file=str(SHIPPED_PLAN)))
        self.assertEqual(got, "manual_plan")

    def test_a_plan_file_plus_an_explicit_other_scheduler_is_refused(self) -> None:
        """两个都给，说明用户以为其中一个生效。**静默挑一个比报错坏。**"""
        args = Args(flexsched_plan_file=str(SHIPPED_PLAN), flexsched_scheduler="h1f1b")
        with self.assertRaises(ValueError) as caught:
            self.entry.chosen_scheduler(args)
        self.assertIn("manual_plan", str(caught.exception))

    def test_a_plan_file_plus_manual_plan_spelled_out_is_fine(self) -> None:
        """显式写 `manual_plan` 不算矛盾——它说的就是同一件事。"""
        args = Args(flexsched_plan_file=str(SHIPPED_PLAN), flexsched_scheduler="manual_plan")
        self.assertEqual(self.entry.chosen_scheduler(args), "manual_plan")

    def test_manual_plan_without_a_file_is_refused(self) -> None:
        """点名 `manual_plan` 却不给文件：报错要指出去哪儿给，而不是抱怨缺字段。"""
        with self.assertRaises(ValueError) as caught:
            self.entry.chosen_scheduler(Args(flexsched_scheduler="manual_plan"))
        self.assertIn("--flexsched-plan-file", str(caught.exception))


class BuildFromAPlanFileTest(EntryScriptCase):
    """读文件 → options → `build_plan` → 五道 pass，整条接起来。"""

    def setUp(self) -> None:
        self.entry = self.load_entry()
        self.args = Args(
            flexsched_plan_file=str(SHIPPED_PLAN), flexsched_costs="1.0,2.0,0.5"
        )

    def test_costs_are_accepted_on_this_route_and_reach_the_timing_model(self) -> None:
        """`manual_plan` 的 `cost_fields` 是空的，但 **pass 4 要代价算时间**。

        不放开的话这条路的时间全是 0，而"比较两种排法的 makespan"正是手写计划的用处之一。
        """
        config = self.entry.build_graph_config(self.args)
        self.assertEqual(config.cost_f, (1.0, 1.0))
        self.assertEqual(config.cost_b, (2.0, 2.0))
        self.assertEqual(config.cost_comm, (0.5,))

    def test_costs_may_also_be_omitted(self) -> None:
        """不给代价也能跑，只是时间无意义——这条路上代价是可选的。"""
        config = self.entry.build_graph_config(Args(flexsched_plan_file=str(SHIPPED_PLAN)))
        self.assertEqual(config.cost_f, (0.0, 0.0))

    def test_the_whole_route_produces_a_finished_plan(self) -> None:
        config = self.entry.build_graph_config(self.args)
        plan = self.entry.build_schedule_plan(self.args, config)
        self.assertIn("hand-written", plan.produced_by)
        for stage, nodes in enumerate(plan.stages):
            self.assertTrue(nodes)
            for node in nodes:
                self.assertIsNotNone(node.start_time, f"stage {stage} 的 {node} 没时间")
            self.assertTrue(any(node.op.is_communication() for node in nodes))
        makespan = max(node.end_time for nodes in plan.stages for node in nodes)
        self.assertEqual(makespan, 17.0)

    def test_the_runtime_can_build_a_program_from_it(self) -> None:
        """最后一步：运行时真的拿得到动作串（真机上执行的就是它）。"""
        from flexsched.runtime.program import build_stage_program

        config = self.entry.build_graph_config(self.args)
        plan = self.entry.build_schedule_plan(self.args, config)
        for stage in range(plan.num_stages):
            program = build_stage_program(plan, stage)
            self.assertTrue(program.actions)
            self.assertEqual(program.forward_order, (0, 1, 2, 3))

    def test_a_plan_that_disagrees_with_the_run_is_refused(self) -> None:
        """计划说 2 段，而这一次运行是 3 段：必须报错，不许偷偷用其中一个。"""
        args = Args(
            flexsched_plan_file=str(SHIPPED_PLAN),
            pipeline_model_parallel_size=3,
            flexsched_costs="1.0,2.0,0.5,0.5",
        )
        config = self.entry.build_graph_config(args)
        with self.assertRaises(Exception) as caught:
            self.entry.build_schedule_plan(args, config)
        self.assertNotIsInstance(caught.exception, AssertionError)


class CostsAreAcceptedOnEveryRouteTest(EntryScriptCase):
    """**代价一律可给；声明了 `cost_fields` 的调度器必须给。**

    这一组钉的是**改了什么、没改什么**。原来的口径是"声明 `cost_fields = ()` 就不许给代价"，
    于是五个调度器里那四个算出的时间**全是 0**——pass 4 在那些路上等于没跑。那条检查把
    "调度器读哪些代价去**产出**计划"和"pass 4 要代价去**给计划算时间**"合成了一个问题。
    """

    def setUp(self) -> None:
        self.entry = self.load_entry()

    def test_1f1b_now_accepts_costs(self) -> None:
        """⚠️ **这一条原来是反的**（`test_1f1b_still_refuses_costs`，断言它报错）。

        现在它必须收下，而且代价要真的进 `GraphConfig`——否则就只是"不报错"而已。
        """
        config = self.entry.build_graph_config(Args(flexsched_costs="1.0,2.0,0.5"))
        self.assertEqual(config.cost_f, (1.0, 1.0))
        self.assertEqual(config.cost_b, (2.0, 2.0))
        self.assertEqual(config.cost_comm, (0.5,))

    def test_every_route_accepts_them(self) -> None:
        for name in ("1f1b", "eager_1f1b", "manual_launch", "h1f1b"):
            with self.subTest(scheduler=name):
                args = Args(flexsched_scheduler=name, flexsched_costs="1.0,2.0,0.5")
                config = self.entry.build_graph_config(args)
                self.assertEqual(config.cost_f, (1.0, 1.0))

    def test_giving_costs_makes_the_times_stop_being_zero(self) -> None:
        """**这就是那条检查错在哪的证据**，端到端量的。

        不给代价 → 每个 `end_time` 都是 0.0，于是"比较两种排法的 makespan"毫无意义。
        给了代价 → 时间散开。
        """

        def end_times(costs):
            args = Args(flexsched_costs=costs)
            config = self.entry.build_graph_config(args)
            plan = self.entry.build_schedule_plan(args, config)
            return {node.end_time for nodes in plan.stages for node in nodes}

        self.assertEqual(end_times(None), {0.0}, "不给代价时时间本来就该全是 0")
        spread = end_times("1.0,2.0,0.5")
        self.assertNotEqual(spread, {0.0})
        self.assertGreater(len(spread), 1, f"时间没散开：{sorted(spread)}")
        self.assertGreater(max(spread), 0.0)

    def test_omitting_them_is_still_allowed(self) -> None:
        """**这一条钉的是没改什么**：代价仍然可选，不给照样建得出计划。"""
        args = Args()
        config = self.entry.build_graph_config(args)
        self.assertEqual(config.cost_f, (0.0, 0.0))
        plan = self.entry.build_schedule_plan(args, config)
        self.assertEqual(plan.num_stages, 2)

    def test_h1f1b_still_requires_costs(self) -> None:
        """**这一条一个字没动**：声明了 `cost_fields` 的仍然必须给。

        `h1f1b` 拿代价算 δ（`δ_i = 1 + ⌈2·c_i/(f+b)⌉`），不给它就只能瞎猜。
        """
        with self.assertRaises(ValueError) as caught:
            self.entry.build_graph_config(Args(flexsched_scheduler="h1f1b"))
        self.assertIn("--flexsched-costs", str(caught.exception))

    def test_h1f1b_builds_when_they_are_given(self) -> None:
        args = Args(flexsched_scheduler="h1f1b", flexsched_costs="1.0,2.0,0.5")
        config = self.entry.build_graph_config(args)
        plan = self.entry.build_schedule_plan(args, config)
        self.assertEqual(plan.num_stages, 2)

    def test_the_wrong_number_of_costs_is_still_refused(self) -> None:
        """代价个数要 2 + (S-1)。放开"能不能给"不等于放开"给几个"。"""
        with self.assertRaises(ValueError) as caught:
            self.entry.build_graph_config(Args(flexsched_costs="1.0,2.0"))
        self.assertIn("--flexsched-costs", str(caught.exception))

    def test_1f1b_still_builds(self) -> None:
        args = Args()
        config = self.entry.build_graph_config(args)
        plan = self.entry.build_schedule_plan(args, config)
        self.assertEqual(plan.num_stages, 2)


if __name__ == "__main__":
    unittest.main()
