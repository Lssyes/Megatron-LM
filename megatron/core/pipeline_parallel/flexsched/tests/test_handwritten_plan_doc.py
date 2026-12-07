# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`docs/手写计划.md` 里每一段 jsonl 都真的跑一遍。

**这个文件存在的理由**：那份文档的全部价值是"照着做就能跑"。文档里的代码块**不会因为过时而
报错**——所以一份没人执行的文档，过几个月就是一份看着像对的说明。

**代码块是从文档里提取的，测试里没有第二份拷贝。** 抄一份就成了"两份独立推导"（4.20 的形状），
而文档和测试跑偏的时候，**错的那一份总是文档**：测试会红，文档不会。

## 文档里的约定

* ```` ```jsonl ```` —— 一份完整的计划，必须**解析通过、过完五道 pass、每个 stage 都能
  建出 `StageProgram`**；
* ```` ```jsonl-rejected ```` —— 一份写错的计划，必须**被拒**，而且**它的报错第一行必须
  逐字出现在文档里**（文档用一个 ```` ```text ```` 块把报错抄出来给读者看，这里断言那份抄录
  和真实报错一致）。

最后那一条是这个文件里最值钱的断言：它让文档里引用的报错**不可能悄悄过时**。

## config 从哪来

规模（`num_stages` / `num_microbatches` / `num_layer_groups`）从每份计划自己的 header 现读，
代价固定用 `cost_f=1.0`、`cost_b=2.0`、`cost_comm=0.5`。**文档第 4 节指过来，说以本文件为准**
——所以这组数只有这一份定义。
"""

from __future__ import annotations

import pathlib
import unittest

from flexsched import GraphConfig, build_options, build_plan, plan_from_jsonl
from flexsched.passes import run_passes
from flexsched.runtime.program import build_stage_program

#: 验证文档时用的代价。文档第 4 节声明以这里为准。
COST_F = 1.0
COST_B = 2.0
COST_COMM = 0.5

DOC_PATH = (
    pathlib.Path(__file__).resolve().parent.parent / "docs" / "手写计划.md"
)


def read_doc() -> str:
    return DOC_PATH.read_text(encoding="utf-8")


def fenced_blocks(text: str, info: str) -> list:
    """文档里所有 ```<info> 代码块的内容，按出现顺序。

    手写的扫描，不用正则：围栏信息串要**完全等于** `info`，这样 ```jsonl 不会把
    ```jsonl-rejected 一起收进来。
    """
    blocks = []
    current = None
    for line in text.splitlines():
        if line.startswith("```"):
            tag = line[3:].strip()
            if current is None and tag == info:
                current = []
            elif current is not None and tag == "":
                blocks.append("\n".join(current))
                current = None
            elif current is not None:
                # 块内又出现围栏：文档写坏了，早点炸掉比默默吞掉好。
                raise AssertionError(f"文档里有没闭合的 ```{info} 块")
        elif current is not None:
            current.append(line)
    if current is not None:
        raise AssertionError(f"文档里有没闭合的 ```{info} 块")
    return blocks


def config_for(plan) -> GraphConfig:
    """按一份计划的 header 搭 config。"""
    return GraphConfig(
        num_stages=plan.num_stages,
        num_microbatches=plan.num_microbatches,
        num_layer_groups=plan.num_layer_groups,
        cost_f=(COST_F,) * plan.num_stages,
        cost_b=(COST_B,) * plan.num_stages,
        cost_comm=(COST_COMM,) * (plan.num_stages - 1),
    )


class TheDocExistsAndHasBlocksTest(unittest.TestCase):
    """**先证这把扫帚不是空的。**

    下面几组都是"对提取出来的块逐个断言"。提取要是坏了（围栏约定改了、文件改名了），
    循环就会扫 0 个块，**而扫 0 个块的循环是绿的**（决策表 3.10）。
    """

    def test_the_doc_is_there(self) -> None:
        self.assertTrue(DOC_PATH.is_file(), f"找不到文档：{DOC_PATH}")

    def test_there_are_good_blocks(self) -> None:
        blocks = fenced_blocks(read_doc(), "jsonl")
        self.assertGreaterEqual(len(blocks), 2, "文档里至少该有两份能跑的完整计划")

    def test_there_are_rejected_blocks(self) -> None:
        blocks = fenced_blocks(read_doc(), "jsonl-rejected")
        self.assertGreaterEqual(len(blocks), 4, "文档里至少该有四份写错的计划")

    def test_the_two_tags_do_not_overlap(self) -> None:
        """``jsonl`` 不许把 ``jsonl-rejected`` 的内容一起收进来——否则好块里混进坏块，
        而那种混入会让"能跑"那组测试在一份**写错**的计划上通过。"""
        good = fenced_blocks(read_doc(), "jsonl")
        bad = fenced_blocks(read_doc(), "jsonl-rejected")
        self.assertEqual(set(good) & set(bad), set())


class EveryGoodBlockRunsTest(unittest.TestCase):
    """```jsonl 的每一块：解析 → `manual_plan` → 五道 pass → 每个 stage 建程序。"""

    def test_each_block_parses_passes_and_builds(self) -> None:
        for index, block in enumerate(fenced_blocks(read_doc(), "jsonl")):
            with self.subTest(block=index, head=block.splitlines()[0][:60]):
                plan = plan_from_jsonl(block)
                config = config_for(plan)
                # 走一遍文档第 4 节写的那条路，`manual_plan` 这一步包括在内。
                plan = build_plan(
                    "manual_plan", config, build_options("manual_plan", {"plan": plan})
                )
                plan = run_passes(plan, config)

                # pass 4 跑过了：每个节点都有时间。
                for stage, nodes in enumerate(plan.stages):
                    self.assertTrue(nodes, f"stage {stage} 是空的")
                    for node in nodes:
                        self.assertIsNotNone(node.start_time, f"{node} 没有 start_time")
                        self.assertIsNotNone(node.end_time, f"{node} 没有 end_time")

                # pass 3 跑过了：除了单段，每段都该有收或发。
                if plan.num_stages > 1:
                    for stage, nodes in enumerate(plan.stages):
                        self.assertTrue(
                            any(node.op.is_communication() for node in nodes),
                            f"stage {stage} 一个通信节点都没有",
                        )

                # 运行时拿得到一份动作串。
                for stage in range(plan.num_stages):
                    program = build_stage_program(plan, stage)
                    self.assertTrue(program.actions)

    def test_the_first_block_matches_the_numbers_the_doc_quotes(self) -> None:
        """文档第 5 节把第一份计划过完 pass 的顺序和 makespan 都抄了出来，这里对一遍。

        **只对文档明确声称的那几个数**：节点顺序、`F0` 在两段上的开始时刻（那 0.5 的差就是
        文档用来解释"链路代价出现在消费者的等待上"的证据）、以及 makespan 10.0。
        """
        block = fenced_blocks(read_doc(), "jsonl")[0]
        plan = plan_from_jsonl(block)
        config = config_for(plan)
        plan = run_passes(plan, config)

        spelled = {
            stage: [f"{node.op.name}{node.mb}@{node.start_time}" for node in nodes]
            for stage, nodes in enumerate(plan.stages)
        }
        self.assertEqual(
            spelled[0],
            ["F0@0.0", "SEND_ACT0@1.0", "F1@1.0", "SEND_ACT1@2.0",
             "RECV_GRAD0@2.0", "BW0@5.0", "RECV_GRAD1@7.0", "BW1@8.0"],
        )
        self.assertEqual(
            spelled[1],
            ["RECV_ACT0@0.0", "F0@1.5", "BW0@2.5", "SEND_GRAD0@4.5",
             "RECV_ACT1@4.5", "F1@4.5", "BW1@5.5", "SEND_GRAD1@7.5"],
        )
        makespan = max(node.end_time for nodes in plan.stages for node in nodes)
        self.assertEqual(makespan, 10.0)

        # 文档第 5 节那一段和 7.x 的报错一样是抄出来给人看的，所以也逐字核。
        document = read_doc()
        for stage in (0, 1):
            self.assertIn("  ".join(spelled[stage]), document)

    def test_the_makespan_table_in_section_six(self) -> None:
        """第 6 节那张表写了 1F1B 14.0、预热更深 13.0。后者是文档里的第二份计划。

        前者文档里没有给 jsonl（只给了数），所以这里就地排一份 1F1B 来对——**这一份是测试
        自己的夹具，不是文档内容**，所以不违反"不另抄一份"：它要钉的是那张表里的 14.0。
        """
        deeper = plan_from_jsonl(fenced_blocks(read_doc(), "jsonl")[1])
        config = config_for(deeper)
        self.assertEqual((config.num_stages, config.num_microbatches), (2, 3))
        deeper = run_passes(deeper, config)
        deeper_makespan = max(n.end_time for st in deeper.stages for n in st)
        self.assertEqual(deeper_makespan, 13.0)
        self.assertIn("| 上面这个（预热 3 个） | 13.0 |", read_doc())
        self.assertIn("| 1F1B（stage 0 预热 2 个） | 14.0 |", read_doc())

        one_f_one_b = _one_f_one_b_jsonl(num_stages=2, num_microbatches=3)
        plan = run_passes(plan_from_jsonl(one_f_one_b), config_for(plan_from_jsonl(one_f_one_b)))
        self.assertEqual(max(n.end_time for st in plan.stages for n in st), 14.0)
        self.assertLess(deeper_makespan, 14.0)


class EveryRejectedBlockIsRejectedTest(unittest.TestCase):
    """```jsonl-rejected 的每一块：必须被拒，而且**报错原文必须在文档里**。"""

    def run_block(self, block: str) -> None:
        plan = plan_from_jsonl(block)
        run_passes(plan, config_for(plan))

    def test_each_block_is_refused(self) -> None:
        for index, block in enumerate(fenced_blocks(read_doc(), "jsonl-rejected")):
            with self.subTest(block=index, head=block.splitlines()[0][:60]):
                with self.assertRaises(Exception) as caught:
                    self.run_block(block)
                self.assertNotIsInstance(
                    caught.exception, AssertionError, "断言失败不算'被拒'"
                )

    def test_the_doc_quotes_the_real_message(self) -> None:
        """**这一条让文档里的报错不可能悄悄过时。**

        报错消息哪天改了措辞，这里就红，然后文档被改对。没有这一条，文档里的报错会慢慢变成
        一份"看着像对的"抄录——而读者会拿它去对自己屏幕上的输出。
        """
        document = read_doc()
        for index, block in enumerate(fenced_blocks(read_doc(), "jsonl-rejected")):
            with self.subTest(block=index, head=block.splitlines()[0][:60]):
                try:
                    self.run_block(block)
                except Exception as exc:  # noqa: BLE001
                    first_line = str(exc).splitlines()[0]
                else:
                    self.fail("这一块应当被拒")
                self.assertIn(
                    first_line,
                    document,
                    f"文档没有逐字引用这个报错：\n{first_line}",
                )


def _one_f_one_b_jsonl(num_stages: int, num_microbatches: int) -> str:
    """**测试自己的夹具**：按 1F1B 排一份只有计算节点的计划。

    用来钉文档第 6 节那张表里的 14.0——那一行文档只给了数、没给 jsonl。
    """
    import json

    nulls = {
        name: None
        for name in (
            "recv_peer_stage",
            "send_peer_stage",
            "comm_peer_stage",
            "comm_pair_id",
            "start_time",
            "end_time",
        )
    }
    lines = [
        json.dumps(
            {
                "num_stages": num_stages,
                "num_microbatches": num_microbatches,
                "num_layer_groups": num_stages,
                "produced_by": "test fixture: 1f1b",
            }
        )
    ]
    for stage in range(num_stages):
        warmup = min(num_stages - stage, num_microbatches)
        order = [("F", mb) for mb in range(warmup)]
        done = 0
        for mb in range(warmup, num_microbatches):
            order.append(("BW", done))
            done += 1
            order.append(("F", mb))
        while done < num_microbatches:
            order.append(("BW", done))
            done += 1
        for op, mb in order:
            node = {"op": op, "stage": stage, "mb": mb, "layer_group": stage}
            node.update(nulls)
            lines.append(json.dumps(node))
    return "\n".join(lines)


if __name__ == "__main__":
    unittest.main()
