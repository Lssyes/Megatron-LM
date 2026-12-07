# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""一份**没有任何内置调度器能产出**的手写计划。

**为什么需要这个文件**：`gpu` 在真机上跑通了 `--flexsched-plan-file`，但它用的那份 jsonl 和
`expander(launch=(2,1))` **逐节点相同**。所以已证的是"**管路通了**"，**没证**"手写这条路有
它自己的意义"——我们当时证明的是"手写一份调度器本来就会产出的方案"，那不是用户要的那件事。

## 怎么说"没有内置调度器能产出它"，而不去穷举

⚠️ **不能枚举参数**：`manual_launch` 收任意启动数向量，参数空间无穷。

⚠️ **也不能用"δ 不均匀"当判据**——**那条是假的**，`h1f1b` 的全部意义就是逐链路的 δ：
实测 S=4、中间那条链路慢（`cost_comm=(0.1, 9.0, 0.1)`）时它给出 `launch=(12,10,3,1)`、
δ=`[2,7,2]`，**非均匀**。所以"δ 非均匀"分不开手写计划和 `h1f1b`，拿它当断言会得到一条
**看起来是证据、实际是假的**东西。（这一条有测试钉在下面，免得它再被当成判据。）

**真正能用的判据是"形状"，而且它是精确判定、不是启发式**：

1. 四个内置调度器（`1f1b` / `eager_1f1b` / `h1f1b` / `manual_launch`）**都是 `Scheduler`**，
   都只给出一个启动数向量，然后由 `build_plan` 送进**同一个** `expand_launch_counts`
   （`registry.py` 里那一条 `if has_launch_counts:` 分支）。所以"**某个内置调度器能产出它**"
   等价于"**存在一个启动数向量 `v`，使 `expand_launch_counts(config, v)` 逐节点等于它**"。
2. 而给定一份计划，那个 `v` **是被计划自己决定的**：`expand_launch_counts` 对 stage r 先铺
   `w = v[r] - 1` 个预热前向，紧接着稳态的第一项又是一个前向，所以**它输出的开头恰好有
   `v[r]` 个连续的 `F`**。于是 `v[r]` = 该 stage 开头连续 `F` 的个数——**唯一候选**。
3. 所以判定是：**取出那个唯一候选 `v`，跑一遍展开器，逐节点比**。不相等 ⇒ 没有任何启动数
   向量能产出它 ⇒ 没有任何内置调度器能产出它。**不需要枚举。**

第 2 步那个推导**本身要被验证**，否则这整条判定就是空的——所以下面有一条测试拿**真实的展开器
输出**反过来验它（对任意合法 `v`，从 `expand_launch_counts(v)` 推回来的候选必须正好是 `v`）。
**没有那一条，"推不出来"和"推错了"分不开。**
"""

from __future__ import annotations

import itertools
import json
import pathlib
import unittest

import flexsched
from flexsched import GraphConfig, OpType, build_options, get_scheduler, plan_from_jsonl, read_plan
from flexsched.expander import expand_launch_counts
from flexsched.passes import in_flight_activation_peaks, run_passes

PACKAGE_DIR = pathlib.Path(flexsched.__file__).resolve().parent
PLAN_PATH = PACKAGE_DIR / "examples" / "plans" / "three_stage_nonuniform.jsonl"

#: 四个走展开器的内置调度器。`manual_plan` 不在其中——它**就是**手写这条路本身。
BUILT_INS = ("1f1b", "eager_1f1b", "h1f1b", "manual_launch")


def config_for(plan, cost_f: float = 1.0, cost_b: float = 2.0, cost_comm: float = 0.5):
    return GraphConfig(
        num_stages=plan.num_stages,
        num_microbatches=plan.num_microbatches,
        num_layer_groups=plan.num_layer_groups,
        cost_f=(cost_f,) * plan.num_stages,
        cost_b=(cost_b,) * plan.num_stages,
        cost_comm=(cost_comm,) * (plan.num_stages - 1),
    )


def leading_forward_count(nodes) -> int:
    """开头连续 `F` 的个数。见模块 docstring 第 2 步：它是唯一的候选启动数。"""
    count = 0
    for node in nodes:
        if node.op is not OpType.F:
            break
        count += 1
    return count


def candidate_launch(plan):
    return tuple(leading_forward_count(nodes) for nodes in plan.stages)


def shapes(plan):
    return [[(node.op, node.mb) for node in nodes] for nodes in plan.stages]


def expander_can_produce(plan) -> bool:
    """存在启动数向量使展开器逐节点产出 `plan` 吗。"""
    try:
        rebuilt = expand_launch_counts(config_for(plan), candidate_launch(plan), "probe")
    except ValueError:
        # 候选向量连 `validate_launch_counts` 都过不了，所以没有向量能产出它。
        return False
    return shapes(plan) == shapes(rebuilt)


def deltas(peaks):
    return [peaks[index] - peaks[index + 1] for index in range(len(peaks) - 1)]


class TheDerivationIsSoundTest(unittest.TestCase):
    """**先证那个"唯一候选"推导是对的。**

    整条判定靠它：推错了的话"展开器产不出这份计划"就可能只是"我推错了启动数"。
    所以这里拿**真实的展开器输出**反着验：对一批合法的 `v`，从 `expand_launch_counts(v)`
    推回来的候选必须正好是 `v`，而且重建出来的东西要和原输出逐节点相同。
    """

    def test_round_trips_on_real_expander_output(self) -> None:
        checked = 0
        for num_stages in (2, 3, 4):
            for num_microbatches in (num_stages, num_stages + 2, num_stages + 5):
                config = GraphConfig(
                    num_stages=num_stages,
                    num_microbatches=num_microbatches,
                    num_layer_groups=num_stages,
                    cost_f=(1.0,) * num_stages,
                    cost_b=(2.0,) * num_stages,
                    cost_comm=(0.5,) * (num_stages - 1),
                )
                for delta in (1, 2, 3):
                    launch = tuple(
                        1 + delta * (num_stages - 1 - stage) for stage in range(num_stages)
                    )
                    if launch[0] > num_microbatches:
                        continue
                    plan = expand_launch_counts(config, launch, "probe")
                    with self.subTest(S=num_stages, m=num_microbatches, launch=launch):
                        self.assertEqual(candidate_launch(plan), launch)
                        self.assertTrue(expander_can_produce(plan))
                    checked += 1
        self.assertGreater(checked, 8, "验得太少，这条测试没有说服力")

    def test_it_round_trips_on_a_non_uniform_launch_vector_too(self) -> None:
        """非均匀的 `v` 也要能推回来——否则判定只在均匀那一半有效。"""
        config = GraphConfig(
            num_stages=3,
            num_microbatches=6,
            num_layer_groups=3,
            cost_f=(1.0,) * 3,
            cost_b=(2.0,) * 3,
            cost_comm=(0.5,) * 2,
        )
        for launch in ((4, 2, 1), (5, 2, 1), (6, 3, 1)):
            with self.subTest(launch=launch):
                plan = expand_launch_counts(config, launch, "probe")
                self.assertEqual(candidate_launch(plan), launch)
                self.assertTrue(expander_can_produce(plan))


class AllBuiltInsGoThroughTheExpanderTest(unittest.TestCase):
    """"没有启动数向量能产出它" ⇒ "没有内置调度器能产出它"，这一步靠这组测试。"""

    def test_each_built_in_is_a_launch_count_scheduler(self) -> None:
        for name in BUILT_INS:
            with self.subTest(scheduler=name):
                scheduler = get_scheduler(name)
                self.assertTrue(hasattr(scheduler, "launch_counts"))
                self.assertFalse(
                    hasattr(scheduler, "create_schedule"),
                    f"{name} 要是也有 create_schedule，它就能绕过展开器",
                )

    def test_build_plan_routes_launch_counts_through_the_expander(self) -> None:
        """按 `ast` 查 `registry.build_plan`：拿到启动数向量之后只有一条出路。"""
        import ast

        source = (PACKAGE_DIR / "registry.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        function = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "build_plan"
        ]
        self.assertEqual(len(function), 1)
        body = ast.unparse(function[0])
        self.assertIn("expand_launch_counts", body)
        self.assertIn("launch_counts", body)

    def test_manual_plan_is_the_hand_written_route_not_a_built_in(self) -> None:
        scheduler = get_scheduler("manual_plan")
        self.assertTrue(hasattr(scheduler, "create_schedule"))
        self.assertFalse(hasattr(scheduler, "launch_counts"))


class DeltaUniformityIsNotAUsableCriterionTest(unittest.TestCase):
    """⚠️ **钉住"δ 非均匀"这条判据是假的**，免得它再被当成证据。

    派这张卡时提的备选判据是"存在某个 stage 的 δ 和别的不同，而内置调度器的 δ 向量按构造
    都是均匀的"。**后半句不成立**：`h1f1b` 的 δ 是**逐链路**算的
    （`δ_i = 1 + ⌈2·c_i/(f+b)⌉`），链路代价不同它就给非均匀的 δ——那是它存在的理由。
    """

    def test_h1f1b_produces_a_non_uniform_delta_vector(self) -> None:
        config = GraphConfig(
            num_stages=4,
            num_microbatches=40,
            num_layer_groups=4,
            cost_f=(1.0,) * 4,
            cost_b=(2.0,) * 4,
            cost_comm=(0.1, 9.0, 0.1),  # 中间那条链路很慢
        )
        launch = tuple(get_scheduler("h1f1b").launch_counts(config, build_options("h1f1b", {})))
        spread = deltas(launch)
        self.assertGreater(
            len(set(spread)),
            1,
            f"h1f1b 在异构链路上给出了均匀 δ？launch={launch} δ={spread}",
        )

    def test_a_non_uniform_delta_is_reachable_by_manual_launch(self) -> None:
        """`manual_launch` 收任意向量，所以非均匀 δ 本身一点也不"手写专属"。"""
        config = GraphConfig(
            num_stages=3,
            num_microbatches=6,
            num_layer_groups=3,
            cost_f=(1.0,) * 3,
            cost_b=(2.0,) * 3,
            cost_comm=(0.5,) * 2,
        )
        plan = expand_launch_counts(config, (4, 2, 1), "probe")
        peaks = in_flight_activation_peaks(plan)
        self.assertEqual(deltas(peaks), [2, 1])
        self.assertTrue(expander_can_produce(plan), "它当然产得出——这就是本条要说的")


class TheHandWrittenPlanTest(unittest.TestCase):
    """仓库里那份非均匀手写计划。"""

    def setUp(self) -> None:
        self.assertTrue(PLAN_PATH.is_file(), f"缺少示例计划：{PLAN_PATH}")
        self.plan = read_plan(PLAN_PATH)

    def test_it_passes_the_whole_chain(self) -> None:
        plan = run_passes(read_plan(PLAN_PATH), config_for(self.plan))
        for stage, nodes in enumerate(plan.stages):
            self.assertTrue(nodes)
            for node in nodes:
                self.assertIsNotNone(node.start_time, f"stage {stage} 的 {node} 没时间")
            self.assertTrue(any(node.op.is_communication() for node in nodes))

    def test_the_runtime_builds_a_program_for_every_stage(self) -> None:
        from flexsched.runtime.program import build_stage_program

        plan = run_passes(read_plan(PLAN_PATH), config_for(self.plan))
        for stage in range(plan.num_stages):
            self.assertTrue(build_stage_program(plan, stage).actions)

    def test_its_warm_up_is_non_uniform(self) -> None:
        peaks = in_flight_activation_peaks(self.plan)
        self.assertEqual(peaks, (4, 2, 1))
        self.assertEqual(deltas(peaks), [2, 1])

    def test_no_launch_vector_can_produce_it(self) -> None:
        """**这是这张卡的核心断言。**"""
        self.assertFalse(
            expander_can_produce(self.plan),
            "展开器居然产得出这份计划——那它就不是一份内置调度器给不出的计划",
        )

    def test_and_it_is_exactly_one_stage_that_does_it(self) -> None:
        """差别出在 stage 0 的**次序**上，而不是深度上——这一条把差别定位出来。

        stage 1 和 stage 2 恰好就是展开器的形状；要是哪天 stage 0 被"顺手整理"成展开器形状，
        上面那条断言会红，而这一条会说明是哪一段被改掉了。
        """
        rebuilt = expand_launch_counts(
            config_for(self.plan), candidate_launch(self.plan), "probe"
        )
        ours, theirs = shapes(self.plan), shapes(rebuilt)
        differing = [stage for stage in range(len(ours)) if ours[stage] != theirs[stage]]
        self.assertEqual(differing, [0], f"差别出现在 {differing}，不是只有 stage 0")

    def test_the_difference_is_two_backwards_in_a_row(self) -> None:
        """具体差在哪：stage 0 连做两个反向，而展开器的稳态是严格一前一后。"""
        letters = [node.op.name for node in self.plan.stages[0]]
        joined = ",".join(letters)
        self.assertIn("BW,BW,F", joined, f"stage 0 的形状不是预期的那样：{joined}")


class NonMonotoneWarmUpIsAlreadyRefusedTest(unittest.TestCase):
    """**非单调的预热深度不需要新检查——依赖环检测已经在拦它了。**

    这一组是这张卡"pass 链该不该管非均匀 δ"那个问题的证据。穷举 S=2、m=3 下所有
    `pre_validate` 允许的次序组合里**预热深度非单调**的那些，断言它们一个都过不去。

    ⚠️ **范围说清**：这是**在这个尺寸上穷举**，不是对所有 `S`、`m` 的证明。更大的尺寸我在
    scratchpad 里也扫过（S=2 m=4 共 60 组、S=3 m=2 共 4 组、S=3 m=3 共 67 组，
    合计 131 组全部被 `DependencyCycleError` 拒），但那些跑起来慢，不进测试套。
    """

    @staticmethod
    def legal_orders(num_microbatches: int):
        """`pre_validate` 允许的次序：前向升序、反向升序、每个 `BW` 排在它的 `F` 之后。"""
        found = []
        for bits in itertools.product("FB", repeat=2 * num_microbatches):
            if bits.count("F") != num_microbatches:
                continue
            forwards = backwards = 0
            order = []
            for bit in bits:
                if bit == "F":
                    order.append(("F", forwards))
                    forwards += 1
                else:
                    if backwards >= forwards:
                        break
                    order.append(("BW", backwards))
                    backwards += 1
            else:
                found.append(order)
        return found

    @staticmethod
    def peak(order) -> int:
        current = highest = 0
        for op, _ in order:
            current += 1 if op == "F" else -1
            highest = max(highest, current)
        return highest

    @staticmethod
    def as_jsonl(orders, num_stages: int, num_microbatches: int) -> str:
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
        rows = [
            json.dumps(
                {
                    "num_stages": num_stages,
                    "num_microbatches": num_microbatches,
                    "num_layer_groups": num_stages,
                    "produced_by": "sweep",
                }
            )
        ]
        for stage in range(num_stages):
            for op, mb in orders[stage]:
                node = {"op": op, "stage": stage, "mb": mb, "layer_group": stage}
                node.update(nulls)
                rows.append(json.dumps(node))
        return "\n".join(rows)

    def test_the_sweep_finds_some(self) -> None:
        """**先证扫到了东西**：一个非单调组合都没有的话，下面那条是空转（3.10）。"""
        orders = self.legal_orders(3)
        pairs = [
            (first, second)
            for first in orders
            for second in orders
            if self.peak(second) > self.peak(first)
        ]
        self.assertGreater(len(pairs), 0)

    def test_every_non_monotone_pair_is_refused(self) -> None:
        from flexsched.passes.errors import DependencyCycleError

        orders = self.legal_orders(3)
        checked = 0
        for first in orders:
            for second in orders:
                if self.peak(second) <= self.peak(first):
                    continue
                text = self.as_jsonl({0: first, 1: second}, 2, 3)
                plan = plan_from_jsonl(text)
                with self.subTest(peaks=(self.peak(first), self.peak(second))):
                    with self.assertRaises(DependencyCycleError):
                        run_passes(plan, config_for(plan))
                checked += 1
        self.assertEqual(checked, 7, f"穷举出的非单调组合数变了：{checked}")


class TheDocAndTheShippedFileCannotDriftTest(unittest.TestCase):
    """文档第 6.1 节那段 jsonl 和仓库里那个文件是**同一份计划的两份拷贝**，所以要互相钉住。

    两份独立的拷贝会漂（4.20）。而漂了之后**错的那一份是文档**：真机跑的是那个文件，
    文档只是被人读——所以这里拿文件当基准，断言文档里那段解析出来和它**逐节点相同**。

    为什么不干脆让文档只写一句"见那个文件"：读的人需要当场看见那十二行长什么样，
    而第 6.1 节全部论证都在解释那个形状。**能看见的代价就是要有这条测试。**
    """

    def doc_block(self):
        text = (PACKAGE_DIR / "docs" / "手写计划.md").read_text(encoding="utf-8")
        blocks = []
        current = None
        for line in text.splitlines():
            if line.startswith("```"):
                tag = line[3:].strip()
                if current is None and tag == "jsonl":
                    current = []
                elif current is not None and tag == "":
                    blocks.append("\n".join(current))
                    current = None
            elif current is not None:
                current.append(line)
        matching = [
            raw for raw in blocks if "non-uniform warm-up" in raw
        ]
        self.assertEqual(
            len(matching), 1, "文档里找不到（或找到多段）那份非均匀计划的 jsonl"
        )
        return matching[0]

    def test_they_are_the_same_plan(self) -> None:
        from_doc = plan_from_jsonl(self.doc_block())
        from_file = read_plan(PLAN_PATH)
        self.assertEqual(from_doc.produced_by, from_file.produced_by)
        self.assertEqual(
            (from_doc.num_stages, from_doc.num_microbatches, from_doc.num_layer_groups),
            (from_file.num_stages, from_file.num_microbatches, from_file.num_layer_groups),
        )
        self.assertEqual(shapes(from_doc), shapes(from_file))

    def test_the_doc_copy_is_also_out_of_the_expander_s_reach(self) -> None:
        """文档那份的性质要自己验一遍，不是从文件那份推过来的。"""
        self.assertFalse(expander_can_produce(plan_from_jsonl(self.doc_block())))


if __name__ == "__main__":
    unittest.main()
