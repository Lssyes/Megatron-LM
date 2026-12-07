# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""产物验收：五个 pass 跑完的那份计划，拿裁判自己的八条判定逐条量一遍。

**这是整套里最抓得住事的一条**，因为它量的是**输出本身**，不是检查器的脸色。反例套问
的是「坏计划你拦不拦」，正例套问的是「好计划你放不放」，这两条都可以被一个
「什么都不查、也什么都不填」的 pass 组合蒙过去：它既不报错，也没产出任何能被查的东西。

这里问第三个问题：**跑完之后，计划真的对了吗。** 具体量：

* 性质 1 到 7 全部重新量一遍（这回包括 pass 4 插进来的收发节点）。
* 通信节点的**精确个数** `4 * (num_stages - 1) * num_microbatches`。多了说明给同 stage
  的 F → BW 边也插了一对，少了说明漏了一个方向。
* `recv_peer_stage` / `send_peer_stage`：pass 2 唯一的产出，而运行时只认这两个字段
  （决策表 4.6）。
* 通信节点的 `layer_group` 取本 stage 侧（**决策表 4.8**）。
* 性质 8 时间自洽，次序和时长分成两条，这样哪一侧不对一眼看得出。
"""

from __future__ import annotations

import unittest

import oracle_fixtures as F
import oracle_passes as P
from flexsched.graph import OpType

SIZES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


class TestPipelineOutput(unittest.TestCase):
    def setUp(self):
        if P.MISSING:
            raise unittest.SkipTest(P.why_missing())

    def _run(self, num_stages, num_microbatches):
        config = F.make_config(num_stages, num_microbatches)
        plan = P.run_pipeline(
            F.canonical_compute_plan(num_stages, num_microbatches), config
        )
        return plan, config

    def test_output_satisfies_properties_1_to_7(self):
        for num_stages, num_microbatches in SIZES:
            plan, config = self._run(num_stages, num_microbatches)
            for prop in F.SHAPE_PROPERTY_IDS:
                label, check = F.ORACLE_PROPERTIES[prop]
                with self.subTest(
                    S=num_stages, M=num_microbatches, prop=prop, label=label
                ):
                    self.assertEqual([], check(plan, config))

    def test_the_passes_preserve_the_three_header_fields(self):
        """跑完五个 pass，`num_stages` / `num_microbatches` / `num_layer_groups` 必须还是我要的那个。

        **等式**，按 12.3c 那张范围表：这是「结构」，不是「时间轴上的先后」。

        为什么非要单独断言（这条是我拿决策表 4.18 自查自己的套子时查出来的洞）：
        性质 2 的期望范围是 `range(plan.num_microbatches)` 和 `range(plan.num_layer_groups)`
        —— **它从产出物里的字段推自己的期望**。那个字段要是被 pass 改了，性质 2 会跟着一起
        挪门柱。1F1B 对账里我比过 header，但那是「产出物对产出物」，**两边都没钉到我传进去
        的那个请求上**。所以这一条把「性质 2 的期望范围可信」从假定变成验过的。

        按 4.18a，这里的权威是**输入**：我在问「产出物符不符合我要的规模」，而不是
        「我以为的那个参数真的是那个值吗」——后者才该从产出物反推。
        """
        for num_stages, num_microbatches in SIZES:
            plan, _ = self._run(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual(
                    (num_stages, num_microbatches, num_stages),
                    (plan.num_stages, plan.num_microbatches, plan.num_layer_groups),
                )

    def test_output_has_exactly_the_expected_number_of_comm_nodes(self):
        for num_stages, num_microbatches in SIZES:
            plan, _ = self._run(num_stages, num_microbatches)
            found = sum(1 for seq in plan.stages for n in seq if n.op.is_communication())
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual(
                    F.expected_comm_node_count(num_stages, num_microbatches),
                    found,
                    "通信节点的个数不对。多了一般是给同 stage 的 F → BW 边也插了一对；"
                    "少了一般是漏了梯度那个方向。",
                )

    def test_output_fills_peer_stage_fields_correctly(self):
        for num_stages, num_microbatches in SIZES:
            plan, _ = self._run(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual([], F.oracle_check_peer_stage_fields(plan))

    def test_comm_nodes_take_the_layer_group_of_their_own_stage(self):
        """决策表 4.8：通信节点的 `layer_group` 取它在本 stage 上相邻的那个计算节点的。

        第一版 `layer_group == stage`，所以这条等价于「通信节点的 layer_group 等于它自己
        的 stage」。反过来取（都取源节点的）会让 stage s+1 上一个 layer_group = s 的
        RECV_ACT 紧挨着一个 layer_group = s+1 的 F，这条就会红。
        """
        for num_stages, num_microbatches in SIZES:
            plan, _ = self._run(num_stages, num_microbatches)
            for i, seq in enumerate(plan.stages):
                for node in seq:
                    if not node.op.is_communication():
                        continue
                    with self.subTest(S=num_stages, M=num_microbatches, stage=i, op=node.op.name, mb=node.mb):
                        self.assertEqual(i, node.layer_group)

    def test_output_times_respect_dependencies_and_link_cost(self):
        for num_stages, num_microbatches in SIZES:
            plan, config = self._run(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual(
                    [], F.oracle_check_p8_times(plan, config, check_duration=False)
                )

    def test_output_times_last_as_long_as_the_cost_says(self):
        """时长单独一条：`end - start` 要等于本 stage 的 `cost_f` / `cost_b`。

        为什么非要量：不量的话「所有时间一律填 0」在单 stage 上能骗过性质 8（0 >= 0 处处
        成立，而单 stage 没有跨 stage 的边去兜底）。这一条和上面那条分开，是为了万一
        `impl-a` 对时长另有模型，红的只是这一条，回执里好定位。
        """
        for num_stages, num_microbatches in SIZES:
            plan, config = self._run(num_stages, num_microbatches)
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual([], F.oracle_check_p8_times(plan, config))

    def test_schedulers_four_fields_survive_untouched(self):
        """pass 不许改调度器填的那四个字段（接口文档第 3 节：边界是硬的）。

        抓住「顺手把 layer_group 改成 stage」或者「重排了计算节点的顺序」的 pass。
        计算节点的 op / stage / mb / layer_group 和它们在各 stage 内的**相对先后**，
        跑完之后都要和喂进去的那份一模一样。
        """
        for num_stages, num_microbatches in SIZES:
            before = F.canonical_compute_plan(num_stages, num_microbatches)
            want = [
                [(n.op.name, n.stage, n.mb, n.layer_group) for n in seq]
                for seq in before.stages
            ]
            plan, _ = self._run(num_stages, num_microbatches)
            got = [
                [
                    (n.op.name, n.stage, n.mb, n.layer_group)
                    for n in seq
                    if n.op.is_computation()
                ]
                for seq in plan.stages
            ]
            with self.subTest(S=num_stages, M=num_microbatches):
                self.assertEqual(want, got)

    def test_every_send_has_its_recv_on_the_other_side_of_the_link(self):
        """一对收发必须跨**相邻**的 stage，方向还要对。

        激活顺着前向走（小 stage → 大 stage），梯度顺着反向走（大 → 小）。抓住把方向
        接反的实现——那种实现收发配得上、个数也对，但梯度会往下游发。
        """
        for num_stages, num_microbatches in SIZES:
            plan, _ = self._run(num_stages, num_microbatches)
            for i, seq in enumerate(plan.stages):
                for node in seq:
                    if not node.op.is_communication():
                        continue
                    peer = node.comm_peer_stage
                    with self.subTest(S=num_stages, M=num_microbatches, stage=i, op=node.op.name, mb=node.mb):
                        self.assertIsNotNone(peer)
                        self.assertEqual(1, abs(peer - i), "第一版只在相邻 stage 之间收发")
                        if node.op is OpType.SEND_ACT:
                            self.assertEqual(i + 1, peer, "激活顺着前向发给下游")
                        elif node.op is OpType.RECV_ACT:
                            self.assertEqual(i - 1, peer, "激活从上游收")
                        elif node.op is OpType.SEND_GRAD:
                            self.assertEqual(i - 1, peer, "梯度顺着反向发给上游")
                        else:
                            self.assertEqual(i + 1, peer, "梯度从下游收")


if __name__ == "__main__":
    unittest.main()
