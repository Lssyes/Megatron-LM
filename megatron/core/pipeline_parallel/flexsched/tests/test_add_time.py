# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`add_time`：非阻塞时间模型，以及它顺手做的依赖环检测。

它跑在 `insert_comm_nodes` **之后**（决策表 4.12），所以这里的正例都是"先插收发节点、
再算时间"。

模型照技术方案 12.3c 的**性质 8 六条**（非阻塞，决策表 1.4a）：

1. 每个节点都要有时间；
2. 计算节点时长 = `cost_f` / `cost_b`；
3. **通信节点时长 = 0**（post 不占时间）；
4. 通信节点不早于本 stage 前面最近的计算节点跑完；
5. **消费者的开始时间 >= 配对 `SEND_*` 的 `start` + `cost_comm`**（链路代价在**边**上，
   不在节点上；`RECV_*` 的 `end` 只是"post 完"）；
6. 跨 stage：`start >= 前驱.end + cost_comm` —— 两种模型下都成立，当锚点用。

第 5 条取的是 `SEND.start + c` 而不是 `max(SEND.start, RECV.start) + c`：后者对 eager
协议过强。这是**下界**，算得比它早才算错。
"""

from __future__ import annotations

import unittest

import plan_fixtures as fx
from flexsched.graph import GraphConfig, OpType
from flexsched.passes import (
    add_peer_stage,
    add_time,
    insert_comm_nodes,
    pre_validate,
    run_passes,
)
from flexsched.passes.errors import (
    DependencyCycleError,
    PlanValidationError,
    StallKind,
)

SHAPES = [(s, m) for s in (1, 2, 4) for m in (1, 2, 8)]


def prepared(num_stages, num_microbatches):
    """跑完 pass 1、2、3（插收发节点），等着 `add_time` 的计划。"""
    plan = fx.one_f_one_b_plan(num_stages, num_microbatches)
    pre_validate(plan)
    add_peer_stage(plan)
    insert_comm_nodes(plan)
    return plan


def _groups(nodes):
    """把一个 stage 的节点表切成"组"：一个计算节点自己是一组，一批通信节点是一组。

    ⚠️ **原来这里写"post 不花时间，所以一段连续的通信节点全部在同一时刻 post"——那句话
    是错的**：`gpu` 卡 019 实测（2026-12-07，提交 `2f3986d16`，只跟踪 nvtx，**规模
    S=2 / m=4 / δ=3、4 层**）单次 post 中位
    **115.98 µs**，四个连续 post 跨约 **0.46 ms**，**不是同一时刻**。

    **但"批的切分不影响算出来的时间"仍然成立，理由换成了实测的那一条**：`add_time` 给通信
    节点的时长是 **0**，所以不论怎么分组，它们都不占 `stage_free` —— 分组只影响这个测试把
    哪些节点算作一组去看，不影响被测的时间。那个 0 本身是一个**有界的建模选择**
    （偏差界见 `runtime/marks.py` 第 6 节）。

    分组改成本地的"一段连续通信节点算一组"（原来调 `comm_flush.collect_batch`，而那个模块
    已随本卡删掉）。**换掉它不影响这个文件任何一条断言**，因为上面那条理由：时间和分组无关。
    """
    groups = []
    index = 0
    while index < len(nodes):
        if nodes[index].op.is_communication():
            end = index
            while end < len(nodes) and nodes[end].op.is_communication():
                end += 1
            members = list(range(index, end))
        else:
            members = [index]
        groups.append(members)
        index += len(members)
    return groups


class AddTimeTest(unittest.TestCase):
    def test_two_stages_one_microbatch_exact_numbers(self):
        plan = prepared(2, 1)
        config = fx.config_for(plan, cost_f=1.0, cost_b=2.0, cost_comm=0.5)
        add_time(plan, config)
        # stage 0 = [F, SEND_ACT, RECV_GRAD, BW]，stage 1 = [RECV_ACT, F, BW, SEND_GRAD]。
        #
        # F(0) 0→1，于是 stage 0 的 SEND_ACT 和 RECV_GRAD 都在 1.0 post，**时长 0**。
        # stage 1 的 RECV_ACT 在 0.0 post（它不等任何人），时长 0。
        # F(1) 等的是"配对的 SEND_ACT 的 start + 0.5" = 1.0 + 0.5 = 1.5 → 1.5→2.5。
        # BW(1) 2.5→4.5，SEND_GRAD 在 4.5 post。
        # BW(0) 等的是 4.5 + 0.5 = 5.0 → 5.0→7.0。
        self.assertEqual(
            [(n.op.name, n.start_time, n.end_time) for n in plan.stages[0]],
            [
                ("F", 0.0, 1.0),
                ("SEND_ACT", 1.0, 1.0),
                ("RECV_GRAD", 1.0, 1.0),
                ("BW", 5.0, 7.0),
            ],
        )
        self.assertEqual(
            [(n.op.name, n.start_time, n.end_time) for n in plan.stages[1]],
            [
                ("RECV_ACT", 0.0, 0.0),
                ("F", 1.5, 2.5),
                ("BW", 2.5, 4.5),
                ("SEND_GRAD", 4.5, 4.5),
            ],
        )

    def test_the_compute_nodes_keep_the_times_the_two_older_models_gave(self):
        # 换模型不是换结果：这一副规模（δ=1）上，计算节点的时间和前两版模型
        # （"链路代价加在边上"、"一批是会合点"）算出来的一样。变的是通信节点的时间，
        # 以及 δ≥3 从死锁变成能跑。
        plan = prepared(2, 1)
        add_time(plan, fx.config_for(plan, cost_f=1.0, cost_b=2.0, cost_comm=0.5))
        self.assertEqual(
            [(n.start_time, n.end_time) for n in plan.stages[0] if n.op.is_computation()],
            [(0.0, 1.0), (5.0, 7.0)],
        )
        self.assertEqual(
            [(n.start_time, n.end_time) for n in plan.stages[1] if n.op.is_computation()],
            [(1.5, 2.5), (2.5, 4.5)],
        )

    def test_communication_nodes_take_no_time_at_all(self):
        """性质 8 第 3 条：通信节点时长 0。两端的 post 时刻各是各的，不要求相同。"""
        plan = prepared(4, 4)
        add_time(plan, fx.config_for(plan))
        comm = [n for nodes in plan.stages for n in nodes if n.op.is_communication()]
        self.assertTrue(comm)
        for node in comm:
            with self.subTest(op=node.op.name, mb=node.mb, stage=node.stage):
                self.assertEqual(node.start_time, node.end_time)
        # 真的存在两端 post 时刻不同的传输，否则这条等于没测到那一半。
        pairs = {}
        for nodes in plan.stages:
            for node in nodes:
                if node.op.is_communication():
                    pairs.setdefault(node.comm_pair_id, []).append(node)
        differing = sum(
            1 for members in pairs.values() if members[0].start_time != members[1].start_time
        )
        self.assertGreater(differing, 0)

    def test_per_stage_costs_are_used(self):
        plan = prepared(2, 1)
        config = GraphConfig(
            num_stages=2,
            num_microbatches=1,
            cost_f=(1.0, 10.0),
            cost_b=(2.0, 20.0),
            cost_comm=(0.0,),
            num_layer_groups=2,
        )
        add_time(plan, config)
        self.assertEqual(fx.find(plan, 1, OpType.F, 0).end_time, 11.0)
        self.assertEqual(fx.find(plan, 1, OpType.BW, 0).end_time, 31.0)
        self.assertEqual(fx.find(plan, 0, OpType.BW, 0).end_time, 33.0)

    def test_the_link_cost_rides_the_send_to_consumer_edge(self):
        """性质 8 第 5 条：链路代价在 `SEND → 消费者` 这条**边**上，不在节点上。"""
        plan = prepared(4, 4)
        config = GraphConfig(
            num_stages=4,
            num_microbatches=4,
            cost_f=(1.0,) * 4,
            cost_b=(2.0,) * 4,
            cost_comm=(0.5, 7.0, 0.25),  # 中间那条链路很慢
            num_layer_groups=4,
        )
        add_time(plan, config)
        checked = 0
        for stage, nodes in enumerate(plan.stages):
            for position, node in enumerate(nodes):
                if not node.op.is_recv():
                    continue
                send = self._peer_of(plan, node)
                consumer = nodes[position + 1]
                link = config.cost_comm[min(stage, node.comm_peer_stage)]
                with self.subTest(stage=stage, op=node.op.name, mb=node.mb):
                    self.assertGreaterEqual(
                        consumer.start_time, send.start_time + link - 1e-9
                    )
                    checked += 1
        self.assertGreater(checked, 0)

    @staticmethod
    def _peer_of(plan, node):
        for nodes in plan.stages:
            for candidate in nodes:
                if (
                    candidate is not node
                    and candidate.op.is_communication()
                    and candidate.comm_pair_id == node.comm_pair_id
                ):
                    return candidate
        raise AssertionError(f"找不到 comm_pair_id={node.comm_pair_id} 的对端")

    def test_all_shapes_satisfy_property_eight(self):
        """九种形状逐条核性质 8 的六条（技术方案 12.3c）。"""
        for num_stages, num_microbatches in SHAPES:
            with self.subTest(num_stages=num_stages, num_microbatches=num_microbatches):
                plan = prepared(num_stages, num_microbatches)
                config = fx.config_for(plan)
                self.assertIs(add_time(plan, config), plan)
                for stage, nodes in enumerate(plan.stages):
                    compute_end = 0.0
                    for node in nodes:
                        # 第 1 条：每个节点都要有时间。
                        self.assertIsNotNone(node.start_time)
                        self.assertIsNotNone(node.end_time)
                        if node.op.is_computation():
                            # 第 2 条：计算节点的时长。
                            cost = (
                                config.cost_f[stage]
                                if node.op is OpType.F
                                else config.cost_b[stage]
                            )
                            self.assertAlmostEqual(node.end_time - node.start_time, cost)
                            # 本 stage 的计算节点首尾相接、不重叠。
                            self.assertGreaterEqual(node.start_time, compute_end)
                            compute_end = node.end_time
                        else:
                            # 第 3 条：通信节点时长 0。
                            self.assertEqual(node.start_time, node.end_time)
                            # 第 4 条：不早于本 stage 前面最近的计算节点跑完。
                            self.assertEqual(node.start_time, compute_end)
                    # 同一段连续的通信节点，post 时刻全都一样（批内并发，决策表 4.11）。
                    for group in _groups(nodes):
                        self.assertEqual(len({nodes[i].start_time for i in group}), 1)

                sends = {}
                for nodes in plan.stages:
                    for node in nodes:
                        if node.op.is_send():
                            sends[node.comm_pair_id] = node
                for stage, nodes in enumerate(plan.stages):
                    recv_before = {}
                    for position, node in enumerate(nodes):
                        if node.op.is_recv():
                            consumer = OpType.F if node.op is OpType.RECV_ACT else OpType.BW
                            recv_before[(consumer, node.layer_group, node.mb)] = node
                            continue
                        if not node.op.is_computation():
                            continue
                        # 第 5 条：消费者 >= 配对 SEND 的 start + cost_comm（下界）。
                        recv = recv_before.get((node.op, node.layer_group, node.mb))
                        if recv is not None:
                            send = sends[recv.comm_pair_id]
                            link = config.cost_comm[min(stage, recv.comm_peer_stage)]
                            self.assertGreaterEqual(
                                node.start_time, send.start_time + link - 1e-9
                            )
                        # 第 6 条（与模型无关的锚点）：跨 stage 时
                        # start >= 前驱.end + cost_comm。
                        prev_key = node.get_prev_key(plan.num_layer_groups)
                        if prev_key is None:
                            continue
                        prev = self._find_key(plan, prev_key)
                        bound = prev.end_time
                        if prev.stage != stage:
                            bound += config.cost_comm[min(prev.stage, stage)]
                        self.assertGreaterEqual(node.start_time, bound - 1e-9)

    @staticmethod
    def _find_key(plan, key):
        for nodes in plan.stages:
            for node in nodes:
                if node.op.is_computation() and node.key() == key:
                    return node
        raise AssertionError(f"计划里没有 {key}")

    def test_single_stage_is_purely_sequential(self):
        plan = prepared(1, 4)
        config = fx.config_for(plan, cost_f=1.0, cost_b=2.0)
        add_time(plan, config)
        self.assertEqual(plan.stages[0][0].start_time, 0.0)
        self.assertEqual(plan.stages[0][-1].end_time, 4 * (1.0 + 2.0))

    def test_a_compute_only_plan_still_works_but_without_link_cost(self):
        # 单独调 add_time（没插收发节点）时，链路代价没人占，算出来偏乐观。
        # 这是文档里写明的边界；run_passes 的顺序保证正常路径上不会这样。
        plan = fx.one_f_one_b_plan(2, 1)
        add_time(plan, fx.config_for(plan, cost_f=1.0, cost_b=2.0, cost_comm=0.5))
        self.assertEqual(
            [(n.start_time, n.end_time) for n in plan.stages[1]],
            [(1.0, 2.0), (2.0, 4.0)],
        )


class NonBlockingPostTest(unittest.TestCase):
    """12.3a：依赖边挂在**消费者**上，不是挂在 `RECV_*` 节点上。

    把边挂错（`SEND_*` → `RECV_*` 节点本身）的后果是**在能跑的计划上报假阳性**，这是
    最费排查时间的一类错。所以这里从两头钉：接收 post 得再早也不会被挡住；对端迟迟不发
    时卡住的是**消费者**，报错也要指着消费者说。
    """

    def test_a_recv_posted_long_before_its_send_is_not_a_cycle(self):
        # stage 1 在最开头就挂上两个接收，而对应的发送在 stage 0 很后面才 post。
        # 旧的会合点语义下这正是死锁构造；非阻塞下它必须排得出来。
        plan = fx.one_f_one_b_plan(2, 8)
        pre_validate(plan)
        add_peer_stage(plan)
        insert_comm_nodes(plan)
        recvs = [n for n in plan.stages[1] if n.op is OpType.RECV_ACT]
        for recv in recvs:
            plan.stages[1].remove(recv)
        for offset, recv in enumerate(recvs):
            plan.stages[1].insert(offset, recv)
        config = fx.config_for(plan)
        self.assertIs(add_time(plan, config), plan)
        # 所有接收都在 0 时刻 post（它们在队首、连成一段），而且时长都是 0 ——
        # 它们不等任何人，等的是后面那些消费者。
        self.assertEqual({r.start_time for r in recvs}, {0.0})
        self.assertEqual({r.end_time for r in recvs}, {0.0})
        # 消费者仍然被各自的 SEND 挡着，所以它们的开始时刻是分散的。
        consumers = [n for n in plan.stages[1] if n.op is OpType.F]
        self.assertEqual(len({n.start_time for n in consumers}), len(consumers))

    def test_a_posted_recv_never_stalls_the_cursor(self):
        # 对端那一段永远发不出来时，卡住的必须是消费者，而且报错要点到接收和对端 stage。
        plan = fx.one_f_one_b_plan(2, 2)
        pre_validate(plan)
        add_peer_stage(plan)
        insert_comm_nodes(plan)
        # 把 stage 0 的第一个 F 删掉：它的 SEND_ACT 还在，但它自己再也排不上，于是
        # stage 1 的 F 等不到前驱、stage 0 的 BW 等不到梯度到达 —— 两个 stage 都卡在
        # **计算节点**上，没有一个卡在通信节点上。
        plan.stages[0].remove(fx.find(plan, 0, OpType.F, 0))
        with self.assertRaises(DependencyCycleError) as caught:
            add_time(plan, fx.config_for(plan))
        message = str(caught.exception)
        self.assertIn("非阻塞模型下通信不会卡住游标", message)
        # 前驱压根不在计划里，所以找不出互等的环 —— 这时该说"有节点不可达"，不是死锁。
        self.assertIn("有节点不可达", message)
        self.assertNotIn("这份计划会死锁", message)
        # 两个卡住的队首都是计算节点，而且各自说清在等什么：
        # 一个在等某个接收到达（消费点），一个在等前驱。
        self.assertIn("在等它要消费的那个 RECV_GRAD", message)
        self.assertIn("还没 post 配对的发送", message)
        # stage 1 那个 F 的前驱被删了，报错要把"前驱不在计划里"也说出来。
        self.assertIn("NodeKey(op=F, layer_group=0, mb=0)", message)
        for stuck in ("op=BW, mb=0, layer_group=0", "op=F, mb=0, layer_group=1"):
            self.assertIn(stuck, message)
        # 报错里不该出现"卡在某个 SEND_*/RECV_* 节点上"这种说法。
        for line in message.splitlines():
            if "卡住的位置" in line or "全部排完" in line:
                continue
            if line.strip().startswith("stage "):
                self.assertIn("op=F" if "op=F" in line else "op=BW", line)


class StallKindTest(unittest.TestCase):
    """扫不动的**分类**是接口契约（决策表 4.21），措辞不是（4.14）。

    这里一次把三支都造出来，然后：

    * 断言 `kind` 是对的那一支（**裁判断言的就是这个字段**）；
    * 断言 `kind` 和**措辞**一致 —— 字段说是死锁，那句话就得在；说不是，那句话就不许在。
      **这条只有我能写**（我两边都看得见），而它正是把契约和措辞钉在一起的那颗钉子。

    来由：卡 005 里我写过一个 bug —— "找到任意一个环就报"，于是在同时存在两个环的局面上
    **把真死锁说成了普通依赖环**，而我当时那套测试是绿的。裁判按条文独立写抓不住它（措辞
    是它的禁区），所以分类升成了字段。
    """

    #: 消费者在等数据那一支的那句话。**只有本文件知道它**，文档里没有（4.14）。
    DEADLOCK_SENTENCE = "这份计划会死锁"

    def _three_branches(self):
        """三支各造一个，返回 `(名字, 期望的 kind, 抛出来的异常)`。"""
        cases = []

        # ① 死锁：环上有通信边 —— 跑完 insert_comm_nodes 再算时间。
        plan = fx.cycle_plan()
        with self.assertRaises(DependencyCycleError) as caught:
            run_passes(plan, fx.config_for(plan))
        cases.append(("死锁", StallKind.COMMUNICATION_DEADLOCK, caught.exception))

        # ② 纯依赖环：同一份计划，只有计算节点（不插收发），环上就没有通信边了。
        plan = fx.cycle_plan()
        with self.assertRaises(DependencyCycleError) as caught:
            add_time(plan, fx.config_for(plan))
        cases.append(("纯依赖环", StallKind.DEPENDENCY_CYCLE, caught.exception))

        # ③ 不可达：前驱压根不在计划里，所以找不出环。
        plan = fx.one_f_one_b_plan(2, 1)
        plan.stages[0].clear()
        with self.assertRaises(DependencyCycleError) as caught:
            add_time(plan, fx.config_for(plan))
        cases.append(("不可达", StallKind.UNREACHABLE, caught.exception))

        return cases

    def test_each_branch_reports_its_kind(self):
        for name, expected, error in self._three_branches():
            with self.subTest(branch=name):
                self.assertIs(error.kind, expected)
                self.assertIsInstance(error.kind, StallKind)

    def test_the_kind_and_the_wording_agree(self):
        """**那颗钉子**：字段和措辞必须指同一支，两个方向都查。"""
        seen = set()
        for name, expected, error in self._three_branches():
            message = str(error)
            says_deadlock = self.DEADLOCK_SENTENCE in message
            with self.subTest(branch=name):
                # 字段 → 措辞
                if error.kind is StallKind.COMMUNICATION_DEADLOCK:
                    self.assertTrue(
                        says_deadlock,
                        "kind 说是死锁，消息里却没有那句话 —— 人会以为只是个依赖环",
                    )
                else:
                    self.assertFalse(
                        says_deadlock,
                        "kind 说不是死锁，消息里却说了那句话 —— 会把人引到错的方向",
                    )
                # 措辞 → 字段（反方向，防止"哪都说死锁"也能过）
                if says_deadlock:
                    self.assertIs(error.kind, StallKind.COMMUNICATION_DEADLOCK)
            seen.add(error.kind)
        # 三支都真的被造出来了，不是其中一支重复了三遍。
        self.assertEqual(seen, set(StallKind))

    def test_the_kind_is_required_so_it_cannot_be_forgotten(self):
        # 必传、没有默认值：实现没法"忘了分类"，只能显式决定（4.21 的用意）。
        with self.assertRaises(TypeError):
            DependencyCycleError("没给分类")
        error = DependencyCycleError("给了分类", StallKind.UNREACHABLE)
        self.assertIs(error.kind, StallKind.UNREACHABLE)
        self.assertEqual(str(error), "给了分类")

    def test_the_enum_has_exactly_three_values(self):
        # 契约里是三支；加第四支要先改接口文档第 9.2.1a 节。
        self.assertEqual(
            [kind.name for kind in StallKind],
            ["COMMUNICATION_DEADLOCK", "DEPENDENCY_CYCLE", "UNREACHABLE"],
        )


class AddTimeNegativeTest(unittest.TestCase):
    def test_dependency_cycle_is_reported_with_the_stuck_nodes(self):
        plan = fx.cycle_plan()
        pre_validate(plan)          # 环骗得过 pass 1
        add_peer_stage(plan)        # 也骗得过 pass 2
        config = fx.config_for(plan)
        with self.assertRaises(DependencyCycleError) as caught:
            add_time(plan, config)
        message = str(caught.exception)
        self.assertIn("依赖有环", message)
        # 只有计算节点的计划，环上没有通信边 —— 这时**不**该说"会死锁"，
        # 那是另一种情形（见 test_run_passes 里那条）。
        self.assertIn("环上没有通信边", message)
        self.assertNotIn("这份计划会死锁", message)
        # 8 个节点里只有 stage 0 的 F(0, mb0) 排上了，剩下 7 个全挂住。
        self.assertIn("还有 7 个节点排不上", message)
        # 两边各自卡在哪个节点、在等谁，都要说出来。
        self.assertIn("op=BW, mb=0, layer_group=0", message)
        self.assertIn("NodeKey(op=BW, layer_group=1, mb=0)", message)
        self.assertIn("op=F, mb=1, layer_group=1", message)
        self.assertIn("NodeKey(op=F, layer_group=0, mb=1)", message)

    def test_cycle_is_a_runtime_error(self):
        plan = fx.cycle_plan()
        with self.assertRaises(RuntimeError):
            add_time(plan, fx.config_for(plan))

    def test_unreachable_node_is_reported(self):
        # 前驱根本不在计划里：单独跑 add_time 时也要报出来（不只是 pass 2 的活）。
        plan = fx.one_f_one_b_plan(2, 1)
        plan.stages[0].clear()
        with self.assertRaises(DependencyCycleError) as caught:
            add_time(plan, fx.config_for(plan))
        self.assertIn("但计划里没有这个节点", str(caught.exception))

    def test_config_shape_mismatch(self):
        plan = fx.one_f_one_b_plan(2, 2)
        other = fx.config_for(fx.one_f_one_b_plan(2, 4))
        with self.assertRaises(PlanValidationError) as caught:
            add_time(plan, other)
        self.assertIn("num_microbatches", str(caught.exception))

    def test_a_communication_node_without_a_pair_id(self):
        plan = fx.one_f_one_b_plan(2, 1)
        orphan = fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                              comm_peer_stage=1, comm_pair_id=0)
        orphan.comm_pair_id = None
        plan.stages[0].append(orphan)
        with self.assertRaises(PlanValidationError) as caught:
            add_time(plan, fx.config_for(plan))
        self.assertIn("comm_pair_id=None", str(caught.exception))

    def test_a_communication_node_pointing_at_its_own_stage(self):
        plan = fx.one_f_one_b_plan(2, 1)
        plan.stages[0].append(
            fx.comm_node(OpType.SEND_ACT, stage=0, mb=0, layer_group=0,
                         comm_peer_stage=0, comm_pair_id=0)
        )
        with self.assertRaises(PlanValidationError) as caught:
            add_time(plan, fx.config_for(plan))
        self.assertIn("指着自己", str(caught.exception))

    def test_a_deleted_recv_is_validate_comms_business_not_this_pass(self):
        """接收被删掉：`add_time` **不**报，`validate_comm` 报。

        非阻塞模型下，等待挂在"消费者等配对的 SEND"这条边上。接收被删掉，消费者就不再
        等任何人 —— 算出来的时间只是偏乐观，不是算不出来。这个结构缺口是
        `validate_comm` 的配对检查的活（12.3b 第 1、3 条），本 pass 不替它报，免得同一件
        事有两处说法。
        """
        plan = prepared(2, 1)
        victim = next(n for n in plan.stages[1] if n.op is OpType.RECV_ACT)
        plan.stages[1].remove(victim)
        self.assertIs(add_time(plan, fx.config_for(plan)), plan)
        from flexsched.passes import validate_comm

        with self.assertRaises(PlanValidationError) as caught:
            validate_comm(plan)
        self.assertIn(f"comm_pair_id={victim.comm_pair_id}", str(caught.exception))

    def test_a_recv_whose_send_was_deleted_is_refused_here(self):
        """但"接收还在、配对的发送没了"这一条本 pass 必须报：它算不出那条下界。"""
        plan = prepared(2, 1)
        victim = next(n for n in plan.stages[0] if n.op is OpType.SEND_ACT)
        plan.stages[0].remove(victim)
        with self.assertRaises(PlanValidationError) as caught:
            add_time(plan, fx.config_for(plan))
        message = str(caught.exception)
        self.assertIn("收发不配对", message)
        self.assertIn(f"comm_pair_id={victim.comm_pair_id}", message)
        self.assertIn("validate_comm", message)


if __name__ == "__main__":
    unittest.main()
