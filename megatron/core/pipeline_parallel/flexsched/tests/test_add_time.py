# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`add_time`：非阻塞时间模型，以及它顺手做的依赖环检测。

它跑在 `insert_comm_nodes` **之后**（决策表 4.12），所以这里的正例都是"先插收发节点、
再算时间"。

模型照技术方案第十二章（非阻塞，决策表 1.4a）：post 不花本 stage 的时间、也不是会合点；
一次传输的到达时刻 = `max(两端 post 时刻) + cost_comm`；**等待只发生在消费点**。
所以：

* 一对收发的 `end_time`（到达时刻）**两边相同**，`start_time`（各自 post 的时刻）可以不同；
* 通信节点的 `end_time - start_time` **不是** `cost_comm`，而是"从 post 到到达"的跨度；
* 本 stage 的时间线只被**计算节点**推进。
"""

from __future__ import annotations

import unittest

import plan_fixtures as fx
from flexsched import comm_flush
from flexsched.graph import GraphConfig, OpType
from flexsched.passes import add_peer_stage, add_time, insert_comm_nodes, pre_validate
from flexsched.passes.errors import DependencyCycleError, PlanValidationError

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

    非阻塞模型下 post 不花时间，所以一段连续的通信节点全部在同一时刻 post，批的切分
    已经不影响算出来的时间了（12.3b：切批规则本身没变，变的是它不再用于死锁推理）。
    这里仍按 `comm_flush.collect_batch` 分组，是为了让"同一批内并发"这条不变量按它本来
    的单位去检查。
    """
    groups = []
    index = 0
    while index < len(nodes):
        if nodes[index].op.is_communication():
            members = comm_flush.collect_batch(nodes, index, False)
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
        # F(0) 0→1，于是 stage 0 的 SEND_ACT 和 RECV_GRAD 都在 1.0 post（post 不花时间）。
        # stage 1 的 RECV_ACT 排在队首，0.0 就 post 了 —— **它不等任何人**（12.3a）。
        # 激活这一对：到达 = max(post 1.0, post 0.0) + 0.5 = 1.5，两边 end 都是 1.5。
        # F(1) 要等它，所以 1.5→2.5；BW(1) 2.5→4.5；SEND_GRAD 在 4.5 post。
        # 梯度这一对：到达 = max(4.5, 1.0) + 0.5 = 5.0，两边 end 都是 5.0。
        # BW(0) 要等它，所以 5.0→7.0。
        self.assertEqual(
            [(n.op.name, n.start_time, n.end_time) for n in plan.stages[0]],
            [
                ("F", 0.0, 1.0),
                ("SEND_ACT", 1.0, 1.5),
                ("RECV_GRAD", 1.0, 5.0),
                ("BW", 5.0, 7.0),
            ],
        )
        self.assertEqual(
            [(n.op.name, n.start_time, n.end_time) for n in plan.stages[1]],
            [
                ("RECV_ACT", 0.0, 1.5),
                ("F", 1.5, 2.5),
                ("BW", 2.5, 4.5),
                ("SEND_GRAD", 4.5, 5.0),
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

    def test_a_pair_arrives_at_the_same_instant_on_both_sides(self):
        """一对收发的 `end_time`（到达时刻）必须两边相同；`start_time` 可以不同。

        两边取的是同样那两个 post 时刻的较大者加同一个链路耗时，所以到达时刻必然相同。
        post 时刻则各是各的 —— 谁先走到谁先挂上。
        """
        plan = prepared(4, 4)
        config = fx.config_for(plan)
        add_time(plan, config)
        pairs = {}
        for stage, nodes in enumerate(plan.stages):
            for node in nodes:
                if node.op.is_communication():
                    pairs.setdefault(node.comm_pair_id, []).append((stage, node))
        self.assertTrue(pairs)
        differing_starts = 0
        for pair_id, members in sorted(pairs.items()):
            with self.subTest(comm_pair_id=pair_id):
                self.assertEqual(len(members), 2)
                (stage_a, node_a), (stage_b, node_b) = members
                self.assertEqual(node_a.end_time, node_b.end_time)
                link = config.cost_comm[min(stage_a, stage_b)]
                self.assertAlmostEqual(
                    node_a.end_time,
                    max(node_a.start_time, node_b.start_time) + link,
                )
                if node_a.start_time != node_b.start_time:
                    differing_starts += 1
        # 真的存在两端 post 时刻不同的传输，否则这条测试等于没测到那一半。
        self.assertGreater(differing_starts, 0)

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

    def test_the_link_cost_is_charged_once_per_transfer(self):
        """链路耗时只算一次，而且算在"到达"上，不是算成节点的时长。"""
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
        for stage, nodes in enumerate(plan.stages):
            for node in nodes:
                if not node.op.is_communication():
                    continue
                link = min(stage, node.comm_peer_stage)
                peer = self._peer_of(plan, node)
                with self.subTest(stage=stage, op=node.op.name, mb=node.mb):
                    self.assertAlmostEqual(
                        node.end_time,
                        max(node.start_time, peer.start_time) + config.cost_comm[link],
                    )
                    # 到达不早于本端 post 加链路耗时；"多出来的"只能是等对端 post。
                    self.assertGreaterEqual(
                        node.end_time, node.start_time + config.cost_comm[link] - 1e-9
                    )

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

    def test_all_shapes_are_fully_scheduled_and_consistent(self):
        """九种形状的不变量。非阻塞模型下要分清三件事：

        * **计算节点**占着本 stage 的时间线：时长等于 cost，而且同一个 stage 上的计算
          节点首尾相接、不重叠。
        * **通信节点不占本 stage 的时间线**：它的 `start_time`（post 时刻）就是本 stage
          上它前面那个计算节点的结束时刻（队首就是 0），所以一段连续的通信节点全部在同
          一时刻 post —— **同一批内并发**。
        * **等待在消费点**：消费某个接收的计算节点，开始时刻不早于那个接收的到达时刻。
        """
        for num_stages, num_microbatches in SHAPES:
            with self.subTest(num_stages=num_stages, num_microbatches=num_microbatches):
                plan = prepared(num_stages, num_microbatches)
                config = fx.config_for(plan)
                self.assertIs(add_time(plan, config), plan)
                for stage, nodes in enumerate(plan.stages):
                    compute_end = 0.0
                    for index, node in enumerate(nodes):
                        self.assertIsNotNone(node.start_time)
                        self.assertIsNotNone(node.end_time)
                        if node.op.is_computation():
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
                            # post 时刻 = 本 stage 上它前面那个计算节点的结束时刻。
                            self.assertEqual(node.start_time, compute_end)
                            # 到达不早于 post 加链路耗时。
                            link = config.cost_comm[min(stage, node.comm_peer_stage)]
                            self.assertGreaterEqual(
                                node.end_time, node.start_time + link - 1e-9
                            )
                    # 同一段连续的通信节点，post 时刻全都一样（批内并发）。
                    for group in _groups(nodes):
                        starts = {nodes[i].start_time for i in group}
                        self.assertEqual(len(starts), 1)
                # 等待发生在消费点：消费者不早于它那个接收的到达时刻。
                for stage, nodes in enumerate(plan.stages):
                    arrival = {}
                    for node in nodes:
                        if node.op.is_recv():
                            consumer = OpType.F if node.op is OpType.RECV_ACT else OpType.BW
                            arrival[(consumer, node.layer_group, node.mb)] = node.end_time
                    for node in nodes:
                        if not node.op.is_computation():
                            continue
                        wanted = arrival.get((node.op, node.layer_group, node.mb))
                        if wanted is not None:
                            self.assertGreaterEqual(node.start_time, wanted - 1e-9)
                        prev_key = node.get_prev_key(plan.num_layer_groups)
                        if prev_key is None:
                            continue
                        prev = self._find_key(plan, prev_key)
                        self.assertGreaterEqual(node.start_time, prev.end_time - 1e-9)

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
        # 所有接收都在 0 时刻 post（它们在队首、连成一段），而到达时刻各不相同。
        self.assertEqual({r.start_time for r in recvs}, {0.0})
        self.assertEqual(len({r.end_time for r in recvs}), len(recvs))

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
        # 两个卡住的队首都是计算节点，而且各自说清在等什么：
        # 一个在等某个接收到达（消费点），一个在等前驱。
        self.assertIn("在等它要消费的那个 RECV_GRAD", message)
        self.assertIn("还没 post 配对的发送", message)
        self.assertIn("在等前驱 NodeKey(op=F, layer_group=0, mb=0)", message)
        for stuck in ("op=BW, mb=0, layer_group=0", "op=F, mb=0, layer_group=1"):
            self.assertIn(stuck, message)
        # 报错里不该出现"卡在某个 SEND_*/RECV_* 节点上"这种说法。
        for line in message.splitlines():
            if "卡住的位置" in line or "全部排完" in line:
                continue
            if line.strip().startswith("stage "):
                self.assertIn("op=F" if "op=F" in line else "op=BW", line)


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

    def test_a_send_whose_recv_was_deleted(self):
        # 对端不在计划里：add_time 现在排在 pass 5 前面，所以它先撞上，要说得清楚。
        plan = prepared(2, 1)
        victim = next(n for n in plan.stages[1] if n.op is OpType.RECV_ACT)
        plan.stages[1].remove(victim)
        with self.assertRaises(PlanValidationError) as caught:
            add_time(plan, fx.config_for(plan))
        message = str(caught.exception)
        self.assertIn("收发不配对", message)
        self.assertIn(f"comm_pair_id={victim.comm_pair_id}", message)
        self.assertIn("validate_comm", message)


if __name__ == "__main__":
    unittest.main()
