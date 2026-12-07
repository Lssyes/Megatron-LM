# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""热身的 post 次序：**所有 rank 碰组的顺序必须一致**。

**这个文件存在的理由**：2026-12-07 真机上流水线在第一次通信处挂住 40 秒零进展，而本机 564 条
测试一条都没报。病根是"热身的组顺序按 rank 奇偶相反"——**而那件事是纯组合问题，本机完全
推演得到**。它之所以漏到真机，是因为那个顺序当时写在 `transport.py` 里，而那个文件本机一行
都执行不到。现在顺序搬到了 `p2p_order`（纯 Python），于是能钉住。

**这里一个 torch 替身都没有。** 测的是"哪个 rank 按什么顺序碰哪个角色的组"，那是整数和字符串
的事，不需要 NCCL。真正要 NCCL 的那部分（组顺序一致之后到底还会不会挂）只有真机能答。

最后一组测试**故意把出 bug 那个顺序复现出来**，并断言判据能把它判成错的——否则这些测试就只是
"当前实现等于当前实现"（决策表 3.10：夹具不许停在缺陷看不见的那个点上）。
"""

from __future__ import annotations

import ast
import pathlib
import unittest

from flexsched.runtime import p2p_order


def topology(num_stages: int):
    """每个 pp rank 有没有 prev / next（第一版线性、不环回）。"""
    return [
        (rank, rank > 0, rank < num_stages - 1) for rank in range(num_stages)
    ]


def slots_used(pp_rank: int, has_prev: bool, has_next: bool):
    """这个 rank 实际会用的槽位：`[(槽位下标, kind, to_next, 角色)]`。"""
    used = []
    for slot, (kind, to_next) in enumerate(p2p_order.bootstrap_steps(pp_rank)):
        if to_next and not has_next:
            continue
        if not to_next and not has_prev:
            continue
        used.append((slot, kind, to_next, p2p_order.group_role(kind, pp_rank)))
    return used


class TheInvariantThatFailedOnHardwareTest(unittest.TestCase):
    """**这一组就是那次死锁的判据。**"""

    def test_at_pp_two_every_rank_touches_the_groups_in_the_same_order(self) -> None:
        """**S == 2 时**所有 rank 的"碰组顺序"必须逐项相同——那次挂住就是这一条不成立。

        ⚠️ **为什么只对 S == 2 断言**（我第一版把它写成"所有 S"，自己的测试当场打回来了）：
        两个角色映射到**不同对象**只在 `pp_group.size() == 2` 时发生（`_pick_groups` 里
        `other = pp_group` 是默认值，只有 size == 2 才换成 `WORLD`）。S ≥ 3 时两个角色是
        **同一个 `pp_group`**，"角色顺序"就不再对应"组顺序"，断言它相等是**比要守的东西更紧**
        ——而那种断言会在一次无害的重构上红，然后被人放松掉，连真正要守的那条一起放松。

        S ≥ 3 真正要守的是下面那条"两个端点同槽位 + 同角色"，它对所有 S 都查了。
        """
        sequences = {
            rank: p2p_order.role_sequence(rank, has_prev, has_next)
            for rank, has_prev, has_next in topology(2)
        }
        self.assertEqual(
            len(set(sequences.values())), 1, f"S=2 下各 rank 的组顺序不一致：{sequences}"
        )

    def test_at_three_or_more_stages_the_role_order_may_differ_and_that_is_fine(self) -> None:
        """S ≥ 3 时"角色顺序"确实会不一样，而**那无害**——把这件事明写出来，免得以后有人
        看到不一致就去"修"它。

        不一致出在**末段恰好是偶数 rank**的时候（S = 5、7、9……）：它跳掉的是 next 那两个槽位，
        剩下 `(RECV, prev)`、`(SEND, prev)`，角色序列就成了 `EROS, ESOR`——和别人相反。
        **而 S ≥ 3 时这两个角色是同一个 `pp_group`**，所以"顺序相反"在真机上根本不存在。
        """
        sequences = {
            rank: p2p_order.role_sequence(rank, has_prev, has_next)
            for rank, has_prev, has_next in topology(5)
        }
        self.assertEqual(
            sequences[4],
            (p2p_order.EVEN_RECV_ODD_SEND, p2p_order.EVEN_SEND_ODD_RECV),
            "末段是偶数 rank 时序列确实反过来——这一条在记录事实，不是在要求它",
        )
        self.assertNotEqual(sequences[3], sequences[4])

    def test_at_pp_two_both_ranks_start_on_the_same_role(self) -> None:
        """把那次死锁的现场单独钉一条：**第一个碰的组**必须是同一个角色。

        出 bug 时 rank 0 先碰 `pp_group`、rank 1 先碰 `WORLD`（PP == 2 时那是两个不同的
        communicator），于是两边建 communicator 的顺序相反。
        """
        first = [
            p2p_order.role_sequence(rank, has_prev, has_next)[0]
            for rank, has_prev, has_next in topology(2)
        ]
        self.assertEqual(first, [p2p_order.EVEN_SEND_ODD_RECV] * 2, first)

    def test_both_ends_of_a_channel_land_in_the_same_slot(self) -> None:
        """一条通道的两个端点必须在**同一个槽位**上，而且**算出同一个角色**。

        角色不同就是两头用不同的组——消息永远配不上，**而且不报错**。槽位不同则是
        communicator 的建立被排到不同的时间点上，也就是这次这个 bug 的一般形式。
        """
        for num_stages in (2, 3, 4, 5, 8):
            used = {
                rank: slots_used(rank, has_prev, has_next)
                for rank, has_prev, has_next in topology(num_stages)
            }
            for low in range(num_stages - 1):
                high = low + 1
                # low 发给 next，high 从 prev 收：同一条通道。
                low_send = [s for s in used[low] if s[1] == p2p_order.SEND and s[2]]
                high_recv = [s for s in used[high] if s[1] == p2p_order.RECV and not s[2]]
                # low 从 next 收，high 发给 prev：另一条方向。
                low_recv = [s for s in used[low] if s[1] == p2p_order.RECV and s[2]]
                high_send = [s for s in used[high] if s[1] == p2p_order.SEND and not s[2]]
                for name, one, other in (
                    ("低→高", low_send, high_recv),
                    ("高→低", low_recv, high_send),
                ):
                    with self.subTest(S=num_stages, pair=(low, high), direction=name):
                        self.assertEqual(len(one), 1, one)
                        self.assertEqual(len(other), 1, other)
                        self.assertEqual(one[0][0], other[0][0], "槽位必须相同")
                        self.assertEqual(one[0][3], other[0][3], "角色必须相同")

    def test_the_second_group_only_exists_at_pp_two(self) -> None:
        """**这一条是在钉监工问的"S ≥ 3 走的是哪条路"**：那条路上只有一个组。

        `_pick_groups` 里 `other` 的默认值就是 `pp_group`，只有 `size() == 2` 且后端不是 ucc
        时才换成 `WORLD`。所以 S ≥ 3 时两个角色是同一个对象，**这个 bug 构造上不可能发生**，
        而这次改动也没碰那一侧的组选择。按 `ast` 查（`transport.py` 要 torch，本机 import 不了）。
        """
        source = (
            pathlib.Path(p2p_order.__file__).resolve().parent / "transport.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(source)
        picker = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_pick_groups"
        ]
        self.assertEqual(len(picker), 1)
        body = ast.unparse(picker[0])
        self.assertIn("other = pp_group", body)
        self.assertIn("pp_group.size() == 2", body)
        self.assertIn("torch.distributed.group.WORLD", body)
        # `WORLD` 只许在那个 size == 2 的条件体里出现。
        guarded = [
            node
            for node in ast.walk(picker[0])
            if isinstance(node, ast.If) and "size() == 2" in ast.unparse(node.test)
        ]
        self.assertEqual(len(guarded), 1)
        self.assertIn("WORLD", ast.unparse(guarded[0]))

    def test_a_middle_stage_uses_all_four_slots(self) -> None:
        """中间段 prev 和 next 都有，所以四个槽位一个都不跳（和 S == 2 走不同分支）。"""
        used = slots_used(1, has_prev=True, has_next=True)
        self.assertEqual([slot for slot, _, _, _ in used], [0, 1, 2, 3])

    def test_a_boundary_stage_uses_two(self) -> None:
        for rank, has_prev, has_next in ((0, False, True), (1, True, False)):
            with self.subTest(rank=rank):
                used = slots_used(rank, has_prev, has_next)
                self.assertEqual([slot for slot, _, _, _ in used], [0, 3])


class MatchesUpstreamTest(unittest.TestCase):
    """槽位顺序是**照抄**上游 `_p2p_ops`（`p2p_communication.py:87-134`）的，逐条钉住。"""

    def test_even_order(self) -> None:
        self.assertEqual(
            p2p_order.bootstrap_steps(0),
            (
                (p2p_order.SEND, True),  # send_next
                (p2p_order.RECV, False),  # recv_prev
                (p2p_order.SEND, False),  # send_prev
                (p2p_order.RECV, True),  # recv_next
            ),
        )

    def test_odd_order(self) -> None:
        self.assertEqual(
            p2p_order.bootstrap_steps(1),
            (
                (p2p_order.RECV, False),  # recv_prev
                (p2p_order.SEND, True),  # send_next
                (p2p_order.RECV, True),  # recv_next
                (p2p_order.SEND, False),  # send_prev
            ),
        )

    def test_the_two_orders_are_different_but_the_role_order_is_not(self) -> None:
        """上游那个"按奇偶相反的 op 顺序"**正是为了**让组顺序一致——这一条把两件事都钉上。"""
        self.assertNotEqual(p2p_order.bootstrap_steps(0), p2p_order.bootstrap_steps(1))
        roles = [
            tuple(p2p_order.group_role(kind, rank) for kind, _ in p2p_order.bootstrap_steps(rank))
            for rank in (0, 1)
        ]
        self.assertEqual(roles[0], roles[1])
        self.assertEqual(
            roles[0],
            (
                p2p_order.EVEN_SEND_ODD_RECV,
                p2p_order.EVEN_RECV_ODD_SEND,
                p2p_order.EVEN_SEND_ODD_RECV,
                p2p_order.EVEN_RECV_ODD_SEND,
            ),
        )

    def test_parity_applies_to_the_rank_inside_the_group(self) -> None:
        """奇偶看的是**组内** rank（`pp_group.rank()`），不是全局 rank。

        `_pick_groups` 和这里都用组内 rank；用全局 rank 的话有 DP 时就会错配。
        """
        self.assertEqual(p2p_order.bootstrap_steps(2), p2p_order.bootstrap_steps(0))
        self.assertEqual(p2p_order.bootstrap_steps(3), p2p_order.bootstrap_steps(1))


class GroupRoleTest(unittest.TestCase):
    def test_the_parity_table(self) -> None:
        self.assertEqual(
            p2p_order.group_role(p2p_order.SEND, 0), p2p_order.EVEN_SEND_ODD_RECV
        )
        self.assertEqual(
            p2p_order.group_role(p2p_order.RECV, 0), p2p_order.EVEN_RECV_ODD_SEND
        )
        self.assertEqual(
            p2p_order.group_role(p2p_order.RECV, 1), p2p_order.EVEN_SEND_ODD_RECV
        )
        self.assertEqual(
            p2p_order.group_role(p2p_order.SEND, 1), p2p_order.EVEN_RECV_ODD_SEND
        )

    def test_a_sender_and_its_receiver_always_agree(self) -> None:
        """发的那头和收的那头必然算出同一个角色，所以必然用同一个组对象。"""
        for low in range(8):
            with self.subTest(pair=(low, low + 1)):
                self.assertEqual(
                    p2p_order.group_role(p2p_order.SEND, low),
                    p2p_order.group_role(p2p_order.RECV, low + 1),
                )

    def test_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            p2p_order.group_role("isend", 0)
        for bad in (None, "0", 0.0, True):
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    p2p_order.group_role(p2p_order.SEND, bad)
                with self.assertRaises((TypeError, ValueError)):
                    p2p_order.bootstrap_steps(bad)
        with self.assertRaises(ValueError):
            p2p_order.bootstrap_steps(-1)


class TheOldOrderWouldStillFailTest(unittest.TestCase):
    """**把出 bug 的那个顺序复现出来，断言判据抓得住它。**

    没有这一组，上面那些测试就只是"当前实现等于当前实现"——通过了也说明不了判据有效
    （决策表 3.10）。
    """

    OLD_STEPS = (
        (p2p_order.SEND, True),  # 对 next：先发
        (p2p_order.RECV, True),  # 再收
        (p2p_order.SEND, False),  # 对 prev：先发
        (p2p_order.RECV, False),  # 再收
    )

    def old_role_sequence(self, pp_rank: int, has_prev: bool, has_next: bool):
        roles = []
        for kind, to_next in self.OLD_STEPS:
            if to_next and not has_next:
                continue
            if not to_next and not has_prev:
                continue
            roles.append(p2p_order.group_role(kind, pp_rank))
        return tuple(roles)

    def test_the_old_order_breaks_the_invariant_at_pp_two(self) -> None:
        """老顺序下 PP == 2 的两个 rank 组顺序**相反**——判据必须判它不一致。"""
        sequences = {
            rank: self.old_role_sequence(rank, has_prev, has_next)
            for rank, has_prev, has_next in topology(2)
        }
        self.assertEqual(
            sequences[0], (p2p_order.EVEN_SEND_ODD_RECV, p2p_order.EVEN_RECV_ODD_SEND)
        )
        self.assertEqual(
            sequences[1], (p2p_order.EVEN_RECV_ODD_SEND, p2p_order.EVEN_SEND_ODD_RECV)
        )
        self.assertEqual(len(set(sequences.values())), 2, "判据没抓住老顺序，那它也守不住新的")

    def test_the_old_order_also_misaligned_the_slots_at_four_stages(self) -> None:
        """老顺序在 S = 4 上 (1,2) 那条通道的两头落在不同槽位——没挂是侥幸，不是设计。"""
        def old_slot(pp_rank, kind, to_next, has_prev, has_next):
            slot = 0
            for this_kind, this_to_next in self.OLD_STEPS:
                if this_to_next and not has_next:
                    continue
                if not this_to_next and not has_prev:
                    continue
                if (this_kind, this_to_next) == (kind, to_next):
                    return slot
                slot += 1
            raise AssertionError("找不到那个槽位")

        # rank1 发给 next(=2) 在它的第 0 个槽位；rank2 从 prev(=1) 收在它的第 1 个槽位。
        self.assertEqual(old_slot(1, p2p_order.SEND, True, True, True), 0)
        self.assertEqual(old_slot(2, p2p_order.RECV, False, True, True), 3)
        # 新顺序下两头对齐。
        used1 = slots_used(1, True, True)
        used2 = slots_used(2, True, True)
        send_1_to_2 = [s for s in used1 if s[1] == p2p_order.SEND and s[2]][0]
        recv_2_from_1 = [s for s in used2 if s[1] == p2p_order.RECV and not s[2]][0]
        self.assertEqual(send_1_to_2[0], recv_2_from_1[0])


class TransportActuallyUsesItTest(unittest.TestCase):
    """纯模块再对也没用，除非 `transport.py` 真的问它。按 `ast` 查（那个文件要 torch）。"""

    def setUp(self) -> None:
        self.source = (
            pathlib.Path(p2p_order.__file__).resolve().parent / "transport.py"
        ).read_text(encoding="utf-8")
        self.tree = ast.parse(self.source)

    def test_bootstrap_iterates_the_pure_schedule(self) -> None:
        self.assertIn("p2p_order.bootstrap_steps(pp_rank)", self.source)

    def test_pick_groups_asks_for_the_parity_rule_instead_of_repeating_it(self) -> None:
        """奇偶规则只许有一处定义（4.7）：`transport.py` 里不许再出现 `rank() % 2`。"""
        self.assertIn("p2p_order.group_role(", self.source)
        self.assertNotIn("% 2", self.source)

    def test_all_posts_happen_before_any_wait(self) -> None:
        """四个槽位先 post 完再等——`wait` 不许出现在那个 for 循环体里。

        原来每轮 post 完就等，那在 S = 4 上把一条通道的两头排到了不同轮次。
        """
        loops = [
            node
            for node in ast.walk(self.tree)
            if isinstance(node, ast.For)
            and "bootstrap_steps" in ast.unparse(node.iter)
        ]
        self.assertEqual(len(loops), 1)
        body = "".join(ast.unparse(statement) for statement in loops[0].body)
        self.assertNotIn(".wait()", body)

    def test_bootstrap_still_posts_individually(self) -> None:
        """仍然逐个 `isend` / `irecv`，没有悄悄换回 `batch_isend_irecv`（12.1a）。

        按 `ast` 查**调用**，不查字符串：模块 docstring 里专门有一段讲"为什么不用
        `batch_isend_irecv`"，查字符串会把那段说明判成违规（我第一版就是这么红的，和卡 008
        里 `torch.cuda.nvtx` 那次同一个形状）。
        """
        called = {
            ast.unparse(node.func)
            for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
        }
        self.assertNotIn("torch.distributed.batch_isend_irecv", called)
        for call in ("torch.distributed.isend", "torch.distributed.irecv"):
            with self.subTest(call=call):
                self.assertIn(call, called)


if __name__ == "__main__":
    unittest.main()
