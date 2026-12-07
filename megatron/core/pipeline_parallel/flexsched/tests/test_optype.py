# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`OpType` 的六个值和五个谓词。"""

from __future__ import annotations

import unittest

from flexsched.graph import OpType

COMPUTATION = (OpType.F, OpType.BW)
COMMUNICATION = (OpType.SEND_ACT, OpType.RECV_ACT, OpType.SEND_GRAD, OpType.RECV_GRAD)


class TestOpTypeMembers(unittest.TestCase):
    def test_exactly_six_values(self) -> None:
        """第一版只要六个值，一个都不多。多出来的要先过监工。"""
        self.assertEqual(
            [member.name for member in OpType],
            ["F", "BW", "SEND_ACT", "RECV_ACT", "SEND_GRAD", "RECV_GRAD"],
        )

    def test_no_zero_bubble_only_values(self) -> None:
        """B / W / R / OFFLOAD / POST_VALIDATION 都是第一版明确不做的。"""
        names = {member.name for member in OpType}
        for absent in ("B", "W", "R", "OFFLOAD", "POST_VALIDATION"):
            self.assertNotIn(absent, names)


class TestOpTypePredicates(unittest.TestCase):
    def test_is_computation(self) -> None:
        for op in COMPUTATION:
            self.assertTrue(op.is_computation(), op)
        for op in COMMUNICATION:
            self.assertFalse(op.is_computation(), op)

    def test_is_communication(self) -> None:
        for op in COMMUNICATION:
            self.assertTrue(op.is_communication(), op)
        for op in COMPUTATION:
            self.assertFalse(op.is_communication(), op)

    def test_computation_and_communication_partition_all_values(self) -> None:
        """两个谓词恰好把六个值分成两半，没有漏网也没有两边都算。"""
        for op in OpType:
            self.assertNotEqual(op.is_computation(), op.is_communication(), op)

    def test_is_send(self) -> None:
        for op in (OpType.SEND_ACT, OpType.SEND_GRAD):
            self.assertTrue(op.is_send(), op)
        for op in (OpType.RECV_ACT, OpType.RECV_GRAD, OpType.F, OpType.BW):
            self.assertFalse(op.is_send(), op)

    def test_is_recv(self) -> None:
        for op in (OpType.RECV_ACT, OpType.RECV_GRAD):
            self.assertTrue(op.is_recv(), op)
        for op in (OpType.SEND_ACT, OpType.SEND_GRAD, OpType.F, OpType.BW):
            self.assertFalse(op.is_recv(), op)

    def test_send_and_recv_partition_communication(self) -> None:
        for op in COMMUNICATION:
            self.assertNotEqual(op.is_send(), op.is_recv(), op)


class TestOpTypePeerType(unittest.TestCase):
    def test_pairs(self) -> None:
        self.assertIs(OpType.SEND_ACT.peer_type(), OpType.RECV_ACT)
        self.assertIs(OpType.RECV_ACT.peer_type(), OpType.SEND_ACT)
        self.assertIs(OpType.SEND_GRAD.peer_type(), OpType.RECV_GRAD)
        self.assertIs(OpType.RECV_GRAD.peer_type(), OpType.SEND_GRAD)

    def test_peer_of_peer_is_self(self) -> None:
        for op in COMMUNICATION:
            self.assertIs(op.peer_type().peer_type(), op, op)

    def test_raises_on_computation(self) -> None:
        """对计算节点调用 peer_type() 是用法错误。"""
        for op in COMPUTATION:
            with self.assertRaises(ValueError) as caught:
                op.peer_type()
            self.assertIn(op.name, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
