# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`flexsched.comm_flush.should_flush`：攒批判据本身的真值表。

判据只有两条：下一个节点不是通信节点，或者下一个计算节点正要用当前这个接收。
"""

from __future__ import annotations

import unittest

from flexsched.comm_flush import should_flush
from flexsched.graph import Node, OpType


def comm(op, layer_group=0, mb=0, stage=0):
    return Node(op=op, stage=stage, mb=mb, layer_group=layer_group,
                comm_peer_stage=stage + 1, comm_pair_id=0)


def compute(op, layer_group=0, mb=0, stage=0):
    return Node(op=op, stage=stage, mb=mb, layer_group=layer_group)


class ShouldFlushTest(unittest.TestCase):
    def test_flushes_when_there_is_no_next_node(self):
        self.assertTrue(should_flush(comm(OpType.SEND_ACT), None, None, False))

    def test_flushes_when_the_next_node_is_a_computation(self):
        node = comm(OpType.SEND_ACT)
        following = compute(OpType.F, layer_group=0, mb=0)
        self.assertTrue(should_flush(node, following, following, False))

    def test_keeps_accumulating_behind_another_communication_node(self):
        # 发送节点后面还是通信节点，而且发送没有"谁要用它"这回事 → 继续攒。
        node = comm(OpType.SEND_ACT, layer_group=0, mb=0)
        following = comm(OpType.RECV_GRAD, layer_group=0, mb=0)
        next_compute = compute(OpType.BW, layer_group=0, mb=0)
        self.assertFalse(should_flush(node, following, next_compute, False))

    def test_flushes_when_the_next_computation_uses_this_recv(self):
        # RECV_ACT(g, m) 的消费者就是 F(g, m)（决策表 4.8）。
        node = comm(OpType.RECV_ACT, layer_group=1, mb=3)
        following = comm(OpType.SEND_ACT, layer_group=1, mb=2)
        next_compute = compute(OpType.F, layer_group=1, mb=3)
        self.assertTrue(should_flush(node, following, next_compute, False))

    def test_recv_grad_is_consumed_by_the_matching_backward(self):
        node = comm(OpType.RECV_GRAD, layer_group=2, mb=5)
        following = comm(OpType.SEND_GRAD, layer_group=2, mb=4)
        next_compute = compute(OpType.BW, layer_group=2, mb=5)
        self.assertTrue(should_flush(node, following, next_compute, False))

    def test_does_not_flush_for_a_different_microbatch(self):
        node = comm(OpType.RECV_ACT, layer_group=1, mb=3)
        following = comm(OpType.RECV_ACT, layer_group=1, mb=4)
        next_compute = compute(OpType.F, layer_group=1, mb=9)
        self.assertFalse(should_flush(node, following, next_compute, False))

    def test_does_not_flush_for_a_different_layer_group(self):
        node = comm(OpType.RECV_ACT, layer_group=1, mb=3)
        following = comm(OpType.RECV_ACT, layer_group=1, mb=4)
        next_compute = compute(OpType.F, layer_group=2, mb=3)
        self.assertFalse(should_flush(node, following, next_compute, False))

    def test_does_not_flush_when_the_op_kind_differs(self):
        # 接收的是激活，下一个计算是反向 → 不是它要的那份数据。
        node = comm(OpType.RECV_ACT, layer_group=1, mb=3)
        following = comm(OpType.RECV_ACT, layer_group=1, mb=4)
        next_compute = compute(OpType.BW, layer_group=1, mb=3)
        self.assertFalse(should_flush(node, following, next_compute, False))

    def test_no_next_computation_at_all(self):
        node = comm(OpType.RECV_ACT, layer_group=1, mb=3)
        following = comm(OpType.SEND_ACT, layer_group=1, mb=3)
        self.assertFalse(should_flush(node, following, None, False))

    def test_forward_only_means_nobody_consumes_a_gradient(self):
        # 只做前向时反向不执行，所以 RECV_GRAD 不会被"正要用"，第 2 条判据不成立。
        node = comm(OpType.RECV_GRAD, layer_group=2, mb=5)
        following = comm(OpType.SEND_GRAD, layer_group=2, mb=4)
        next_compute = compute(OpType.BW, layer_group=2, mb=5)
        self.assertTrue(should_flush(node, following, next_compute, False))
        self.assertFalse(should_flush(node, following, next_compute, True))

    def test_forward_only_does_not_change_the_activation_side(self):
        node = comm(OpType.RECV_ACT, layer_group=1, mb=3)
        following = comm(OpType.SEND_ACT, layer_group=1, mb=2)
        next_compute = compute(OpType.F, layer_group=1, mb=3)
        self.assertTrue(should_flush(node, following, next_compute, True))

    def test_computation_node_is_a_usage_error(self):
        node = compute(OpType.F)
        with self.assertRaises(ValueError) as caught:
            should_flush(node, None, None, False)
        self.assertIn("只对通信节点有意义", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
