# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""在飞张量表的记账。用假张量就能测全——这是把它和 torch 分开的好处。"""

from __future__ import annotations

import unittest
from dataclasses import dataclass

from flexsched.runtime.buffers import MicrobatchBuffers, Slot


@dataclass(frozen=True)
class FakeTensor:
    """只带一个标签的假张量：记账逻辑不关心里面是什么。"""

    label: str


class TestPutAndTake(unittest.TestCase):
    def setUp(self) -> None:
        self.buffers = MicrobatchBuffers()

    def test_round_trip(self) -> None:
        value = FakeTensor("out-3")
        self.buffers.put(Slot.OUTPUT, 3, value)
        self.assertIs(self.buffers.take(Slot.OUTPUT, 3), value)

    def test_take_removes_it(self) -> None:
        self.buffers.put(Slot.OUTPUT, 3, FakeTensor("out-3"))
        self.buffers.take(Slot.OUTPUT, 3)
        self.assertFalse(self.buffers.holds(Slot.OUTPUT, 3))
        with self.assertRaises(KeyError):
            self.buffers.take(Slot.OUTPUT, 3)

    def test_peek_keeps_it(self) -> None:
        """`DEALLOCATE` 用 peek：那一步之后反向还要拿同一个对象。"""
        value = FakeTensor("out-3")
        self.buffers.put(Slot.OUTPUT, 3, value)
        self.assertIs(self.buffers.peek(Slot.OUTPUT, 3), value)
        self.assertIs(self.buffers.peek(Slot.OUTPUT, 3), value)
        self.assertIs(self.buffers.take(Slot.OUTPUT, 3), value)

    def test_slots_are_independent(self) -> None:
        self.buffers.put(Slot.INPUT, 0, FakeTensor("in-0"))
        self.buffers.put(Slot.OUTPUT, 0, FakeTensor("out-0"))
        self.assertEqual(self.buffers.take(Slot.INPUT, 0).label, "in-0")
        self.assertEqual(self.buffers.take(Slot.OUTPUT, 0).label, "out-0")

    def test_not_fifo_but_keyed_by_microbatch(self) -> None:
        """**按微批号取**，不是 FIFO。上游 1F1B 的 `pop(0)` 是它自己的性质。"""
        for mb in (0, 1, 2):
            self.buffers.put(Slot.OUTPUT, mb, FakeTensor(f"out-{mb}"))
        self.assertEqual(self.buffers.take(Slot.OUTPUT, 2).label, "out-2")
        self.assertEqual(self.buffers.take(Slot.OUTPUT, 0).label, "out-0")
        self.assertEqual(self.buffers.take(Slot.OUTPUT, 1).label, "out-1")

    def test_none_is_a_real_value(self) -> None:
        """首段的 `input_tensor` 就是 ``None``，存进来也要能原样取出。"""
        self.buffers.put(Slot.INPUT, 0, None)
        self.assertTrue(self.buffers.holds(Slot.INPUT, 0))
        self.assertIsNone(self.buffers.take(Slot.INPUT, 0))

    def test_microbatches_lists_what_is_held(self) -> None:
        for mb in (5, 1, 3):
            self.buffers.put(Slot.OUTPUT, mb, FakeTensor(str(mb)))
        self.assertEqual(self.buffers.microbatches(Slot.OUTPUT), (1, 3, 5))
        self.assertEqual(self.buffers.microbatches(Slot.INPUT), ())


class TestRejects(unittest.TestCase):
    def setUp(self) -> None:
        self.buffers = MicrobatchBuffers()

    def test_putting_twice_is_refused(self) -> None:
        """同一个微批前向了两次、或者收了两次同一份梯度——都是调度表错误。"""
        self.buffers.put(Slot.OUTPUT, 1, FakeTensor("a"))
        with self.assertRaises(KeyError) as caught:
            self.buffers.put(Slot.OUTPUT, 1, FakeTensor("b"))
        self.assertIn("OUTPUT", str(caught.exception))
        self.assertIn("1", str(caught.exception))

    def test_taking_what_was_never_put_names_what_is_held(self) -> None:
        self.buffers.put(Slot.OUTPUT, 7, FakeTensor("a"))
        with self.assertRaises(KeyError) as caught:
            self.buffers.take(Slot.OUTPUT, 2)
        message = str(caught.exception)
        self.assertIn("OUTPUT", message)
        self.assertIn("[7]", message)

    def test_a_string_slot_is_refused(self) -> None:
        """用枚举而不是字符串，就是为了打错名字当场报错。"""
        for bad in ("OUTPUT", "output", 0, None):
            with self.subTest(slot=bad):
                with self.assertRaises(TypeError):
                    self.buffers.put(bad, 0, FakeTensor("a"))
                with self.assertRaises(TypeError):
                    self.buffers.take(bad, 0)


class TestAssertEmpty(unittest.TestCase):
    def test_empty_passes(self) -> None:
        MicrobatchBuffers().assert_empty()

    def test_leftovers_are_listed(self) -> None:
        """少反向一个微批、发完忘了销号，都在这一步变成带微批号的报错。"""
        buffers = MicrobatchBuffers()
        buffers.put(Slot.OUTPUT, 3, FakeTensor("a"))
        buffers.put(Slot.INPUT_GRAD, 1, FakeTensor("b"))
        with self.assertRaises(AssertionError) as caught:
            buffers.assert_empty()
        message = str(caught.exception)
        self.assertIn("还剩 2 个", message)
        self.assertIn("OUTPUT 的微批 3", message)
        self.assertIn("INPUT_GRAD 的微批 1", message)

    def test_where_shows_up_in_the_message(self) -> None:
        buffers = MicrobatchBuffers()
        buffers.put(Slot.OUTPUT, 0, FakeTensor("a"))
        with self.assertRaises(AssertionError) as caught:
            buffers.assert_empty(where="第 3 轮结束")
        self.assertIn("第 3 轮结束", str(caught.exception))

    def test_a_full_round_leaves_nothing(self) -> None:
        """照一个中间段的生命周期走一遍：收激活、前向、发激活、收梯度、反向、发梯度。"""
        buffers = MicrobatchBuffers()
        for mb in range(3):
            buffers.put(Slot.INPUT, mb, FakeTensor(f"in-{mb}"))
            buffers.put(Slot.OUTPUT, mb, FakeTensor(f"out-{mb}"))
        for mb in range(3):
            buffers.peek(Slot.OUTPUT, mb)  # 发给下游
            buffers.peek(Slot.OUTPUT, mb)  # deallocate
        for mb in range(3):
            buffers.put(Slot.OUTPUT_GRAD, mb, FakeTensor(f"grad-{mb}"))
            buffers.take(Slot.INPUT, mb)
            buffers.take(Slot.OUTPUT, mb)
            buffers.take(Slot.OUTPUT_GRAD, mb)
            buffers.put(Slot.INPUT_GRAD, mb, FakeTensor(f"ingrad-{mb}"))
            buffers.take(Slot.INPUT_GRAD, mb)
        self.assertEqual(len(buffers), 0)
        buffers.assert_empty()


@dataclass
class FakeHandle:
    """假的通信 handle：只记有没有被 wait 过。"""

    label: str
    waited: bool = False

    def wait(self) -> None:
        self.waited = True


class TestHandleBookkeeping(unittest.TestCase):
    """非阻塞收发的 handle 记账（技术方案 12.2）。

    记账机制和在飞张量那四格**完全一样**，所以"断言所有 handle 都清空了"是一句话的事。
    这几条测的就是那句话真的守得住。
    """

    def setUp(self) -> None:
        self.buffers = MicrobatchBuffers()

    def test_the_four_handle_slots_are_independent(self) -> None:
        slots = (
            Slot.SEND_ACT_HANDLE,
            Slot.SEND_GRAD_HANDLE,
            Slot.RECV_ACT_HANDLE,
            Slot.RECV_GRAD_HANDLE,
        )
        for slot in slots:
            self.buffers.put(slot, 0, FakeHandle(slot.name))
        for slot in slots:
            self.assertEqual(self.buffers.take(slot, 0).label, slot.name)

    def test_a_send_handle_and_a_grad_send_handle_coexist_for_one_microbatch(self) -> None:
        """同一个微批可能既发激活又发梯度，两个 handle 不能互相顶掉。"""
        self.buffers.put(Slot.SEND_ACT_HANDLE, 2, FakeHandle("act"))
        self.buffers.put(Slot.SEND_GRAD_HANDLE, 2, FakeHandle("grad"))
        self.assertEqual(self.buffers.take(Slot.SEND_ACT_HANDLE, 2).label, "act")
        self.assertEqual(self.buffers.take(Slot.SEND_GRAD_HANDLE, 2).label, "grad")

    def test_an_unwaited_send_handle_is_caught_at_the_end_of_the_round(self) -> None:
        """**12.2 的核心**：send handle 没等到就走完一轮，必须被抓住。

        zero-bubble 把 send handle 丢掉又照样 deallocate，那在 isend 没完成时是
        use-after-free。这条测试保证"丢掉"在我们这里会变成一个带微批号的报错。
        """
        self.buffers.put(Slot.SEND_ACT_HANDLE, 1, FakeHandle("act-1"))
        with self.assertRaises(AssertionError) as caught:
            self.buffers.assert_empty()
        message = str(caught.exception)
        self.assertIn("SEND_ACT_HANDLE", message)
        self.assertIn("1", message)

    def test_an_unconsumed_recv_handle_is_caught(self) -> None:
        """recv handle 没人消费也要抓住——那意味着收来的东西没有谁在用。"""
        self.buffers.put(Slot.RECV_GRAD_HANDLE, 3, FakeHandle("grad-3"))
        with self.assertRaises(AssertionError) as caught:
            self.buffers.assert_empty()
        self.assertIn("RECV_GRAD_HANDLE", message := str(caught.exception))
        self.assertIn("3", message)

    def test_a_full_non_blocking_round_leaves_nothing(self) -> None:
        """照一个中间段在非阻塞模型下的完整生命周期走一遍。

        顺序照运行时的动作串：post 收激活 → 等它、前向 → post 发激活和收梯度 →
        等发激活的 handle、deallocate → 等收梯度的 handle、反向 → post 发梯度 →
        走完一轮前等发梯度的 handle。
        """
        handles = []
        for mb in range(3):
            # post 收激活
            recv_act = FakeHandle(f"recv-act-{mb}")
            handles.append(recv_act)
            self.buffers.put(Slot.RECV_ACT_HANDLE, mb, recv_act)
            self.buffers.put(Slot.INPUT, mb, FakeTensor(f"in-{mb}"))

            # 消费点：先等 handle 再算
            self.buffers.take(Slot.RECV_ACT_HANDLE, mb).wait()
            self.buffers.take(Slot.INPUT, mb)
            self.buffers.put(Slot.OUTPUT, mb, FakeTensor(f"out-{mb}"))

            # post 发激活 + 收梯度（一批）
            send_act = FakeHandle(f"send-act-{mb}")
            recv_grad = FakeHandle(f"recv-grad-{mb}")
            handles += [send_act, recv_grad]
            self.buffers.put(Slot.SEND_ACT_HANDLE, mb, send_act)
            self.buffers.put(Slot.RECV_GRAD_HANDLE, mb, recv_grad)
            self.buffers.put(Slot.OUTPUT_GRAD, mb, FakeTensor(f"grad-{mb}"))

            # 释放那块张量之前先等它的 send handle（12.2）
            self.buffers.take(Slot.SEND_ACT_HANDLE, mb).wait()

            # 反向：先等收梯度的 handle
            self.buffers.take(Slot.RECV_GRAD_HANDLE, mb).wait()
            self.buffers.take(Slot.OUTPUT_GRAD, mb)
            self.buffers.take(Slot.OUTPUT, mb)
            self.buffers.put(Slot.INPUT_GRAD, mb, FakeTensor(f"ingrad-{mb}"))

            # post 发梯度
            send_grad = FakeHandle(f"send-grad-{mb}")
            handles.append(send_grad)
            self.buffers.put(Slot.SEND_GRAD_HANDLE, mb, send_grad)

        # 走完一轮：把还没等到的 send handle 全等到，对应的张量才可以不要
        for mb in self.buffers.microbatches(Slot.SEND_GRAD_HANDLE):
            self.buffers.take(Slot.SEND_GRAD_HANDLE, mb).wait()
            self.buffers.take(Slot.INPUT_GRAD, mb)

        self.buffers.assert_empty()
        self.assertTrue(all(handle.waited for handle in handles), "有 handle 没被 wait 过")


if __name__ == "__main__":
    unittest.main()
