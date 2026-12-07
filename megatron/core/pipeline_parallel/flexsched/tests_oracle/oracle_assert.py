# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""「报错消息说得出卡在哪」怎么判。

卡要求反例测试断言两件事：检查器抛异常，**而且**异常消息里有足以定位的信息（至少是
stage 号和出问题的节点）。第二件事容易写成废话，所以这里把判法定死：

* op 名按**子串**找（`F`、`BW`、`SEND_ACT` …）。不用 `\\b` 单词边界——中文字在 Python 的
  `re` 里也算 `\\w`，`节点F` 中间没有单词边界，拿边界去匹配会把一条好消息判成坏的。
* 数字（stage 号、微批号）按**独立的数**找：左右都不许紧跟数字或小数点。所以消息里写
  `mb=12` 不会被当成含有 `1`，写 `stages[2]`、`stage 2`、`stage=2` 都算含有 `2`。

另外：反例的下标尽量取得互不相同（例如 stage 2、mb 5），不然一条「出错了，1」的消息
也能蒙对，断言就没意义了。
"""

from __future__ import annotations

import re


def has_number(msg: str, value: int) -> bool:
    """消息里有没有把 `value` 当成一个独立的数写出来。"""
    return re.search(r"(?<![0-9.])%d(?![0-9.])" % value, msg) is not None


def missing_localizers(msg: str, want: dict) -> list:
    """`want` 里哪些定位信息没出现在消息里；空列表 = 全都在。"""
    gaps = []
    op = want.get("op")
    if op is not None and op not in msg:
        gaps.append("op 名 %s" % op)
    for field, label in (("where", "stage 号/层组号"), ("mb", "微批号")):
        value = want.get(field)
        if value is not None and not has_number(msg, value):
            gaps.append("%s %d" % (label, value))
    return gaps


def localizer_report(msg: str, candidates) -> str:
    """对不上时给人看的那段话；对得上返回空串。"""
    gaps = []
    for want in candidates:
        missing = missing_localizers(msg, want)
        if not missing:
            return ""
        gaps.append(
            "  要么说出 %s(stage=%s, mb=%s)，但缺了：%s"
            % (want.get("op"), want.get("where"), want.get("mb"), "、".join(missing))
        )
    return (
        "检查器报错了，但消息里说不出卡在哪，所以人看了也不知道去改什么。\n"
        "消息原文：%r\n"
        "可接受的定位信息（对上任意一组就算过）：\n%s" % (msg, "\n".join(gaps))
    )


def assert_rejects(test, run, mutant):
    """跑 `run()`，断言它抛异常、且消息能定位。返回异常消息，供调用方记录。

    `run` 是一个无参可调用，内部去调被测的 pass。这里刻意捕 `Exception`：接口文档第 9 节
    里 pass 1 用的是断言（`AssertionError`），别的 pass 是 `ValueError`，裁判不该替实现
    选异常类型——只管它拦不拦、说不说得清。
    """
    try:
        run()
    except Exception as exc:  # noqa: BLE001 —— 故意宽：见上面那段
        msg = "%s: %s" % (type(exc).__name__, exc)
        report = localizer_report(msg, mutant.localize_candidates())
        if report:
            test.fail("反例 %s（性质 %d，%s）\n%s" % (mutant.name, mutant.prop, mutant.severity, report))
        return msg
    test.fail(
        "反例 %s（性质 %d，%s）没有被拦住。\n"
        "这份计划坏在：%s\n"
        "该拦住它的是：%s\n"
        "放它过去的实现会出的事：%s"
        % (
            mutant.name,
            mutant.prop,
            mutant.severity,
            mutant.broken,
            mutant.checker,
            mutant.catches,
        )
    )
