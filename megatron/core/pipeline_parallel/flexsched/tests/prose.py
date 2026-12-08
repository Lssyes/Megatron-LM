# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""扫散文时的切分：**判的单位是句子，不是行。**

这个模块只有三个函数，而它存在是因为**同一个坑咬了三次**（决策表 4.7d）：

1. 一条跨行的引用让"扫全仓"漏了一处（卡 post-zero-leftovers）；
2. 一个"只跟踪 nvtx"的出处**断在行尾**，按行匹配看不见它（卡 post-table-final）；
3. 一条自纠说明里"差着三个数量级"**折到了下一行**，于是 NVLink 那道闸第一次跑就报了自己
   （卡 not-nvlink）。

**docstring 和 markdown 在 100 列处折行，而句子不在那里结束**——所以凡是"某句话必须同时带
某个标记"的闸，都该按句子判。**本模块是那个判法的唯一定义**（决策表 1.6 / 卡 012：三份手抄
的谓词要收成一个有名字的定义）。

归一化**等长**：换行和 `#` 都换成空格，**不删字符**，所以匹配到的偏移量能直接换算回原文
行号——报错时还能指出是哪一行。
"""

from __future__ import annotations

import re

#: 句子的边界。中文句号/问号/叹号；markdown 表格行没有句号，于是整块表算一句，
#: 这对"标记要在同一句里"这个判法是偏宽的一侧，不是偏严的一侧。
SENTENCE = re.compile(r"[^。！？]+[。！？]?")


def flatten(text: str, is_python: bool) -> str:
    """等长归一化：换行换成空格；Python 源码里再把 `#` 换成空格（注释符落在词中间）。"""
    flat = text.replace("\n", " ")
    if is_python:
        flat = flat.replace("#", " ")
    return flat


def spans(text: str, is_python: bool) -> "list[tuple[int, str]]":
    """返回 `[(句子在原文里的起始偏移, 句子)]`。

    偏移量能这么用，**全靠归一化是等长的**：想知道句子里某个字在第几行，把句内偏移加上
    这个起始偏移，再数前面有多少换行就行（`line_of` 干这件事）。报错时指着**那个数**而不是
    句子开头，差别不小：一句话可以折过好几行，而裁判套里一句话甚至能跨到代码里去。
    """
    flat = flatten(text, is_python)
    return [(match.start(), match.group()) for match in SENTENCE.finditer(flat)]


def line_of(text: str, offset: int) -> int:
    """原文里某个偏移在第几行（从 1 数）。"""
    return text.count("\n", 0, offset) + 1


def sentences(text: str, is_python: bool) -> "list[tuple[int, str]]":
    """返回 `[(行号, 句子)]`。行号按句子**起点**算。"""
    return [(line_of(text, start), sentence) for start, sentence in spans(text, is_python)]


def squeeze(sentence: str) -> str:
    """报错时用：把句子里的连续空白压成一格，好放进一行错误信息。"""
    return " ".join(sentence.split())
