# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""本包自己的命令行参数。**所有新参数都定义在这里**，上游只加两行来调它。

为什么这么做：上游 `megatron/training/arguments.py` 是所有参数的汇总处，每加一个参数都改它
就会在合上游时反复冲突。把参数定义搬到自己的文件里，上游只留一个调用点，侵入面就压到两行
（zero-bauble 的 21 个新参数就是这么挂的）。

**纯标准库，只用 `argparse`，不依赖 torch。** 这样参数定义能和包的其余部分一起在本机测。

第一版只有一个参数。觉得该有别的，写 question 给监工，不自己加（决策表 1.6）。
"""

from __future__ import annotations

import argparse


def add_flexsched_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """把本包的参数加进 Megatron 的 parser，返回同一个 parser。

    上游 `add_megatron_arguments` 里那两行调的就是这个。它和上游其他
    `_add_*_args(parser)` 的形状一致（收 parser、返回 parser），所以插在那一串里不打眼。
    """
    group = parser.add_argument_group(title='flexsched (pipeline schedule plan)')
    group.add_argument(
        '--flexsched-plan-file',
        type=str,
        default=None,
        help='Path to the schedule plan file (YAML). When given, the flexsched runtime '
        'executes that plan instead of the built-in pipeline schedule. Omit it and '
        'nothing in flexsched is activated.',
    )
    return parser
