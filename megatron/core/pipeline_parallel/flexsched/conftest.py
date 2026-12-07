# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""让本目录下的测试能导入本包，而不触发重依赖。

本包的父包 `megatron.core.pipeline_parallel` 的 `__init__.py` 会转去 `schedules`，
那条路要 torch 和一整套分布式依赖。但 PR 1 到 5 的代码和测试是纯 Python，审阅的人
要能在自己的笔记本上跑全部测试，所以测试**不走** `megatron.core...` 这条绝对导入，
而是把本包的父目录放进 `sys.path`，按顶层包 `flexsched` 导入。

这样做只会执行 `flexsched/__init__.py`，一行重依赖都不会碰：Python 导入顶层包
`flexsched` 时不会去导入 `megatron` / `megatron.core` 这些父包。

生产代码（PR 6 的运行时）照常按 `megatron.core.pipeline_parallel.flexsched` 导入，
那时父包和重依赖本来就都在场，不受本文件影响。
"""

import sys
from pathlib import Path

# 本文件在包内，所以 parent 是包目录，parent.parent 是包的父目录。
_PACKAGE_PARENT = str(Path(__file__).resolve().parent.parent)

if _PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, _PACKAGE_PARENT)
