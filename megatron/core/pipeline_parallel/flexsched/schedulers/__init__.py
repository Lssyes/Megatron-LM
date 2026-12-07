# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""内置调度器。

**加一个调度器 = 新增一个文件 + 在这里加一行 import。** 不改展开器、不改注册表、不改数据
结构。契约见 `../docs/接口.md` 第 15 节。

下面每一行 import 就是那"一行注册"：被 import 的模块在自己的文件末尾调 `register`，所以
导入本包就等于把内置调度器都注册上。用显式的 import 而不是扫目录自动发现，是为了让"有哪些
调度器"在代码里一眼看得见、顺序也确定。
"""

from __future__ import annotations

from . import eager_one_f_one_b  # noqa: F401  # import 即注册
from . import h1f1b  # noqa: F401  # import 即注册
from . import manual_launch  # noqa: F401  # import 即注册
from . import manual_plan  # noqa: F401  # import 即注册
from . import one_f_one_b  # noqa: F401  # import 即注册

__all__ = [
    "eager_one_f_one_b",
    "h1f1b",
    "manual_launch",
    "manual_plan",
    "one_f_one_b",
]
