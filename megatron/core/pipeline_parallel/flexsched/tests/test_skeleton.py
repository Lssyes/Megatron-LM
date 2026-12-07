# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""骨架自检：包能导入，许可证归属和上游改动清单都在。

**"没有偷用重依赖"那条检查退到 `test_pure_half_needs_no_torch.py` 了**，原来在这里的
`test_no_heavy_dependency_imported` 已删。理由：它读的是**全局** `sys.modules`，所以它
**天生对测试执行顺序敏感**——别的测试文件（哪怕是合法地）往 `sys.modules` 里放过
`megatron` 这个键，它就红，而那种红会把调试的人送到**错的文件**去。一个会随执行顺序变红的
检查，提供的信息比它造成的噪音少。

新那条不依赖全局状态：它在**子进程**里把 `torch` 变成不可 import，再逐个 import 纯那一半，
而且**先证明那个拦截器真的拦得住**。所以它的绿是可复现的绿。
"""

from __future__ import annotations

import unittest
from pathlib import Path

import flexsched

_PACKAGE_DIR = Path(flexsched.__file__).resolve().parent


class TestPackageSkeleton(unittest.TestCase):
    def test_package_imports(self) -> None:
        self.assertTrue(_PACKAGE_DIR.is_dir())

    def test_license_notice_present(self) -> None:
        notice = _PACKAGE_DIR / "LICENSE-NOTICE.md"
        self.assertTrue(notice.is_file(), f"缺少许可证归属文件：{notice}")
        text = notice.read_text(encoding="utf-8")
        self.assertIn("BSD-3-Clause", text)
        self.assertIn("Portions derived from sail-sg/zero-bubble-pipeline-parallelism", text)

    def test_upstream_change_ledger_present(self) -> None:
        ledger = _PACKAGE_DIR / "上游改动清单.md"
        self.assertTrue(ledger.is_file(), f"缺少上游改动清单：{ledger}")
        self.assertIn("| 文件 | 行 | 为什么非改不可 | 哪个 PR |", ledger.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
