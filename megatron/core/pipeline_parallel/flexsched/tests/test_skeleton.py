# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""骨架自检：包能导入，许可证归属和上游改动清单都在，而且没有偷用重依赖。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import flexsched

_PACKAGE_DIR = Path(flexsched.__file__).resolve().parent

# 本包 PR 1 到 5 的代码不许依赖这两个包。
_FORBIDDEN_MODULES = ("torch", "megatron")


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

    def test_no_heavy_dependency_imported(self) -> None:
        """导入本包不应把 torch 或本仓库其他模块拉进来。"""
        for name in _FORBIDDEN_MODULES:
            self.assertNotIn(name, sys.modules, f"导入 flexsched 时把 {name} 也拉进来了")


if __name__ == "__main__":
    unittest.main()
