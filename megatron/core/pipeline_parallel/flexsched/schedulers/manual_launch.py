# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""`manual_launch`：启动数向量**直接来自 options**，人手写几个数就是一个调度。

这是"手写调度方案"里最省事的一档：不用写整份节点表，只写一个长度 `S` 的向量，铺节点仍然
交给共用展开器（`../expander.py`）。想写整份节点表的是 `manual_plan`。

``launch_counts`` 就是把 `options.launch` 原样交出去，**一行校验都不做**：三条规则
（长度 `S`、末项 1、非增、每项在 `[1, m]`，见 `../docs/接口.md` 第 13 节）由展开器入口的
`validate_launch_counts` 统一把守，在这里再抄一遍只会多出一处会和它跑偏的判断。所以人写了
个非法向量，报错来自那一处，消息里带"是第几项、值是多少"。

options 里为什么要做 list → tuple 的规范化：计划文件里写的是 YAML 序列，读计划文件那一层
交过来的是 `list`，而本包的风格是不可变 + 可哈希（`GraphConfig` 的三个 cost 字段都是元组）。
按接口文档第 16.2 节，这种规范化放在 options 的 `__post_init__` 里用
`object.__setattr__` 做，**不在调度器里转**——这样"调度器拿到的 `options.launch` 一定是
元组"对每个调用方都成立，不管它是从 YAML 来的还是代码里直接构造的。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..graph import GraphConfig
from ..options import SchedulerOptions
from ..registry import register


@dataclass(frozen=True)
class ManualLaunchOptions(SchedulerOptions):
    """`launch`：人手写的启动数向量。

    `__post_init__` 只管**容器的类型**（并把 `list` 规范成 `tuple`）。向量本身合不合法是
    `validate_launch_counts` 的事，不在这里重复一遍。
    """

    launch: tuple

    def __post_init__(self) -> None:
        if not isinstance(self.launch, (tuple, list)):
            raise ValueError(
                "launch 必须是元组或列表（计划文件里写成一个 YAML 序列），拿到 "
                f"{type(self.launch).__name__}：{self.launch!r}"
            )
        # frozen dataclass 里改字段的正规写法，见接口文档第 16.2 节。
        object.__setattr__(self, "launch", tuple(self.launch))


class ManualLaunch:
    """启动数向量由人给定。"""

    name = "manual_launch"
    options_cls = ManualLaunchOptions
    #: 向量直接来自 options，不看任何代价。
    #: 这一行是 cost_fields 这处声明落地时（卡 004）补的，口径见 docs/接口.md 第 17 节。
    cost_fields = ()

    def launch_counts(
        self, config: GraphConfig, options: ManualLaunchOptions
    ) -> tuple[int, ...]:
        """原样交出 `options.launch`。不看 `config`，也不校验。"""
        return options.launch


register(ManualLaunch.name, ManualLaunch())
