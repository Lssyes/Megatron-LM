# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""运行时：按计划执行的哑执行器，分成"大脑"和"薄层"两半。

* **大脑**（`program.py`、`buffers.py`）：**纯 Python，不依赖 torch**。它把一份计划翻译成
  "这个 stage 应当依次发生哪些动作"，并把每条调度决策都算完——在飞深度、grad sync 在哪
  一步打开、哪个微批算这个 chunk 的第一个、缓冲表怎么记账。**本机就能跑它的单元测试。**
* **薄层**（`executor.py`）：依赖 torch 和本仓库其他模块，照着动作串调上游函数，**不做任何
  调度决策**。

为什么要这么切：开发和审阅的机器上没有 torch，真机一轮反馈要几十分钟。调度逻辑错了应该在
本机的单元测试里暴露，不该留到真机那一轮才第一次发现。

**本包的 `__init__` 故意不 import `executor`**，否则 `import flexsched.runtime` 就会把 torch
拉进来，大脑那一半就跟着不可测了。要薄层就显式写
`from flexsched.runtime.executor import ...`。
"""
