# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""找到五个 pass，并用一个宽松的调用约定调它们。

裁判套不读 `impl-a` 的实现，所以它不知道那五个函数会落在哪个模块、签名长什么样。这里
只认 `docs/接口.md` 第 9 节写下的**五个名字**：

    pre_validate  add_peer_stage  insert_comm_nodes  add_time  validate_comm

找法有两步：先试几个顺理成章的模块路径，再在 `flexsched` 包里按名字扫一遍（扫的是
**名字**，不是实现——裁判仍然没有读它的代码）。签名也按两种都试：`f(plan, config)` 和
`f(plan)`。返回值是 `Plan` 就用返回的，否则当它是原地改。

这样写的理由：`impl-a` 和裁判在并行开工，模块怎么摆还没定。宁可让裁判去适配，也不要
让裁判去猜一个路径、猜错就全套变成"跑不起来"。

**但是找不到的时候绝不能静默跳过。** `test_oracle_meta.py` 里有一条不会 skip 的测试，
专门在找不到的时候失败——不然"“一个什么都没验的全绿套件”比没有套件更糟。
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil

#: 五个 pass，按该跑的顺序。顺序的口径在**决策表 4.12**：
#: `add_time` 排在 `insert_comm_nodes` **之后**，于是它一视同仁地处理所有节点，
#: 通信节点有自己的时长（取 `cost_comm`），链路代价不再是「边上的权重」。
PASS_NAMES = (
    "pre_validate",
    "add_peer_stage",
    "insert_comm_nodes",
    "add_time",
    "validate_comm",
)

#: 先试这些模块路径。顺理成章的几种摆法，不是从 `impl-a` 的代码里看来的。
CANDIDATE_MODULES = (
    "flexsched.passes",
    "flexsched.post_processing",
    "flexsched.postprocess",
    "flexsched.post_passes",
    "flexsched.passes.all_passes",
    "flexsched.passes.passes",
    "flexsched",
)


def _collect_from(module, found: dict) -> None:
    for name in PASS_NAMES:
        if name in found:
            continue
        fn = getattr(module, name, None)
        if callable(fn):
            found[name] = fn


def find_passes():
    """返回 `(found, searched)`：找到的 `{名字: 可调用}`，和找过的模块列表（报错时打出来）。"""
    found = {}
    searched = []
    for path in CANDIDATE_MODULES:
        try:
            module = importlib.import_module(path)
        except Exception as exc:  # 模块不存在、或它自己 import 就炸了
            searched.append("%s（没找到：%s）" % (path, type(exc).__name__))
            continue
        searched.append(path)
        _collect_from(module, found)
    if len(found) < len(PASS_NAMES):
        try:
            pkg = importlib.import_module("flexsched")
        except Exception:
            return found, searched
        for info in pkgutil.walk_packages(pkg.__path__, prefix="flexsched."):
            short = info.name.rsplit(".", 1)[-1]
            if short.startswith("test") or short in ("conftest",):
                continue
            if info.name in CANDIDATE_MODULES:
                continue
            try:
                module = importlib.import_module(info.name)
            except Exception as exc:
                searched.append("%s（import 失败：%s）" % (info.name, type(exc).__name__))
                continue
            searched.append(info.name)
            _collect_from(module, found)
            if len(found) == len(PASS_NAMES):
                break
    return found, searched


#: 模块级只找一次。
PASSES, SEARCHED = find_passes()
MISSING = tuple(name for name in PASS_NAMES if name not in PASSES)


def why_missing() -> str:
    """找不到时给人看的那段话。"""
    return (
        "没有找到这几个 pass：%s。\n"
        "裁判套只认 docs/接口.md 第 9 节写下的五个名字：%s。\n"
        "找过的模块：%s。\n"
        "如果 impl-a 还没落地，这是预期的，回执里记“未验证”；\n"
        "如果它落地了而名字或模块不在上面这张表里，那是接口和文档不一致，"
        "该改的是实现或文档，不是这份裁判文件（决策表 2.4）。"
        % (", ".join(MISSING), ", ".join(PASS_NAMES), ", ".join(SEARCHED))
    )


def run_pass(name: str, plan, config, **extra):
    """调一个 pass。**按参数名绑定**，不按个数；返回跑完之后该用的那份 `Plan`。

    为什么必须按名字：这里原来写的是「有两个以上位置参数就传 `(plan, config)`」。
    `pre_validate` 后来多了一个 `max_in_flight_activations=None`（12.4 的在飞激活上限），
    于是那条启发式把 `config` 塞进了上限那个槽，报出来是
    「在飞激活上限必须是 >= 1 的整数，拿到 GraphConfig(...)」——一份**合法**计划被判红，
    而且报错指向一个根本不存在的问题。

    这是决策表 4.18 的同一个形状：**我以为传进去的是那个意思，中间却有一层把它改了解释**。
    修法就是不再猜——只把 `config` 绑给**真的有一个叫 `config` 的参数**的 pass，其余可选
    参数一律留默认值，除非调用方用 `extra` 明确点名。

    只看签名和参数名，不看函数体（决策表 4.14）。
    """
    fn = PASSES[name]
    kwargs = {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "config" in params:
        kwargs["config"] = config
    for key, value in extra.items():
        if key in params:
            kwargs[key] = value
        else:
            raise TypeError(
                "pass %s 没有名叫 %r 的参数（它的参数是 %s）。"
                "裁判不替实现猜参数该绑到哪个槽上。" % (name, key, list(params))
            )
    out = fn(plan, **kwargs)
    return plan if out is None else out


def pass_accepts(name: str, param: str) -> bool:
    """`name` 这个 pass 有没有一个叫 `param` 的参数。用来判断某条路通了没有。"""
    if name not in PASSES:
        return False
    try:
        return param in inspect.signature(PASSES[name]).parameters
    except (TypeError, ValueError):
        return False


def run_pipeline(plan, config, upto: str = "validate_comm"):
    """按顺序跑到 `upto`（含）为止。"""
    for name in PASS_NAMES:
        plan = run_pass(name, plan, config)
        if name == upto:
            break
    return plan
