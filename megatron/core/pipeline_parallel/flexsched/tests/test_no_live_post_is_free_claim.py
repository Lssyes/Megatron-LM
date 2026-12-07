# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""全仓不许再有"post 不花钱"的**活**断言。

**这个文件存在的理由，是我自己犯的一个错**：2026-12-07 我报给监工"`≈0` 在主干上只剩三处、
全是撤回句"，**而我只 grep 了 `runtime/marks.py` 一个文件**，却把它说成了全仓的结论。
监工一扫就找出另外四处活的断言，**最坏的两处在接口文档里**——那是别的角色拿去当口径读的。

错的形状和我之前栽过的那次（拿"真机"那一格的证据去衡量"本地"那一格的断言）是同一个：
**证据的范围比断言的范围窄**。决策表 4.7c 因此改成：凡是对**一个集合**的完成式断言
（"只剩 N 处"、"全仓没有了"、"都改成了"），**都要带扫描**——而这个文件就是把那次扫描钉成闸，
这样"没有活的了"**不再是一句需要有人去重扫的话**。

⚠️ **而漏得最久的是契约文档，不是代码。** 同一个错在 `docs/接口.md` 里伤害最大：
`impl-c` 复工时读的是它。所以本扫描**连 `.md` 一起扫**，不只 `.py`。

## 判法

那几句错话是：

* ``POST_*`` 的时长 ``≈0``；
* "不为零说明 post 被阻塞了，那是出事了"（**把正常值当故障**，实测中位 ~116 µs；
  只 nvtx、S=2 m=4 δ=3、4 层，出处见 ``runtime/marks.py`` 第 1 节）；
* "一段连续的通信节点全部在**同一时刻** post"（真机上四个连续 post 跨约 0.46 ms）。

命中这些模式的行，**必须同时带一个明确的过去时撤回标记**（"原来写"、"原来把"、"写反了"、
"那是错的"……）。带了就是历史记录，不带就是活的断言。

**这里不用白名单**：白名单会过期，而"撤回标记"是写在句子里的，谁改了那句话就得自己处理它。

⚠️ **这个闸自己第一次跑就报了两条假阳性**，而那两条是在**否认**（"不是因为 post 不花钱"）
和在**引用**（带引号的提及）那句错话。所以豁免也按**句子的形状**给，见 `NEGATED` /
`MENTIONED` 旁边那段。又是"断言比它要守的东西更紧"那个形状——这次在本机、在报出去之前接住的。
"""

from __future__ import annotations

import pathlib
import re
import unittest

import flexsched

PACKAGE_DIR = pathlib.Path(flexsched.__file__).resolve().parent

#: 那几句错话的模式。**只盯 POST，不盯 WAIT**——``WAIT_* ≈ 0`` 是另一回事（实测中位
#: 8.34 µs，而且那一段讲的是"≈0 有两个分不开的原因"，是诚实的讨论，不是错话）。
FALSE_CLAIMS = (
    # ⚠️ 这一条原来写的是 `POST[^|\n]{0,80}≈ ?0`，**把 `|` 排除在外**——于是它匹配不到
    # markdown 表格里那一行（`| POST_SEND_ACT | … | ≈0 |`，中间全是 `|`），而**那正是漏得
    # 最久、伤害最大的那处**。是本文件自己的牙齿测试（把那一行改回 ≈0，断言必须红）把这个
    # 洞照出来的：第一版**没有红**。
    re.compile(r"POST[^\n]{0,80}≈ ?0"),
    re.compile(r"≈ ?0[^\n]{0,40}(?:POST|post)"),
    re.compile(r"不为零[^\n]{0,30}(?:出事|阻塞)"),
    re.compile(r"同一时刻 post"),
    re.compile(r"post 不花(?:钱|时间)"),
)

#: 明确的过去时撤回标记。带了就是历史记录。
RETRACTED = re.compile(r"原来写|原来把|原来还写|原来这里|写反了|那是错的|是错的|这一条原来")

#: 另外两种**不是**活断言的形状。第一版的 `RETRACTED` 只认过去时，于是这个闸自己第一次跑
#: 就报了两条假阳性——而那两条分别是在**否认**和在**引用**那句错话：
#:
#: * `timing.py` 写"本模型给通信节点 0 时长，**不是因为** post 不花钱，而是一个有界的简化"
#:   —— 它断言的恰好是相反的事；
#: * `marks.py` 写'同一个决定在本仓库里留下六处**"post 不花钱"**的说法' —— 带引号，是**提及**
#:   不是**使用**。
#:
#: 所以豁免按**句子的形状**给，不按文件名给：白名单会过期，而"这句话在否认它"是写在句子里的。
NEGATED = re.compile(r"不是因为[^\n]{0,30}不花|不是[^\n]{0,10}post 不花")
MENTIONED = re.compile(r"[\u201c\u201d\"']\s*post 不花|post 不花(?:钱|时间)[\u201c\u201d\"']")


def scan():
    """返回 `(命中总数, 活的断言列表)`。活的 = 命中了错话模式而**同一行没有**撤回标记。"""
    total = 0
    live = []
    for path in sorted(PACKAGE_DIR.rglob("*")):
        if path.suffix not in (".py", ".md") or not path.is_file():
            continue
        if path.name == pathlib.Path(__file__).name:
            continue  # 本文件自己写着那几句模式
        for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not any(pattern.search(line) for pattern in FALSE_CLAIMS):
                continue
            total += 1
            if not (
                RETRACTED.search(line)
                or NEGATED.search(line)
                or MENTIONED.search(line)
            ):
                live.append(f"{path.relative_to(PACKAGE_DIR)}:{number}: {line.strip()}")
    return total, live


class TheScanIsNotVacuousTest(unittest.TestCase):
    """**先证这些模式还匹配得到东西。**

    一个正则打错字之后，下面那条"没有活的断言"会**因为什么都没扫到而变绿**——那正是这个
    文件要防的那种错的另一个版本（决策表 3.10）。
    """

    def test_the_patterns_still_match_the_historical_notes(self) -> None:
        total, _ = scan()
        self.assertGreaterEqual(
            total,
            6,
            f"只命中 {total} 行。那几条撤回记录还在仓库里，所以模式应当匹配到它们；"
            f"命中数掉下来说明正则坏了，而坏了的正则会让下面那条测试假绿",
        )

    def test_both_file_kinds_are_in_scope(self) -> None:
        """`.md` 必须在扫描范围里——漏得最久的那几处就在契约文档里。"""
        kinds = {
            path.suffix
            for path in PACKAGE_DIR.rglob("*")
            if path.suffix in (".py", ".md") and path.is_file()
        }
        self.assertEqual(kinds, {".py", ".md"})


class NoLiveClaimTest(unittest.TestCase):
    def test_every_hit_is_marked_as_retracted(self) -> None:
        total, live = scan()
        self.assertEqual(
            live,
            [],
            "这些行在说 post 不花钱，而且没有带撤回标记——它们是**活的**断言：\n"
            + "\n".join(live),
        )
        self.assertGreater(total, 0)


if __name__ == "__main__":
    unittest.main()
