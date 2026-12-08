# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""全仓不许再有"那条链路是 NVLink"的**活**说法。

**我们量的那条链路是节点间网络，不是 NVLink。** `gpu` 自己量的（不是 NCCL 自估）：64 KiB
往返中位 **0.273 ms**、单流 **36.6 / 38.8 Gb/s** —— 和 NVLink 的量级（微秒级往返、数百
GB/s）差着三个数量级。`c/(f+b) = 0.011` 量的本来就是节点间那条。

**这个闸存在的理由是一次真实的危害，不是洁癖**：那个错标签在 `runtime/executor.py` 的
docstring 里活了一天（监工 2026-12-08 自纠，标签从卡 008 传到 `gpu` 的卡 015 和交付报告），
而**用户读了带这个标签的交付报告，于是问"为什么不直接用两台 H20 之间的以太网卡"** ——
而答案是"我们量的就是它"。**错标签不是少一条信息，它凭空造出一条没试过的路。**

⚠️ **最毒的一点：反驳它的数就在同一个分句里**（"NVLink 上 0.27 ms 无所谓"）。读的人不必
离开那一行就能看出不对，**而它仍然过了审、被合、被推上去。** 所以"证据挨着断言写"救不了
断言 —— 这是决策表 3.23 那一族里挨得最近的一个实例。

## 判法（4.7d：先问"这句话还能怎么说"）

**只查一种写法仍然是窄扫描，哪怕它覆盖了每个文件。** 监工那次只扫了 ``NVLink`` 一种拼法。
这里的模式集盖住大小写和分隔符的各种写法（``NVLink`` / ``nvlink`` / ``NVLINK`` / ``NVlink``
/ ``NV link`` / ``NV-Link`` / ``nv_link``），并连 ``NVSwitch`` 一起查 —— 同一个错换个器件
名照样错。

命中的**句子**必须带一个撤回/否认/对比/指称的标记（"原来写"、"那是错的"、"别写成"、"不是 NVLink"
……）。带了就是历史记录，不带就是活的说法（**判的单位是句子不是行**，理由见 `judge`）。**不用文件白名单**：白名单会过期，而标记写在
句子里，谁改了那句话就得自己处理它。

⚠️ **语义同义词查不住，所以不假装查得住**：真机内链路要是哪天真的进来了（"卡间"、"机内"、
"同机直连"），这个闸只认 NV* 这个词根。写这条扫描时我**另外手扫过**那几个同义词和那几个
实测数（0.273 / 36.6 / 38.8 / 0.011）出现的每一处，当时全仓只有一处错标签；而手扫活不到
下一次改动，所以钉住的是词根这一半。
"""

from __future__ import annotations

import pathlib
import re
import unittest

import flexsched
from flexsched.tests import prose

PACKAGE_DIR = pathlib.Path(flexsched.__file__).resolve().parent

#: 词根的模式集：大小写随意、分隔符可有可无、器件名两个都查。
MISLABEL = re.compile(r"nv[-_ ]?(?:link|switch)", re.IGNORECASE)

#: 撤回或否认的标记。带了就不是活的说法。
MARKED = re.compile(
    r"原来写|原来把|原来这里|那是错的|是错的|写反了|写错了|别写成|不要写成"
    r"|不是 ?NVLink|不可能是 ?NVLink|错标签|不是 ?NV"
)


#: 第三种**不是**活说法的形状：**对比**。
#:
#: ⚠️ **这一条也是这个闸自己逼出来的**：它报了 `executor.py` 那句"和 NVLink 的量级（微秒级
#: 往返、数百 GB/s）**差着三个数量级**"——那句话在**拿 NVLink 当反面参照**，恰好是它要守的
#: 那件事，而不是在用这个标签。又一次"断言比它要守的东西更紧"（兄弟那个闸也栽过同一跤：
#: 否认句和引用句被报成违规）。
#:
#: **收得尽量紧**："和 NV…的量级"要求 `和` 紧贴词根，所以"NVLink 上很快，和以太网差不多"
#: 这种**活用**句不会被它放行。
CONTRASTED = re.compile(r"和 ?nv[-_ ]?\w*[^。]{0,30}量级|差着[^。]{0,8}数量级", re.IGNORECASE)

#: 第四种**不是**活说法的形状：**指称**——说的是"NVLink 那道闸"、"NVLink 这个标签"，
#: 即**谈论这个词本身**，不是拿它当链路的名字。
#:
#: ⚠️ **逼出这一条的是 `tests/test_comm_share_matches_its_constant.py`**：它的注释里写
#: "这和 NVLink 那道闸按句子放行不矛盾"，被本闸报成活说法。兄弟那道闸（守的是"post 不花钱"
#: 那句话）早就有同形的 `MENTIONED` 豁免 —— **同一个形状在第二道闸上又长了一次**，所以这里
#: 也按形状给，而不是去改那句话迁就闸。
#:
#: ⚠️ **而写这段注释时又撞了兄弟那道闸一次**：原来写的是不带引号的那五个字，它判成了活断言。
#: **那次我改的是自己的句子、没有放宽它的豁免** —— 它只认带引号的"提及"，而括号里不带引号的
#: 一句照样能当断言用（"时长记 0（…）"）。**豁免放宽一寸，那道闸就守不住它那句话。**
#:
#: **收得紧**：只放行紧跟在词根后面的那几个指称词，所以"NVLink 上 0.27 ms 无所谓"照样判活。
REFERRED = re.compile(
    r"nv[-_ ]?link\s*(?:那道闸|这道闸|那道门|这道门|那个标签|这个标签|那个词|这个词)",
    re.IGNORECASE,
)

def judge(text: str, is_python: bool) -> "list[tuple[int, str]]":
    """按**句子**判，返回 `[(行号, 句子)]` 里活的那些。

    ⚠️ **行不是句子，而这个闸第一次跑就栽在这上面**：它报了 `executor.py` 自纠说明里的一行
    ——那句话写的是"**和 NVLink 的量级差着三个数量级**"，是在**对比**，而"差着三个数量级"
    那半句**折到了下一行**。按行判就看不见它。**这是 4.7d 那个形状的第三次**（第一次是跨行
    的引用，第二次是行尾断开的 trace 开关）。

    ⚠️ **而按句子判不是把门放松**：撤回标记必须落在**同一句**里。有人在一个长段落里先写
    "原来写 NVLink 那是错的"、后面又活用一次这个标签，**后面那一句自己过不了**。

    **切句子的那套在 `tests/prose.py` 里，不在这儿抄一份**（卡 012：手抄的谓词收成一个
    有名字的定义）——那个模块也记着逼出它的三次教训。
    """
    live = []
    for line, sentence in prose.sentences(text, is_python):
        if not MISLABEL.search(sentence):
            continue
        if (
            MARKED.search(sentence)
            or CONTRASTED.search(sentence)
            or REFERRED.search(sentence)
        ):
            continue
        live.append((line, prose.squeeze(sentence)))
    return live


def is_live(line: str) -> bool:
    """单句的判法，给牙齿测试用：走的是 `judge` 同一条路。"""
    return bool(judge(line, is_python=False))


def scan() -> "tuple[int, list[str]]":
    """返回 `(命中总数, 活的说法列表)`。扫 `.py` **和** `.md`——契约文档漏得最久。"""
    total = 0
    live = []
    for path in sorted(PACKAGE_DIR.rglob("*")):
        if path.suffix not in (".py", ".md") or not path.is_file():
            continue
        if path.name == pathlib.Path(__file__).name:
            continue  # 本文件自己写着那些模式
        text = path.read_text(encoding="utf-8")
        total += len(MISLABEL.findall(text))
        for number, sentence in judge(text, is_python=path.suffix == ".py"):
            live.append(f"{path.relative_to(PACKAGE_DIR)}:{number}: {sentence}")
    return total, live


class TheScanIsNotVacuousTest(unittest.TestCase):
    """**先证这个模式还匹配得到东西**（决策表 3.10）。

    正则一打错字，下面那条"没有活的说法"会**因为什么都没扫到而变绿** —— 而那恰好是这个
    文件要防的错的另一个版本。`executor.py` 里那条自纠说明带着这个词，所以命中数应当 ≥ 1。
    """

    def test_the_pattern_still_matches_the_retraction_note(self) -> None:
        total, _ = scan()
        self.assertGreaterEqual(
            total,
            1,
            "一处都没命中。`runtime/executor.py` 的自纠说明里写着这个词，所以模式应当匹配到"
            "它；命中数掉到 0 说明正则坏了，而坏了的正则会让下面那条测试假绿",
        )

    def test_both_file_kinds_are_in_scope(self) -> None:
        kinds = {
            path.suffix
            for path in PACKAGE_DIR.rglob("*")
            if path.suffix in (".py", ".md") and path.is_file()
        }
        self.assertEqual(kinds, {".py", ".md"})

    def test_the_spelling_set_is_wider_than_one_spelling(self) -> None:
        """⚠️ **监工那次只扫了 `NVLink` 一种拼法**，所以这里逐个钉住别的写法。"""
        for spelling in (
            "NVLink",
            "nvlink",
            "NVLINK",
            "NVlink",
            "NV link",
            "NV-Link",
            "nv_link",
            "NVSwitch",
            "nvswitch",
        ):
            with self.subTest(spelling=spelling):
                self.assertTrue(MISLABEL.search(f"那条链路是 {spelling}，所以很快"))


class NoLiveMislabelTest(unittest.TestCase):
    def test_every_hit_is_marked_as_retracted_or_denied(self) -> None:
        total, live = scan()
        self.assertEqual(
            live,
            [],
            "这些行在把那条链路说成 NVLink，而且没带撤回/否认标记——它们是**活的**说法：\n"
            + "\n".join(live),
        )
        self.assertGreater(total, 0)

    def test_the_gate_has_teeth_on_the_branch_it_judges(self) -> None:
        """⚠️ **牙齿要打在它真正做判断的那条路上**（3.34a）。

        所以这里把那句**原话**（它在 `60f8b4b86` 的提交信息里仍然活着）喂给 `is_live`，
        而不是只验正则：判活的是 `is_live`，不是 `MISLABEL`。
        """
        self.assertTrue(is_live("NVLink 上 0.27 ms 无所谓，但在加了时延的那条链路上约 23 ms"))
        self.assertTrue(is_live("| 链路 | NV-Link | 0.273 ms |"))
        self.assertFalse(is_live('这里原来写的是"NVLink 上"，那是错的：它是节点间网络'))
        self.assertFalse(is_live("⚠️ 别写成 NVLink：实测 0.273 ms 往返"))
        # 折行的对比句：标记在下一行，按行判会假阳性——这一条就是它第一次跑报错的那句。
        self.assertFalse(
            is_live(
                "那条是节点间网络：往返 0.273 ms、单流 36.6 Gb/s——和 NVLink 的量级（微秒级\n"
                "往返、数百 GB/s）差着三个数量级。"
            )
        )
        # 指称：说的是闸和标签本身，不是拿它当链路的名字。
        self.assertFalse(is_live("这和 NVLink 那道闸按句子放行不矛盾：那边判的是整句。"))
        self.assertFalse(is_live("NVLink 这个标签从卡 008 一路传开。"))
        # 而指称的豁免收得住：紧跟词根的指称词才放行。
        self.assertTrue(is_live("NVLink 上这道闸拦不住 0.27 ms 的往返。"))
        # 对比的豁免要收得住：这一句在**活用**标签，只是顺手和别的东西比。
        self.assertTrue(is_live("NVLink 上很快，和以太网差不多，所以 0.27 ms 无所谓。"))
        # 而按句子判没把门放松：同一段里先撤回、后面又活用一次，后一句自己过不了。
        self.assertTrue(
            is_live(
                "这里原来写的是 NVLink，那是错的。而 NVLink 上 0.27 ms 本来也无所谓。"
            )
        )
        # 不带词根的行一概不管——同义词这一半是手扫的，docstring 里写明了。
        self.assertFalse(is_live("卡间直连上 0.27 ms 无所谓"))


if __name__ == "__main__":
    unittest.main()
