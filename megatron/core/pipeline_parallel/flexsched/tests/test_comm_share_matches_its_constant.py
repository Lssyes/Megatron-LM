# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""散文里写的"通信占一个 iteration 的 X%"必须和那个**常量的现值**一致。

**这个闸防的不是一个错数，是一类错**：权威值在代码里（`oracle_wallclock_gate.py` 的
``MINIMAL_GPT_COMM_SHARE``），而**散文里那个数是手抄的**。常量改了，散文不会跟着改——
于是文档里活着一个作废的数，而读文档的人没有理由怀疑它。

**这一类错刚刚发生过一次，而且是最难辩解的那种**：`oracle` 实测时延之后把份额从 **0.78%**
改成 **2.0%**，并在 ``oracle_wallclock_gate.py`` 第 339 行写明旧数**双重过时**（假设带宽
10 Gb/s 而实测 36.6、而且漏了时延），第 350 行还算出旧数推出的比值差 **2.7 倍**——
**然后同一个文件第 16 行仍然用着 0.78%**，撤回和原话相距 323 行。另外两处活在
``runtime/marks.py`` 和契约文档 ``docs/接口.md`` 里（2026-12-08 一并改掉）。

⚠️ **最毒的一处又是"数和反驳它的数写在同一个括号里"**：`marks.py` 原来写
"通信只占 0.78%（``c/(f+b) = 0.011``）"，而 **0.011 对应的份额正是 2.0%**（0.78% 推出来的
是 0.0039）。括号里那个数就在否证括号外那个数。

## 判法

* 权威值**从 `oracle_wallclock_gate.py` 的赋值语句里读**，不在这里抄一份——抄一份就又多一个
  会过期的副本（卡 012）；
* 全包扫 `.py` **和** `.md`，命中"通信（只）占…X%"的**句子**，X 必须等于权威值；
* **那个数**前面在引述旧值（"原来写的是 0.78%"）的，是历史记录，放行——
  ⚠️ 放行按**数**给不按句子给，理由见 `RETRACTED_BEFORE` 旁边那段；
* **按句子判不按行判**，理由见 ``tests/prose.py``。

⚠️ **两条明说的边界**：

1. **比值 `c/(f+b)` 不在这个闸里。** 那个字面量在裁判套里到处是**被扫的参数值**
   （`ratio 1.0 → 16.7%`、"闸在 0.8 处打开"），拿它做模式会全是噪声。比值的现值由
   `MINIMAL_GPT_RATIO_ESTIMATE` 自己钉着，而 `marks.py` 那句引用它时写了出处。
2. **这个闸扫到 `tests_oracle/` 里去了**（和另外两道闸一样按全包扫）。那是别人的地盘：
   那边红了**要报给它、不替它改**——今天这次改动是监工发卡授权的账务传播，不是惯例。
"""

from __future__ import annotations

import pathlib
import re
import unittest

import flexsched
from flexsched.tests import prose

PACKAGE_DIR = pathlib.Path(flexsched.__file__).resolve().parent
GATE_MODULE = PACKAGE_DIR / "tests_oracle" / "oracle_wallclock_gate.py"

#: 权威值的赋值语句（行首锚定，避开 docstring 里提到它的那些行）。
CONSTANT = re.compile(r"^MINIMAL_GPT_COMM_SHARE\s*=\s*([0-9.]+)", re.MULTILINE)

#: 散文里的那句话。`\*{0,2}` 是为了 markdown 的粗体。
SHARE_CLAIM = re.compile(r"通信(?:只)?占[^。；]{0,40}?\*{0,2}([0-9]+(?:\.[0-9]+)?)\s*%")

#: 撤回标记。⚠️ **它判的是那个【数】，不是整句**：第一版按句子放行，结果
#: `docs/接口.md` 把"**2.0%**"和"原来这里写的 0.78% 作废了"写进了**同一句**，于是那句话
#: 整句被放行——**活的那个数反而不受检查了**。所以豁免只看那个数**前面那一小段**是不是在
#: 引述旧值（"原来写的是 0.78%"）。
#:
#: **这和 NVLink 那道闸按句子放行不矛盾**：那边判的是"这句话在用还是在否认这个标签"，
#: 单位本来就是句子；这边判的是"**这个数**是不是被当成现值"，单位是数。
RETRACTED_BEFORE = re.compile(r"(?:原来|旧|曾经|作废|过时)[^。；]{0,16}$")


def authoritative_share_percent() -> float:
    """权威份额，**从常量的赋值语句读出来**，单位是百分数。"""
    match = CONSTANT.search(GATE_MODULE.read_text(encoding="utf-8"))
    assert match is not None, f"{GATE_MODULE} 里找不到 MINIMAL_GPT_COMM_SHARE 的赋值"
    return float(match.group(1)) * 100


def violations_in(text: str, expected_percent: float, is_python: bool = True):
    """返回 `[(行号, 句子, 写着的百分数)]`：活的份额说法里和权威值不符的那些。"""
    bad = []
    for start, sentence in prose.spans(text, is_python):
        for match in SHARE_CLAIM.finditer(sentence):
            # ⚠️ 窗口要开在**那个数**前面，不是整条命中前面：命中是从"通信占"起的，
            # 而"原来写的是"正落在命中**内部**——第一版开在 `match.start()`，于是撤回句
            # 的窗口是空的，它自己的牙齿测试把这个照出来了。
            before = sentence[max(0, match.start(1) - 24): match.start(1)]
            if RETRACTED_BEFORE.search(before):
                continue  # 在引述旧值，不是在声称现值
            found = float(match.group(1))
            if abs(found - expected_percent) > 1e-9:
                # 行号指**那个数**所在的行，不是句子开头那一行。
                line = prose.line_of(text, start + match.start(1))
                bad.append((line, prose.squeeze(sentence), found))
    return bad


def scan(expected_percent: float):
    """全包扫。返回 `(命中的句子数, 违规列表)`。"""
    total = 0
    bad = []
    for path in sorted(PACKAGE_DIR.rglob("*")):
        if path.suffix not in (".py", ".md") or not path.is_file():
            continue
        if path.name == pathlib.Path(__file__).name:
            continue  # 本文件自己写着那些数
        text = path.read_text(encoding="utf-8")
        is_python = path.suffix == ".py"
        for _, sentence in prose.spans(text, is_python):
            total += len(SHARE_CLAIM.findall(sentence))
        for line, sentence, found in violations_in(text, expected_percent, is_python):
            bad.append(f"{path.relative_to(PACKAGE_DIR)}:{line}: 写着 {found}%: {sentence}")
    return total, bad


class TheAuthorityIsReadNotCopiedTest(unittest.TestCase):
    def test_the_constant_is_parsed_from_its_assignment(self) -> None:
        self.assertAlmostEqual(2.0, authoritative_share_percent(), places=9)

    def test_the_claim_pattern_still_matches_the_prose(self) -> None:
        """**先证模式还匹配得到东西**（3.10）：正则一坏，下面那条会因为空扫而变绿。"""
        total, _ = scan(authoritative_share_percent())
        self.assertGreaterEqual(
            total,
            4,
            f"只命中 {total} 句。`marks.py`、`docs/接口.md` 和裁判套里都有这句话，"
            f"命中数掉下来说明模式坏了",
        )


class EveryProseCopyAgreesTest(unittest.TestCase):
    def test_no_live_share_claim_disagrees_with_the_constant(self) -> None:
        expected = authoritative_share_percent()
        _, bad = scan(expected)
        self.assertEqual(
            bad,
            [],
            f"这些句子写的份额和 MINIMAL_GPT_COMM_SHARE（{expected}%）不符，"
            f"而且没带撤回标记：\n" + "\n".join(bad),
        )

    def test_the_gate_compares_against_the_constant_and_not_a_hardcoded_2(self) -> None:
        """⚠️ **牙齿打在它真正做判断的那条路上**（3.34a）。

        **这一条是这个闸的要害**：假装常量被改成了 0.78%，那么现在那四句写着 2.0% 的散文
        **必须全部变成违规**。它证明判的是"和常量一致"，而不是"等于 2.0"——后者会在常量
        下一次变化时静默失效，**而那正是这个闸要防的那类错**。
        """
        _, bad = scan(0.78)
        self.assertGreaterEqual(
            len(bad),
            4,
            "把权威值假设成 0.78% 之后，写着 2.0% 的那些句子应当全部违规；"
            "没有违规说明这个闸没真的和常量比",
        )

    def test_a_stale_number_is_caught_and_a_retracted_one_is_not(self) -> None:
        live = "H20 上通信只占一个 iteration 的 0.78%，所以等待几乎为零。"
        self.assertTrue(violations_in(live, 2.0))
        retracted = "通信只占一个 iteration 的份额，原来写的是 0.78%，那个数作废了。"
        self.assertEqual([], violations_in(retracted, 2.0))
        # ⚠️ 而撤回句里**同时**写了现值的，现值那个数照样要受检查——第一版在这里假绿。
        both = "通信只占一个 iteration 的 0.78%，而原来写的是 2.0%。"
        self.assertEqual(1, len(violations_in(both, 2.0)))
        # 折行的句子也要认得出来——markdown 和 docstring 都在 100 列处折。
        wrapped = "① 链路真的快：H20 上通信只占一个 iteration 的\n     **0.78%**（旧数）。"
        self.assertTrue(violations_in(wrapped, 2.0))


if __name__ == "__main__":
    unittest.main()
