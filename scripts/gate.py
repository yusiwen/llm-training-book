#!/usr/bin/env python3
"""The book's gate (G2-G8; G1 is the build in verify.sh).

What a machine can honestly check about a bilingual, number-carrying book: that the two
editions are the same book (same chapters, same figures, same markers), that every number
resolves to a facts record, that the template and word band hold, that a chapter's figure
files exist as an en/zh pair suited to its own language, and that the figures obey the
figure rules. Whether the two editions argue the same thing is REVIEW.md's job.

Exit code 0 only when every check passes. `--selftest` builds fixture trees, proves every
check can still fail, and exits 0 only if each case behaved.

Standard library only (tomllib, re, xml-free string checks): the gate must run on a bare
python3 in a fresh clone and in the flake's python3.
"""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANGS = ("en", "zh")
SIBLING = ROOT.parent / "TinyLLM"

HEADINGS = {
    "en": ["## The question", "## Intuition first", "## The formula",
           "## Where to look in TinyLLM", "## The lab", "## Three common misreadings"],
    "zh": ["## 问题", "## 先建立直觉", "## 公式",
           "## 在 TinyLLM 里看哪里", "## 动手环节", "## 三条常见误解"],
}
SELF_CHECK = {"en": "### Self-check", "zh": "### 自测"}
STATUSES = ("outline", "draft", "review", "done")
BANDED = ("draft", "review", "done")
KINDS = ("measured", "demo", "route")
BANDS = {"en": (1800, 2800), "zh": (3000, 4300)}  # en words, zh 汉字; calibrated at M1 (plan O7)
APPENDIX_G = "appendix/g-route-ledger"

CHAPTER_DIR_RE = re.compile(r"^\d\d-[a-z0-9-]+$")
PREFACE = "preface"
APPENDIX_DIR_RE = re.compile(r"^appendix/[a-z0-9-]+$")
LINK_RE = re.compile(r"\]\(([^)\s]+)\)")
MARKER_RE = re.compile(r"\{\{num:([A-Za-z0-9_.\-]+)\}\}")
INCLUDE_RE = re.compile(r"\{\{#include\s+([^}]+?)\s*\}\}")
CASUAL_DECIMAL_RE = re.compile(r"(?<![\w.])\d+\.\d{3,}(?![\w])")
# A number on a figure is a measurement; identifiers such as tok512 or C-11M are names
# and are exempt (a digit glued to a letter on either side is not a quantity).
FIG_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9])")
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*")
CAPTION_RE = {"en": re.compile(r"^Figure (\d+-\d+) · \S"), "zh": re.compile(r"^图 (\d+-\d+) · \S")}
MENTION_RE = {"en": re.compile(r"Figure (\d+-\d+)"), "zh": re.compile(r"图 (\d+-\d+)")}
SVG_NAME_RE = re.compile(r"^(\d\d)-(\d+)-[a-z0-9-]+\.(en|zh)\.svg$")
FIG_INCLUDE_RE = re.compile(r"figures/(\d\d-\d+-[a-z0-9-]+)\.(en|zh)\.svg")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- data


def chapter_dirs(root: Path, lang: str) -> dict[str, Path]:
    """Every authored page of one edition, keyed by its slug.

    A chapter is `src/<lang>/<NN-slug>/index.md`, the preface is `src/<lang>/preface/index.md`
    (slug `preface`), and an appendix is `src/<lang>/appendix/<x-slug>/index.md` (slug
    `appendix/<x-slug>`). The preface and the appendices take part in parity, status and
    template checks like chapters; only the word band exempts them (AUTHORING.md §6).
    """
    base = root / "src" / lang
    if not base.is_dir():
        return {}
    out: dict[str, Path] = {}
    for d in sorted(base.iterdir()):
        index = d / "index.md"
        if d.is_dir() and (CHAPTER_DIR_RE.match(d.name) or d.name == PREFACE) and index.exists():
            out[d.name] = index
    appendix = base / "appendix"
    if appendix.is_dir():
        for d in sorted(appendix.iterdir()):
            rel = f"appendix/{d.name}"
            index = d / "index.md"
            if d.is_dir() and APPENDIX_DIR_RE.match(rel) and index.exists():
                out[rel] = index
    return out


def summary_links(root: Path, lang: str) -> list[str]:
    summary = root / "src" / lang / "SUMMARY.md"
    if not summary.exists():
        return []
    out: list[str] = []
    for m in LINK_RE.finditer(read(summary)):
        target = m.group(1).split("#")[0].strip()
        if not target.endswith(".md"):
            continue
        if target.endswith("/index.md"):
            out.append(target[: -len("/index.md")])
        elif target == "index.md":
            out.append("")
        else:
            out.append(target[: -len(".md")])
    return out


def load_facts(root: Path) -> tuple[dict, dict, set[str], list[str]]:
    numbers: dict[str, dict] = {}
    calcs: dict[str, dict] = {}
    errors: list[str] = []
    np_ = root / "facts" / "numbers.toml"
    if np_.exists():
        try:
            for rec in tomllib.loads(read(np_)).get("number", []):
                if "key" in rec and "value" in rec:
                    numbers[str(rec["key"])] = rec
                else:
                    errors.append(f"facts/numbers.toml: a record lacks key or value: {rec!r}")
        except tomllib.TOMLDecodeError as exc:
            errors.append(f"facts/numbers.toml: {exc}")
    hp = root / "facts" / "handcalc.toml"
    if hp.exists():
        try:
            for rec in tomllib.loads(read(hp)).get("calc", []):
                if "key" in rec and "value" in rec:
                    calcs[str(rec["key"])] = rec
                else:
                    errors.append(f"facts/handcalc.toml: a record lacks key or value: {rec!r}")
        except tomllib.TOMLDecodeError as exc:
            errors.append(f"facts/handcalc.toml: {exc}")
    values: set[str] = set()
    for rec in list(numbers.values()) + list(calcs.values()):
        values.add(str(rec["value"]).replace(",", ""))
    return numbers, calcs, values, errors


def load_pending(root: Path) -> list[str]:
    p = root / "facts" / "pending.toml"
    if not p.exists():
        return []
    try:
        return list(tomllib.loads(read(p)).get("slugs", []))
    except tomllib.TOMLDecodeError:
        return []


def front(text: str) -> dict[str, str]:
    m = re.match(r"\s*<!--(.*?)-->", text, re.S)
    if not m:
        return {}
    out: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line and not line.strip().startswith("#"):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def prose(text: str) -> str:
    """Prose only: no front block, code, tables, headings, figures, links or markers."""
    t = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"<figure>.*?</figure>", " ", t, flags=re.S)
    t = re.sub(r"\{\{num:[^}]+\}\}", " ", t)
    kept = []
    for line in t.splitlines():
        s = line.strip()
        if s.startswith("#") or s.startswith("|") or s.startswith("{{#include"):
            continue
        kept.append(line)
    t = "\n".join(kept)
    t = re.sub(r"`[^`]*`", " ", t)
    t = re.sub(r"!?\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"\\[A-Za-z]+", " ", t)
    return t


def count_units(text: str, lang: str) -> int:
    body = prose(text)
    if lang == "zh":
        return len(CJK_RE.findall(body))
    return len(WORD_RE.findall(body))


# --------------------------------------------------------------------------- checks


def g2_parity(root: Path) -> list[str]:
    errs: list[str] = []
    en, zh = chapter_dirs(root, "en"), chapter_dirs(root, "zh")
    pending = load_pending(root)
    if len(pending) > 1:
        errs.append(f"G2: facts/pending.toml lists {len(pending)} slugs; at most one is allowed")
    for slug in pending:
        if slug not in en:
            errs.append(f"G2: pending slug {slug} is not a chapter in src/en")
        if slug in zh:
            errs.append(f"G2: pending slug {slug} also exists in src/zh (then it is not pending)")
    for slug in sorted(set(en) - set(zh) - set(pending)):
        errs.append(f"G2: chapter {slug} exists in src/en but not in src/zh (and is not pending)")
    for slug in sorted(set(zh) - set(en)):
        errs.append(f"G2: chapter {slug} exists in src/zh but not in src/en")
    for lang, dirs in (("en", en), ("zh", zh)):
        listed = summary_links(root, lang)
        for slug in dirs:
            if slug not in listed:
                errs.append(f"G2: chapter {slug} is not listed in src/{lang}/SUMMARY.md")
    en_list = summary_links(root, "en")
    zh_list = summary_links(root, "zh")
    en_cmp = [s for s in en_list if s not in pending]
    if en_cmp != zh_list:
        errs.append("G2: SUMMARY.md order differs between en and zh:\n"
                    f"  en: {en_cmp}\n  zh: {zh_list}")
    return errs


def g3_numbers(root: Path, facts: tuple) -> list[str]:
    numbers, calcs, _values, errs = facts
    errs = list(errs)
    known = set(numbers) | set(calcs)
    for lang in LANGS:
        for slug, path in chapter_dirs(root, lang).items():
            text = read(path)
            for key in MARKER_RE.findall(text):
                if key not in known:
                    errs.append(f"G3: {lang}/{slug}: unknown number key {key!r}")
            stripped = re.sub(r"```.*?```", " ", text, flags=re.S)
            stripped = re.sub(r"`[^`]*`", " ", stripped)
            stripped = re.sub(r"<!--.*?-->", " ", stripped, flags=re.S)
            stripped = MARKER_RE.sub(" ", stripped)
            for m in CASUAL_DECIMAL_RE.finditer(stripped):
                errs.append(f"G3: {lang}/{slug}: literal {m.group(0)} looks like a measurement; "
                            f"write a {{{{num:key}}}} marker")
    return errs


def g4_status(root: Path, facts: tuple) -> list[str]:
    numbers, calcs, _values, _ = facts
    errs: list[str] = []
    route_slugs: dict[str, list[str]] = {lang: [] for lang in LANGS}
    for lang in LANGS:
        for slug, path in chapter_dirs(root, lang).items():
            text = read(path)
            meta = front(text)
            status = meta.get("status", "")
            kind = meta.get("kind", "")
            if status not in STATUSES:
                errs.append(f"G4: {lang}/{slug}: front block status {status!r} not one of {STATUSES}")
            if kind not in KINDS:
                errs.append(f"G4: {lang}/{slug}: front block kind {kind!r} not one of {KINDS}")
            if "evidence" not in meta:
                errs.append(f"G4: {lang}/{slug}: front block lacks an evidence line")
            if kind == "route":
                route_slugs[lang].append(slug)
                for key in MARKER_RE.findall(text):
                    rec = numbers.get(key) or calcs.get(key)
                    if rec is None:
                        continue
                    rk = str(rec.get("kind", "handcalc"))
                    if rk in ("report", "experiment"):
                        errs.append(f"G4: {lang}/{slug}: route chapter uses a {rk} number ({key})")
    for lang, slugs in route_slugs.items():
        if not slugs:
            continue
        appendix = root / "src" / lang / APPENDIX_G / "index.md"
        if not appendix.exists():
            errs.append(f"G4: {lang}: route chapters exist but Appendix G ({APPENDIX_G}/index.md) is missing")
            continue
        text = read(appendix)
        for slug in slugs:
            if slug not in text and slug.split("-", 1)[1] not in text:
                errs.append(f"G4: {lang}: route chapter {slug} is not in Appendix G")
    return errs


def g5_template(root: Path, bands: dict[str, tuple[int, int]]) -> list[str]:
    errs: list[str] = []
    for lang in LANGS:
        for slug, path in chapter_dirs(root, lang).items():
            text = read(path)
            pos = 0
            for heading in HEADINGS[lang]:
                at = text.find("\n" + heading + "\n")
                if at < 0:
                    errs.append(f"G5: {lang}/{slug}: missing heading {heading!r}")
                    continue
                if at < pos:
                    errs.append(f"G5: {lang}/{slug}: heading {heading!r} is out of order")
                pos = max(pos, at)
            if "\n" + SELF_CHECK[lang] + "\n" not in text and not text.rstrip().endswith(SELF_CHECK[lang]):
                errs.append(f"G5: {lang}/{slug}: missing {SELF_CHECK[lang]!r}")
            status = front(text).get("status", "")
            low, high = bands.get(lang, (0, 10**9))
            n = count_units(text, lang)
            # The preface and the appendices have no word band (AUTHORING.md §6); the template
            # still holds there, so a missing heading or Self-check is reported above.
            if status in BANDED and not slug.startswith("appendix/") and slug != PREFACE and not (low <= n <= high):
                unit = "汉字" if lang == "zh" else "words"
                errs.append(f"G5: {lang}/{slug}: {n} {unit} is outside the band {low}-{high}")
    return errs


def g6_commands(root: Path) -> list[str]:
    if not SIBLING.is_dir():
        return []
    modules = {p.stem for p in (SIBLING / "tinyllm").glob("*.py")}
    errs: list[str] = []
    for lang in LANGS:
        for slug, path in chapter_dirs(root, lang).items():
            for m in re.finditer(r"python3?\s+-m\s+tinyllm\.([a-z_][a-z0-9_]*)", read(path)):
                if m.group(1) not in modules:
                    errs.append(f"G6: {lang}/{slug}: python -m tinyllm.{m.group(1)} does not exist in TinyLLM")
    return errs


def g7_figures(root: Path) -> list[str]:
    errs: list[str] = []
    figs_dir = root / "figures"
    rendered: dict[str, set[str]] = {}
    if figs_dir.is_dir():
        for p in sorted(figs_dir.glob("*.svg")):
            m = SVG_NAME_RE.match(p.name)
            if m:
                rendered.setdefault(p.name.rsplit(".", 2)[0], set()).add(m.group(3))
    cited: dict[str, set[str]] = {}
    for lang in LANGS:
        for slug, path in chapter_dirs(root, lang).items():
            lines = read(path).splitlines()
            includes = []
            for line in lines:
                m = INCLUDE_RE.search(line)
                if not m:
                    continue
                inc = m.group(1)
                includes.append(inc)
                fm = FIG_INCLUDE_RE.search(inc)
                if not fm:
                    errs.append(f"G7: {lang}/{slug}: include {inc!r} is not a figures/NN-k-slug.<lang>.svg file")
                    continue
                base, flang = fm.group(1), fm.group(2)
                cited.setdefault(base, set()).add(lang)
                if flang != lang:
                    errs.append(f"G7: {lang}/{slug}: includes the .{flang}.svg figure {base}")
                if not (figs_dir / f"{base}.{flang}.svg").exists():
                    errs.append(f"G7: {lang}/{slug}: figure file figures/{base}.{flang}.svg is missing")
            figure_blocks = sum(1 for line in lines if "<figure>" in line)
            if figure_blocks != len(includes):
                errs.append(f"G7: {lang}/{slug}: {figure_blocks} <figure> block(s) but {len(includes)} include(s)")
            captions: dict[str, int] = {}
            for i, line in enumerate(lines):
                m = CAPTION_RE[lang].match(line.strip())
                if m:
                    captions[m.group(1)] = i
                    if not any("</figure>" in lines[j] for j in range(max(0, i - 3), i)):
                        errs.append(f"G7: {lang}/{slug}: caption {m.group(1)} is not right after </figure>")
                    prev_inc = ""
                    for j in range(i - 1, max(-1, i - 12), -1):
                        if "<figure>" in lines[j]:
                            break
                        if "{{#include" in lines[j]:
                            prev_inc = lines[j]
                    fm = FIG_INCLUDE_RE.search(prev_inc or "")
                    cap_nn, cap_k = m.group(1).split("-")
                    want = f"{int(cap_nn):02d}-{cap_k}-"
                    if not fm or not fm.group(1).startswith(want):
                        errs.append(f"G7: {lang}/{slug}: caption {m.group(1)} does not follow the figure of that number")
            for i, line in enumerate(lines):
                s = line.strip()
                if CAPTION_RE[lang].match(s) or "<text" in s or "aria-label" in s:
                    continue
                for m in MENTION_RE[lang].finditer(s):
                    fid = m.group(1)
                    if fid not in captions:
                        errs.append(f"G7: {lang}/{slug}: mentions figure {fid} which has no caption in this chapter")
                        continue
                    ahead = captions[fid] - i
                    # A mention *before* the figure is the sentence that needs it: it has to be
                    # within 30 lines. A mention *after* the caption is a back-reference and is
                    # allowed (long chapters cite their figures again in later sections).
                    if ahead > 30:
                        errs.append(f"G7: {lang}/{slug}: mention of figure {fid} is {ahead} lines before its caption")
    pending = set(load_pending(root))
    for base, langs in sorted(rendered.items()):
        if langs != {"en", "zh"}:
            errs.append(f"G7: figure {base} exists only as .{''.join(sorted(langs))}.svg; both editions are required")
        for lang in ("en", "zh"):
            if lang not in langs:
                continue
            if lang in cited.get(base, set()):
                continue
            nn = base.split("-", 1)[0]
            chapters = chapter_dirs(root, lang)
            has_chapter = any(slug.startswith(nn + "-") for slug in chapters)
            if has_chapter:
                errs.append(f"G7: figures/{base}.{lang}.svg is not cited by any {lang} chapter")
            elif not (lang == "zh" and pending):
                errs.append(f"G7: figures/{base}.{lang}.svg has no {lang} chapter to cite it")
    return errs


def load_glossary(root: Path) -> dict[str, str]:
    path = root / "standards" / "glossary.toml"
    if not path.exists():
        return {}
    try:
        terms = tomllib.loads(read(path)).get("term", [])
    except tomllib.TOMLDecodeError:
        return {}
    return {str(t.get("en", "")).strip().lower(): str(t.get("zh", "")).strip() for t in terms if t.get("en")}


def g8_figure_style(root: Path, facts: tuple) -> list[str]:
    numbers, calcs, values, _ = facts
    errs: list[str] = []
    glossary = load_glossary(root)
    figs_dir = root / "figures"
    if not figs_dir.is_dir():
        return errs
    for p in sorted(figs_dir.glob("*.svg")):
        m = SVG_NAME_RE.match(p.name)
        if not m:
            errs.append(f"G8: figures/{p.name} does not match NN-k-slug.<en|zh>.svg")
            continue
        lang = m.group(3)
        text = read(p)
        try:
            ET.fromstring(text)
        except ET.ParseError as exc:
            errs.append(f"G8: {p.name}: not well-formed XML ({exc})")
            continue
        tag = re.search(r"<svg[^>]*>", text)
        if not tag:
            errs.append(f"G8: {p.name}: no <svg> element")
            continue
        tagtext = tag.group(0)
        vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', tagtext)
        if not vb:
            errs.append(f"G8: {p.name}: viewBox must be '0 0 <int> <int>'")
        elif int(vb.group(1)) != 760:
            errs.append(f"G8: {p.name}: viewBox width {vb.group(1)} is not 760")
        if re.search(r'\b(width|height)=', tagtext):
            errs.append(f"G8: {p.name}: <svg> must not carry width/height attributes")
        if 'role="img"' not in tagtext:
            errs.append(f"G8: {p.name}: missing role=\"img\"")
        if not re.search(r'aria-label="[^"]+"', tagtext):
            errs.append(f"G8: {p.name}: missing a non-empty aria-label")
        for fs in re.findall(r'font-size="([^"]+)"', text):
            if fs not in ("11", "12", "13", "14"):
                errs.append(f"G8: {p.name}: font-size {fs} is not one of 11/12/13/14")
        for colour in re.findall(r'(?:fill|stroke)="([^"]+)"', text):
            if colour not in ("none", "currentColor"):
                errs.append(f"G8: {p.name}: colour {colour!r} is not none/currentColor")
        for bad in re.finditer(r"<(image|script|foreignObject)\b", text, re.I):
            errs.append(f"G8: {p.name}: forbidden element <{bad.group(1)}>")
        has_cjk = bool(CJK_RE.search(text))
        if lang == "en" and has_cjk:
            errs.append(f"G8: {p.name}: the English figure contains CJK characters")
        if lang == "zh" and not has_cjk:
            errs.append(f"G8: {p.name}: the Chinese figure contains no CJK characters")
        for tm in re.finditer(r"<text[^>]*>(.*?)</text>", text, re.S):
            content = re.sub(r"<[^>]+>", "", tm.group(1))
            for tok in FIG_NUM_RE.findall(content):
                norm = tok.replace(",", "")
                if norm not in values:
                    errs.append(f"G8: {p.name}: text number {tok!r} is not a facts value "
                                f"(facts/numbers.toml or facts/handcalc.toml)")
    labels_dir = figs_dir / "labels"
    if labels_dir.is_dir():
        for lp in sorted(labels_dir.glob("*.toml")):
            try:
                data = tomllib.loads(read(lp))
            except tomllib.TOMLDecodeError as exc:
                errs.append(f"G8: figures/labels/{lp.name}: {exc}")
                continue
            for slot, v in data.items():
                if not isinstance(v, dict):
                    continue
                for lang in ("en", "zh"):
                    if not str(v.get(lang, "")).strip():
                        errs.append(f"G8: figures/labels/{lp.name}: slot {slot!r} has an empty {lang}")
                en, zh = str(v.get("en", "")).strip(), str(v.get("zh", "")).strip()
                want = glossary.get(en.lower())
                if want and zh != want:
                    errs.append(f"G8: figures/labels/{lp.name}: slot {slot!r} zh label {zh!r} "
                                f"disagrees with the glossary term for {en!r} ({want!r})")
    return errs


def run_all(root: Path, bands: dict[str, tuple[int, int]] | None = None) -> list[str]:
    bands = bands or BANDS
    facts = load_facts(root)
    errs: list[str] = []
    errs += g2_parity(root)
    errs += g3_numbers(root, facts)
    errs += g4_status(root, facts)
    errs += g5_template(root, bands)
    errs += g6_commands(root)
    errs += g7_figures(root)
    errs += g8_figure_style(root, facts)
    return errs


# --------------------------------------------------------------------------- selftest

FIXTURE_EN = """<!--
status: draft
kind: measured
evidence: —
-->

# 00 · A minimum chapter

## The question

What is a number doing in a sentence? A chapter promises exactly one answer to one question,
and the answer is short enough to be checked by the reader.

## Intuition first

A figure shows where the number sits. Words fill the paragraph so the word band is met, and
the sentence that needs the picture mentions Figure 00-1 close to the caption.

<figure>
{{#include ../../../figures/00-1-demo.en.svg}}
</figure>

Figure 00-1 · a demo caption

## The formula

A single formula, then the value {{num:demo.calc}} appears from the facts table without being
typed by hand in either edition.

## Where to look in TinyLLM

`tinyllm/train.py` holds the loop this chapter is about.

## The lab

Run it and read the output. More words here so the paragraph stands on its own and the band
of words has something to count in both editions of the book.

## Three common misreadings

Some wrong mental model and its fix, written in plain words with no jargon before its time.

### Self-check

1. First question.
2. Second question.
3. Third question.
"""

FIXTURE_ZH = """<!--
status: draft
kind: measured
evidence: —
-->

# 00 · 一个最小章节

## 问题

一句话问出小白的问题，这一章只承诺回答这一个问题，并把它算清楚。

## 先建立直觉

一张图说明数字在哪里，正文提到图 00-1 的位置离图注不远，读者不用翻屏去找。

<figure>
{{#include ../../../figures/00-1-demo.zh.svg}}
</figure>

图 00-1 · 演示图注

## 公式

一个公式，然后数值 {{num:demo.calc}} 由事实表展开，两个语种都不手打。

## 在 TinyLLM 里看哪里

`tinyllm/train.py` 就是这一章要讲的那段循环。

## 动手环节

跑一次，读输出。这里再多写几句，让字数落在区间里，也让段落自己站得住。

## 三条常见误解

一条错误的心理模型和它的纠正，用大白话写，不提前抛出术语。

### 自测

1. 第一问。
2. 第二问。
3. 第三问。
"""

# The preface is a page like a chapter for the template (G5) but has no word band (AUTHORING §6).
PREFACE_FIXTURE_EN = """<!--
status: draft
kind: demo
evidence: —
-->

# Preface

## The question

Why does this page exist?

## Intuition first

It explains the book.

## The formula

{{num:demo.calc}}

## Where to look in TinyLLM

`tinyllm/train.py`.

## The lab

Run it.

## Three common misreadings

Wrong, then right.

### Self-check

1. a
2. b
3. c
"""

PREFACE_FIXTURE_ZH = """<!--
status: draft
kind: demo
evidence: —
-->

# 前言

## 问题

这一页为什么存在？

## 先建立直觉

它解释这本书。

## 公式

{{num:demo.calc}}

## 在 TinyLLM 里看哪里

`tinyllm/train.py`。

## 动手环节

跑一次。

## 三条常见误解

错，然后对。

### 自测

1. 甲
2. 乙
3. 丙
"""

FIXTURE_APPENDIX_EN = """<!--
status: draft
kind: demo
evidence: standards/glossary.toml
-->

# Appendix A · A demo appendix

## The question

One question.

## Intuition first

One intuition.

## The formula

One rule.

## Where to look in TinyLLM

One file.

## The lab

One command.

## Three common misreadings

One misreading.

### Self-check

1. First.
2. Second.
3. Third.
"""

FIXTURE_APPENDIX_ZH = """<!--
status: draft
kind: demo
evidence: standards/glossary.toml
-->

# 附录 A · 演示附录

## 问题

一句话。

## 先建立直觉

一点直觉。

## 公式

一条规则。

## 在 TinyLLM 里看哪里

一个文件。

## 动手环节

一条命令。

## 三条常见误解

一条误解。

### 自测

1. 第一问。
2. 第二问。
3. 第三问。
"""

FIXTURE_SVG_EN = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 120" role="img" aria-label="a demo figure">
<text x="20" y="40" fill="currentColor" font-size="13">loss</text>
<text x="20" y="70" fill="currentColor" font-size="13">1.204</text>
<text x="20" y="100" fill="currentColor" font-size="11">tok512 · C-11M</text>
</svg>
"""
FIXTURE_SVG_ZH = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 120" role="img" aria-label="演示图">
<text x="20" y="40" fill="currentColor" font-size="13">损失</text>
<text x="20" y="70" fill="currentColor" font-size="13">1.204</text>
<text x="20" y="100" fill="currentColor" font-size="11">损失 tok512</text>
</svg>
"""


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _fixture(root: Path) -> None:
    _write(root / "src/en/00-alpha/index.md", FIXTURE_EN)
    _write(root / "src/zh/00-alpha/index.md", FIXTURE_ZH)
    _write(root / "src/en/appendix/a-demo/index.md", FIXTURE_APPENDIX_EN)
    _write(root / "src/zh/appendix/a-demo/index.md", FIXTURE_APPENDIX_ZH)
    _write(root / "src/en/SUMMARY.md",
           "# Summary\n\n- [A minimum chapter](00-alpha/index.md)\n"
           "- [Appendix A · A demo appendix](appendix/a-demo/index.md)\n")
    _write(root / "src/zh/SUMMARY.md",
           "# Summary\n\n- [一个最小章节](00-alpha/index.md)\n"
           "- [附录 A · 演示附录](appendix/a-demo/index.md)\n")
    _write(root / "facts/numbers.toml", "# empty in the fixture\n")
    _write(root / "facts/handcalc.toml",
           '[[calc]]\nkey = "demo.calc"\nvalue = "1.204"\nchapter = "00"\n')
    _write(root / "facts/pending.toml", "slugs = []\n")
    _write(root / "standards/glossary.toml",
           '[[term]]\nen = "loss"\nzh = "损失"\nfirst = "00"\n')
    _write(root / "figures/00-1-demo.en.svg", FIXTURE_SVG_EN)
    _write(root / "figures/00-1-demo.zh.svg", FIXTURE_SVG_ZH)
    _write(root / "figures/labels/00-1-demo.toml",
           'caption = { en = "loss", zh = "损失" }\n')


SELFTEST_BANDS = {"en": (100, 400), "zh": (100, 400)}

SHORT_EN = """<!--
status: draft
kind: measured
evidence: —
-->

# 00 · A minimum chapter

## The question

What?

## Intuition first

See Figure 00-1.

<figure>
{{#include ../../../figures/00-1-demo.en.svg}}
</figure>

Figure 00-1 · a demo caption

## The formula

{{num:demo.calc}}

## Where to look in TinyLLM

`tinyllm/train.py` has it.

## The lab

Run it.

## Three common misreadings

Wrong, then right.

### Self-check

1. a
2. b
3. c
"""


def _case(name: str, mutate, expect: str) -> bool:
    """A fixture must fail with a message containing `expect`. expect="" means it must pass."""
    tmp = Path(tempfile.mkdtemp(prefix="gate-fixture-"))
    try:
        _fixture(tmp)
        mutate(tmp)
        errs = run_all(tmp, SELFTEST_BANDS)
        if expect:
            ok = any(expect in e for e in errs)
            if not ok:
                print(f"  [selftest] {name}: expected an error containing {expect!r}, got {errs!r}")
        else:
            ok = not errs
            if not ok:
                print(f"  [selftest] {name}: expected a clean fixture, got {errs!r}")
        return ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def selftest() -> int:
    failures = 0
    tmp = Path(tempfile.mkdtemp(prefix="gate-fixture-"))
    try:
        _fixture(tmp)
        errs = run_all(tmp, SELFTEST_BANDS)
        if errs:
            print("  [selftest] valid fixture must pass, got:")
            for e in errs:
                print("    " + e)
            failures += 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    def drop_zh(root: Path) -> None:
        shutil.rmtree(root / "src/zh/00-alpha")
        _write(root / "src/zh/SUMMARY.md", "# Summary\n")

    cases = [
        ("zh chapter missing", drop_zh, "exists in src/en but not in src/zh"),
        ("appendix missing in zh",
         lambda r: (shutil.rmtree(r / "src/zh/appendix/a-demo"),
                    _write(r / "src/zh/SUMMARY.md", "# Summary\n\n- [一个最小章节](00-alpha/index.md)\n")),
         "appendix/a-demo exists in src/en but not in src/zh"),
        ("appendix heading missing",
         lambda r: (_write(r / "src/en/appendix/a-demo/index.md",
                           FIXTURE_APPENDIX_EN.replace("## The lab", "## The experiments"))),
         "appendix/a-demo: missing heading"),
        ("pending appendix also in zh",
         lambda r: (_write(r / "facts/pending.toml", 'slugs = ["appendix/a-demo"]\n')),
         "pending slug appendix/a-demo also exists in src/zh"),
        ("two pending slugs",
         lambda r: (_write(r / "facts/pending.toml", 'slugs = ["00-alpha", "01-beta"]\n')),
         "at most one is allowed"),
        ("pending but zh exists",
         lambda r: (_write(r / "facts/pending.toml", 'slugs = ["00-alpha"]\n')),
         "also exists in src/zh"),
        ("summary order differs",
         lambda r: (_write(r / "src/zh/SUMMARY.md",
                            "# Summary\n\n- [x](00-alpha/index.md)\n- [y](01-beta/index.md)\n")),
         "SUMMARY.md order differs"),
        ("unknown number key",
         lambda r: (_write(r / "src/en/00-alpha/index.md",
                            FIXTURE_EN.replace("{{num:demo.calc}}", "{{num:nope.key}}"))),
         "unknown number key"),
        ("raw measurement literal",
         lambda r: (_write(r / "src/en/00-alpha/index.md",
                            FIXTURE_EN.replace("## The formula",
                                               "It was 0.123456 here.\n\n## The formula"))),
         "looks like a measurement"),
        ("bad status",
         lambda r: (_write(r / "src/en/00-alpha/index.md",
                            FIXTURE_EN.replace("status: draft", "status: finished"))),
         "not one of"),
        ("route without appendix G",
         lambda r: (_write(r / "src/en/00-alpha/index.md",
                            FIXTURE_EN.replace("kind: measured", "kind: route")),
                    _write(r / "src/zh/00-alpha/index.md",
                           FIXTURE_ZH.replace("kind: measured", "kind: route"))),
         "Appendix G"),
        ("preface heading missing",
         lambda r: (_write(r / "src/en/preface/index.md",
                           PREFACE_FIXTURE_EN.replace("## The formula", "## The recipe")),
                    _write(r / "src/zh/preface/index.md", PREFACE_FIXTURE_ZH),
                    _write(r / "src/en/SUMMARY.md",
                           "# Summary\n\n- [Preface](preface/index.md)\n- [A](00-alpha/index.md)\n"
                           "- [Appendix A](appendix/a-demo/index.md)\n"),
                    _write(r / "src/zh/SUMMARY.md",
                           "# Summary\n\n- [前言](preface/index.md)\n- [A](00-alpha/index.md)\n"
                           "- [附录 A](appendix/a-demo/index.md)\n")),
         "preface: missing heading"),
        ("preface shorter than the band is clean",
         lambda r: (_write(r / "src/en/preface/index.md", PREFACE_FIXTURE_EN),
                    _write(r / "src/zh/preface/index.md", PREFACE_FIXTURE_ZH),
                    _write(r / "src/en/SUMMARY.md",
                           "# Summary\n\n- [Preface](preface/index.md)\n- [A](00-alpha/index.md)\n"
                           "- [Appendix A](appendix/a-demo/index.md)\n"),
                    _write(r / "src/zh/SUMMARY.md",
                           "# Summary\n\n- [前言](preface/index.md)\n- [A](00-alpha/index.md)\n"
                           "- [附录 A](appendix/a-demo/index.md)\n")),
         ""),
        ("heading missing",
         lambda r: (_write(r / "src/en/00-alpha/index.md",
                            FIXTURE_EN.replace("## The lab", "## The experiments"))),
         "missing heading"),
        ("below word band",
         lambda r: (_write(r / "src/en/00-alpha/index.md", SHORT_EN)),
         "outside the band"),
        ("mention far before its caption",
         lambda r: (_write(r / "src/en/00-alpha/index.md",
                            FIXTURE_EN.replace("\n<figure>", "\n" + "\n".join(["Filler line."] * 34) + "\n\n<figure>", 1))),
         "lines before its caption"),
        ("missing zh figure",
         lambda r: (root_unlink(r / "figures/00-1-demo.zh.svg")),
         "missing"),
        ("figure colour",
         lambda r: (_write(r / "figures/00-1-demo.en.svg",
                            FIXTURE_SVG_EN.replace('fill="currentColor"', 'fill="#ffffff"', 1))),
         "colour"),
        ("cjk in english figure",
         lambda r: (_write(r / "figures/00-1-demo.en.svg",
                            FIXTURE_SVG_EN.replace(">loss<", ">损失<"))),
         "contains CJK"),
        ("font size",
         lambda r: (_write(r / "figures/00-1-demo.en.svg",
                            FIXTURE_SVG_EN.replace('font-size="13"', 'font-size="10"', 1))),
         "font-size"),
        ("figure number not in facts",
         lambda r: (_write(r / "figures/00-1-demo.en.svg",
                            FIXTURE_SVG_EN.replace(">1.204<", ">9.999<"))),
         "is not a facts value"),
        ("not well-formed xml",
         lambda r: (_write(r / "figures/00-1-demo.en.svg",
                            FIXTURE_SVG_EN.replace(">loss<", ">loss <oops<"))),
         "not well-formed XML"),
        ("glossary label disagreement",
         lambda r: (_write(r / "figures/labels/00-1-demo.toml",
                           'caption = { en = "loss", zh = "亏损" }\n')),
         "disagrees with the glossary"),
        ("wrong language include",
         lambda r: (_write(r / "src/en/00-alpha/index.md",
                            FIXTURE_EN.replace("00-1-demo.en.svg", "00-1-demo.zh.svg"))),
         "includes the .zh.svg"),
    ]
    for name, mutate, expect in cases:
        if not _case(name, mutate, expect):
            failures += 1
        else:
            print(f"  [selftest] ok: {name}")

    if failures:
        print(f"selftest: {failures} case(s) failed", file=sys.stderr)
        return 1
    print(f"selftest: {len(cases)} failure cases + the clean fixture all behaved")
    return 0


def root_unlink(path: Path) -> None:
    if path.exists():
        path.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true", help="prove the checks can fail")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--root", default=str(ROOT), help="repository root (selftest uses a temp tree)")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    root = Path(args.root)
    errs = run_all(root)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        print(f"gate: {len(errs)} failure(s)", file=sys.stderr)
        return 1
    if not args.quiet:
        chapters = {lang: len(chapter_dirs(root, lang)) for lang in LANGS}
        print(f"gate: clean ({chapters['en']} en / {chapters['zh']} zh chapters)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
