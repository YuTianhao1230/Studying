#!/usr/bin/env python3
"""Read-only structural and textual checks for the two history knowledge bases."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import html
import importlib.util
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import unquote
import warnings
import xml.etree.ElementTree as ET


DOMAINS = ("中国历史与文明", "世界史")
MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".gif", ".webp"}
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
URL = re.compile(r"(?:https?|file)://[^\s<>]+")
LINK_LABEL = r"!?\[(?:[^\[\]\n]|\[[^\]\n]*\])*\]"
WORLD_PERIOD_HEADINGS = [
    "时间与主题", "形成条件", "各地区的并行变化", "社会生活与历史联系",
    "事件与人物串联", "四条主线在本期的交汇", "延伸阅读", "相邻时期",
]


def slug(text):
    text = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]*>", "", html.unescape(text)).lower()
    return "".join(
        c for c in text
        if c in "-_ " or not unicodedata.category(c).startswith(("P", "S", "C"))
    ).replace(" ", "-")


def outside_fences(text):
    """Keep offsets/line numbers stable while hiding fenced code."""
    fence = None
    result = []
    for line in text.splitlines(keepends=True):
        m = re.match(r"^\s{0,3}(`{3,}|~{3,})(.*)$", line.rstrip("\n"))
        if fence:
            if m and m[1][0] == fence[0] and len(m[1]) >= fence[1] and not m[2].strip():
                fence = None
            result.append(" " * len(line.rstrip("\n")) + ("\n" if line.endswith("\n") else ""))
        elif m:
            fence = (m[1][0], len(m[1]))
            result.append(" " * len(line.rstrip("\n")) + ("\n" if line.endswith("\n") else ""))
        else:
            result.append(line)
    return "".join(result), fence is not None


def headings(text):
    plain, unclosed = outside_fences(text)
    result = []
    for no, line in enumerate(plain.splitlines(), 1):
        m = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if m:
            result.append((no, len(m[1]), m[2]))
    return result, unclosed


def anchors(text):
    result, seen = set(), Counter()
    for _, _, title in headings(text)[0]:
        key = slug(title)
        result.add(key + (f"-{seen[key]}" if seen[key] else ""))
        seen[key] += 1
    result.update(re.findall(r'(?:id|name)=["\']([^"\']+)["\']', text))
    return result


def links(text):
    """Read inline/reference links and HTML attributes, including balanced URLs."""
    text, _ = outside_fences(text)
    for match in re.finditer(LINK_LABEL + r"\(", text):
        start = match.end()
        if start < len(text) and text[start] == "<":
            end = text.find(">", start)
            if end != -1:
                yield match.start(), text[start + 1:end], match.group().startswith("!")
            continue
        depth, end = 1, start
        while end < len(text) and depth:
            if text[end] == "(" and text[end - 1] != "\\":
                depth += 1
            if text[end] == ")" and text[end - 1] != "\\":
                depth -= 1
            end += 1
        if depth == 0:
            target = re.split(r'\s+["\']', text[start:end - 1], maxsplit=1)[0]
            yield match.start(), target, match.group().startswith("!")
    definitions = {}
    for match in re.finditer(r"^\s*\[([^]]+)\]:\s*<?([^>\s]+)>?", text, re.M):
        definitions[match[1].casefold()] = match[2]
        yield match.start(), match[2], False
    for match in re.finditer(r"!?\[([^]\n]+)\]\[([^]\n]*)\]", text):
        key = (match[2] or match[1]).casefold()
        yield match.start(), definitions.get(key, f"__undefined_reference__/{key}"), match.group().startswith("!")
    for match in re.finditer(r'<(?:a|img|source)\b[^>]*\b(?:src|href)=["\']([^"\']+)["\']', text):
        yield match.start(), match[1], match.group().startswith("<img")


def destination(path, target):
    target = html.unescape(unquote(target.strip()))
    if SCHEME.match(target) or target.startswith("//"):
        return None, ""
    base, _, anchor = target.partition("#")
    return (path.parent / base).resolve() if base else path.resolve(), anchor


def readable(line):
    # Strip link destinations before checking numbers, punctuation or parentheses.
    line = re.sub(
        "(" + LINK_LABEL + r")\((?:<[^>]*>|(?:[^()\n]|\([^()\n]*\))*)\)",
        lambda m: m[1].lstrip("!")[1:-1], line,
    )
    line = URL.sub("", line)
    return re.sub(r"`[^`]*`", "", line)


def suspicious_text(line):
    """Candidates require human review; none of these regexes certifies a fact."""
    text = readable(line)
    patterns = {
        "missing_number": r"(?:作于|创作于|绘于|绘制于|时年|享年|享寿|生于|卒于|耗时)(?:年(?!间)|岁)",
        "missing_leading_number": r"(?:^|[。！？；]|>\s*)\s*(?:岁(?=[时随起，。])|年的(?=留学|学习|创作))",
        "spaced_digits": r"(?<!\d)\d(?:[ \t]+\d){2,}(?!\d)",
        "joined_years": r"(?<!\d)(?:1\d{3}|20\d{2})(?:1\d{3}|20\d{2})(?!\d)",
        "extraction_residue": r"节点[：:]|身份[：:]的|相关记载主要见",
        "punctuation": r"。{2,}|，{2,}|；{2,}|[，,][。；]|[：:]\s*[。；]",
        "empty_parentheses": r"[（(]\s*[）)]",
        "placeholder": r"\b(?:TODO|TBD|FIXME)\b|待补充|待完善|此处填写|正文待写",
        "html_entity": r"&(?:nbsp|amp|quot|lt|gt)(?:;|·)|&#(?:\d+|x[0-9a-fA-F]+);",
    }
    found = [name for name, pattern in patterns.items() if re.search(pattern, text)]
    pairs = {"(": ")", "（": "）"}
    for opening, closing in pairs.items():
        if text.count(opening) != text.count(closing):
            # Numbered list syntax, such as "1) ..." or "(1) ...".
            if opening == "(" and re.match(r"^\s*\d+\)\s", text):
                text = re.sub(r"^\s*\d+\)\s", "", text)
                if text.count(opening) == text.count(closing):
                    continue
            found.append("parenthesis_candidate")
            break
    if text.count("《") != text.count("》"):
        found.append("book_title_candidate")
    return found


def timeline_findings(text):
    """Flag extraction failures, not disputed dates or general prose length."""
    section = False
    outside = re.sub(r"## 生平时间线\n.*?(?=\n## |\Z)", "", text, flags=re.S)
    lifetime = re.search(r"[（(](?:约)?(前?\d{1,4})[—–－-](?:约)?(前?\d{1,4})[）)]", outside)
    lifespan = None
    if lifetime:
        lifespan = tuple(-int(s[1:]) if s.startswith("前") else int(s) for s in lifetime.groups())
    periods = {
        "春秋": (-770, -476), "战国": (-475, -221), "秦": (-221, -206),
        "西汉": (-202, 8), "东汉": (25, 220), "三国": (220, 280),
        "西晋": (265, 316), "东晋": (317, 420), "隋": (581, 618),
        "唐": (618, 907), "北宋": (960, 1127), "南宋": (1127, 1279),
        "元": (1271, 1368), "明": (1368, 1644), "清": (1644, 1912),
    }
    for no, line in enumerate(text.splitlines(), 1):
        if line.startswith("## "):
            section = line == "## 生平时间线"
        if not section or not line.startswith("| "):
            continue
        cells = [s.strip() for s in re.split(r"(?<!\\)\|", line)[1:-1]]
        if len(cells) != 2 or cells[0] in {"时间", "---"}:
            continue
        time, detail = map(readable, cells)
        if re.search(
            r"本库|人物卡|主要参看|可从.+入手|认识.+应从|其代表性在于|"
            r"这种思想不只是|大型著作的流传并不止于|不是同一件事|后世称其诗为",
            detail,
        ):
            yield no, "timeline_analysis_candidate", line
        if len(detail) > 65 and detail in outside:
            yield no, "timeline_copied_prose_candidate", line
        if time in {"去世后", "即位后"} and re.search(r".{1,8}(?:去世后|即位后)", detail):
            yield no, "timeline_subject_candidate", line
        years = re.findall(r"前?\d{3,4}", time)
        if len(years) != len(set(years)):
            yield no, "timeline_repeated_date", line
        if re.fullmatch(r"\d{1,2}年", time) and re.search(r"\d世纪\d{1,2}年代", detail):
            yield no, "timeline_century_candidate", line
        if lifespan and time in periods:
            start, end = periods[time]
            if lifespan[1] < start or lifespan[0] > end:
                yield no, "timeline_period_candidate", line


class Audit:
    def __init__(self, root, verify_media=True):
        self.root = root.resolve()
        self.verify_media = verify_media
        self.texts = {}
        self.anchors = {}
        self.outgoing = defaultdict(set)
        self.referenced = set()
        self.counts = Counter()
        self.issues = []

    def issue(self, kind, path, line, detail, severity="error"):
        try:
            name = str(path.relative_to(self.root))
        except ValueError:
            name = str(path)
        self.issues.append(dict(
            severity=severity, kind=kind, path=name, line=line, detail=detail[:300]
        ))

    def load(self):
        for domain in DOMAINS:
            base = self.root / domain
            if not base.is_dir():
                self.issue("missing_domain", base, 1, "History directory not found")
                continue
            for path in sorted(base.rglob("*.md")):
                try:
                    text = path.read_text(encoding="utf-8")
                except (UnicodeError, OSError) as exc:
                    self.issue("unreadable_markdown", path, 1, str(exc))
                    continue
                self.texts[path] = text
                self.anchors[path] = anchors(text)
        self.counts["markdown_files"] = len(self.texts)

    def markdown(self):
        for path, text in self.texts.items():
            hs, unclosed = headings(text)
            lines = text.splitlines()
            if not hs or hs[0][1] != 1 or sum(h[1] == 1 for h in hs) != 1:
                self.issue("heading_root", path, 1, "Expected exactly one H1, as first heading")
            for first, second in zip(hs, hs[1:]):
                if second[1] > first[1] + 1:
                    self.issue("heading_jump", path, second[0], second[2])
                if second[1] <= first[1] and not "\n".join(lines[first[0]:second[0] - 1]).strip():
                    self.issue("empty_section", path, first[0], first[2])
            if hs and not "\n".join(lines[hs[-1][0]:]).strip():
                self.issue("empty_section", path, hs[-1][0], hs[-1][2])
            if unclosed:
                self.issue("code_fence", path, 1, "Unclosed code fence")
            if "重要人物" in path.parts and path.name != "README.md":
                for no, kind, detail in timeline_findings(text):
                    self.issue(kind, path, no, detail, "review")
            if "世界史" in path.parts and path.name == "时期介绍.md":
                if [h[2] for h in hs if h[1] == 2] != WORLD_PERIOD_HEADINGS:
                    self.issue("period_structure", path, 1, "Unexpected period H2 sequence")
            plain, _ = outside_fences(text)
            table = []
            for no, line in enumerate(plain.splitlines() + [""], 1):
                if line.startswith("| "):
                    table.append((no, line))
                else:
                    if table:
                        self.table(path, table)
                        table = []
                if any(unicodedata.category(c) == "Co" or c == "\ufffd" for c in line):
                    self.issue("encoding_corruption", path, no, line)
                if path.name == "知识卡片防劣化规范.md":
                    continue
                for kind in suspicious_text(line):
                    self.issue(kind, path, no, line, "review")
            for offset, target, is_image in links(text):
                no = text.count("\n", 0, offset) + 1
                dest, anchor = destination(path, target)
                if dest is None:
                    self.counts["external_link_references_not_fetched"] += 1
                    continue
                self.counts["local_link_references"] += 1
                self.outgoing[path].add(dest)
                if not dest.exists():
                    self.issue("missing_local", path, no, target)
                    continue
                self.referenced.add(dest)
                if anchor and dest.suffix.lower() == ".md":
                    if dest not in self.anchors:
                        self.anchors[dest] = anchors(dest.read_text(encoding="utf-8"))
                    if anchor not in self.anchors[dest]:
                        self.issue("bad_anchor", path, no, target)
                if is_image:
                    self.counts["image_references"] += 1
                    after = lines[no:no + 4]
                    if not any(s.strip() and not s.lstrip().startswith(("#", "!", "|", "<!--")) for s in after):
                        self.issue("caption_candidate", path, no, target, "review")

    def table(self, path, rows):
        if len(rows) < 2:
            self.issue("table_without_header", path, rows[0][0], rows[0][1])
            return
        if not re.fullmatch(r"[\s|:\-]+", rows[1][1]):
            self.issue("table_without_header", path, rows[0][0], rows[0][1])
        widths = {len(re.split(r"(?<!\\)\|", line)) for _, line in rows}
        if len(widths) != 1:
            self.issue("table_column_count", path, rows[0][0], str(sorted(widths)))
        for no, line in rows[2:]:
            cells = re.split(r"(?<!\\)\|", line)[1:-1]
            if path.name == "README.md" and len(cells) == 2:
                label = readable(cells[0]).strip()
                summary = readable(cells[1]).strip().rstrip("。")
                if label == summary or not summary:
                    self.issue("readme_empty_prompt", path, no, line)
            if (path.name == "文物索引.md" or "国家博物馆/分类目录" in str(path)) and len(cells) >= 2:
                if re.search(r"厘米|毫米|公斤", cells[1]):
                    self.issue("dimensions_in_date", path, no, cells[1])

    def indexes(self):
        for path in self.texts:
            if path.name in {"README.md", "知识卡片防劣化规范.md"}:
                continue
            nearest = path.parent / "README.md"
            if nearest not in self.texts:
                self.issue("missing_readme", path, 1, str(nearest))
            elif path not in self.outgoing[nearest]:
                self.issue("readme_coverage", path, 1, str(nearest.relative_to(self.root)))
        for path in self.texts:
            if path.name != "README.md":
                continue
            for child in path.parent.iterdir():
                if child.is_dir() and child.name != "assets" and (child / "README.md") in self.texts:
                    if (child / "README.md") not in self.outgoing[path]:
                        self.issue("readme_child_coverage", path, 1, child.name)
        ch = self.root / DOMAINS[0]
        index = ch / "索引/文物索引.md"
        cards = {p for p in self.texts if p.parent.name == "文物" and p.name != "README.md"}
        special = ch / "文物专题/竹雕五鬼闹判花筒.md"
        if special in self.texts:
            cards.add(special)
        for card in sorted(cards - self.outgoing[index]):
            self.issue("artifact_index_coverage", card, 1, "Missing from 文物索引")
        self.counts["artifact_cards"] = len(cards)
        self.counts["indexed_artifact_cards"] = len(cards & self.outgoing[index])
        if index in self.texts:
            section = ""
            for no, line in enumerate(self.texts[index].splitlines(), 1):
                if line.startswith("## "):
                    section = line[3:].strip()
                for _, target, _ in links(line):
                    dest, _ = destination(index, target)
                    if dest and dest.parent.name == "文物" and re.match(r"\d\d_", dest.parent.parent.name):
                        if section != dest.parent.parent.name[3:]:
                            self.issue("artifact_period_mismatch", index, no, target)
        world_index = self.root / DOMAINS[1] / "查询索引.md"
        types = {"城市", "建筑与文物", "自然景观", "文明与国家", "重要人物", "历史时期"}
        exempt = {"README.md", "时期介绍.md"}
        for path in self.texts:
            rel = path.relative_to(self.root)
            if rel.parts[0] == "世界史" and len(rel.parts) >= 3 and rel.parts[1] in types:
                # Auxiliary comparison pages are indexed by their nearest README.
                if path.name in exempt or path.stem.endswith(("比较", "辨析")):
                    continue
                h2 = [h[2] for h in headings(self.texts[path])[0] if h[1] == 2]
                if h2 == ["主题说明", "内容解析", "关联阅读"]:
                    continue
                if path not in self.outgoing[world_index]:
                    self.issue("world_index_candidate", path, 1, "Not directly linked from 查询索引", "review")

    def media(self):
        media = sorted(
            p for name in DOMAINS for p in (self.root / name).rglob("*")
            if p.is_file() and p.suffix.lower() in MEDIA_SUFFIXES
        )
        self.counts["media_files"] = len(media)
        has_pillow = importlib.util.find_spec("PIL") is not None
        if has_pillow:
            from PIL import Image
        if self.verify_media and not has_pillow:
            self.issue("pillow_unavailable", self.root / ".trae/tools/validate_history_kb.py",
                       1, "Raster verification skipped; install Pillow", "review")
        digests = defaultdict(list)
        for path in media:
            try:
                digests[hashlib.sha256(path.read_bytes()).hexdigest()].append(path)
                if path not in self.referenced:
                    self.issue("unreferenced_media_candidate", path, 1, "No direct Markdown link", "review")
                if not self.verify_media:
                    continue
                if path.suffix.lower() == ".svg":
                    ET.parse(path)
                    self.counts["media_verified"] += 1
                elif has_pillow:
                    with warnings.catch_warnings(record=True) as captured:
                        with Image.open(path) as image:
                            image.verify()
                    # A large but valid image is recorded as information, not corruption.
                    for item in captured:
                        self.issue("media_library_notice", path, 1, str(item.message), "info")
                    self.counts["media_verified"] += 1
            except Exception as exc:
                self.issue("invalid_media", path, 1, str(exc))
        for paths in digests.values():
            if len(paths) > 1:
                self.issue("duplicate_media", paths[0], 1,
                           "; ".join(str(p.relative_to(self.root)) for p in paths), "review")

    def run(self):
        self.load()
        self.markdown()
        self.indexes()
        self.media()
        totals = Counter(row["severity"] for row in self.issues)
        return {
            "root": str(self.root),
            "scope": list(DOMAINS),
            "counts": dict(self.counts),
            "severity_counts": {key: totals[key] for key in ("error", "review", "info")},
            "issue_counts": dict(Counter(row["kind"] for row in self.issues)),
            "limitations": [
                "External URLs are counted, not fetched or certified.",
                "No automatic verification of historical facts, quotations or source suitability.",
                "Caption checks find missing nearby text, not image-caption semantic mismatches.",
                "Text findings are review candidates; quoted lacunae such as □ are not placeholders.",
                "Markdown parsing covers this repository's conventions, not all CommonMark extensions.",
            ],
            "issues": self.issues,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--report", type=Path, help="Optional JSON output path, preferably under /tmp")
    parser.add_argument("--skip-media-verification", action="store_true", help="Skip decoding media, retain references and hashes")
    parser.add_argument("--strict", action="store_true", help="Return failure also for human-review candidates")
    args = parser.parse_args(argv)
    report = Audit(args.root, not args.skip_media_verification).run()
    if args.report:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "issues"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for row in report["issues"]:
        print(f'{row["severity"].upper()} {row["path"]}:{row["line"]} [{row["kind"]}] {row["detail"]}')
    totals = report["severity_counts"]
    return 1 if totals["error"] or (args.strict and totals["review"]) else 0


if __name__ == "__main__":
    sys.exit(main())
