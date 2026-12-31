"""Immutable SQLite snapshots; original bytes and verbatim paragraphs are checked."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
from datetime import datetime, timezone
from xml.etree import ElementTree as ET
from zipfile import ZipFile

HASH_ALGORITHM = "sha256:utf8:paragraphs_join_lf:v1"
PARSER_VERSION = "official-word-paragraphs:v2"
W = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def body_hash(paragraphs: list[str]) -> str:
    return digest("\n".join(paragraphs).encode("utf-8"))


def contained_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("source_path_outside_corpus")
    return path


def word_paragraphs(path: Path) -> list[str]:
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    return ["".join(t.text or "" for t in p.findall(".//w:t", W))
            for p in root.findall(".//w:body/w:p", W)]


def verify_file(root: Path, relative: str, expected: str, cache: dict) -> dict:
    if not relative or not expected:
        return {"ok": False, "reason": "missing_source_metadata"}
    path = contained_path(root, relative)
    if relative not in cache:
        cache[relative] = digest(path.read_bytes()) if path.is_file() else None
    actual = cache[relative]
    return {"ok": actual == expected, "path": relative, "sha256": actual,
            "expected_sha256": expected,
            "reason": None if actual == expected else ("source_missing" if actual is None else "source_hash_mismatch")}


def convert_legacy_doc(path: Path, antiword: Path | None = None) -> list[str]:
    """Maintenance-only conversion. Original DOC remains the authoritative file."""
    if antiword:
        executable = antiword.resolve()
        environment = dict(os.environ)
        mapping = executable.parent.parent / "share/antiword"
        if mapping.is_dir():
            environment["ANTIWORDHOME"] = str(mapping)
        result = subprocess.run([str(executable), "-x", "db", str(path)],
                                capture_output=True, timeout=45, check=False, env=environment)
        if result.returncode:
            raise ValueError("antiword_conversion_failed")
        root = ET.fromstring(result.stdout)
        # Remove only the ASCII framing whitespace inserted by antiword's XML writer.
        return ["".join(p.itertext()).strip("\n ") for p in root.findall(".//para")]
    executable = shutil.which("libreoffice")
    if not executable:
        raise ValueError("legacy_doc_converter_unavailable")
    with tempfile.TemporaryDirectory(prefix="legalqa-doc-") as temporary:
        directory = Path(temporary)
        profile = (directory / "profile").as_uri()
        result = subprocess.run(
            [executable, f"-env:UserInstallation={profile}", "--headless", "--convert-to", "docx",
             "--outdir", str(directory), str(path)], capture_output=True, timeout=45, check=False)
        converted = directory / (path.stem + ".docx")
        if result.returncode or not converted.is_file():
            raise ValueError("legacy_doc_conversion_failed")
        return word_paragraphs(converted)


def verify_paragraphs(article: dict, root: Path, cache: dict, convert_doc: bool, antiword=None) -> dict:
    path = contained_path(root, article["source_file"])
    fmt = article["source_format"]
    if fmt == "DOCX":
        if str(path) not in cache:
            cache[str(path)] = word_paragraphs(path)
        paragraphs = cache[str(path)]
        start, stop = article["source_paragraph_start"], article["source_paragraph_stop"]
        actual = [p for p in paragraphs[start:stop] if p.strip()]
        # Check the next article boundary so that deleting a final paragraph cannot pass.
        following = next((p for p in paragraphs[stop:] if p.strip()), "")
        boundary_ok = not following or bool(re.match(r"第[〇零一二三四五六七八九十百千万0-9]+[条章节编]", following))
        ok = actual == article["paragraphs"] and boundary_ok
        return {"ok": ok, "method": "original_docx_paragraph_range",
                "start": start, "stop": stop, "reason": None if ok else "source_text_mismatch"}
    if fmt == "DOC" and (convert_doc or antiword):
        if str(path) not in cache:
            cache[str(path)] = convert_legacy_doc(path, antiword)
        nonempty = [p for p in cache[str(path)] if p.strip()]
        expected = article["paragraphs"]
        hits = [i for i, p in enumerate(nonempty) if p == expected[0]]
        for start in hits:
            stop = start + 1
            while stop < len(nonempty) and not re.match(r"第[〇零一二三四五六七八九十百千万0-9]+条", nonempty[stop]):
                stop += 1
            if nonempty[start:stop] == expected:
                return {"ok": True, "method": "antiword_xml_full_article" if antiword else "libreoffice_doc_to_docx_full_article",
                        "parser_sha256": digest(antiword.read_bytes()) if antiword else None,
                        "start": start, "stop": stop, "reason": None}
        return {"ok": False, "reason": "legacy_doc_text_mismatch"}
    return {"ok": False, "reason": "parser_not_enabled"}


def build_snapshot(root: Path, output: Path, convert_doc=False, antiword=None) -> dict:
    root = root.resolve()
    seed_path = root / "03_常用法条选编/法条与来源.json"
    raw = seed_path.read_bytes()
    seed = json.loads(raw)
    files, parsed = {}, {}
    articles, quarantined = [], []
    sources = {item["source_id"]: item for item in seed["sources"]}
    for item in seed["articles"]:
        a = dict(item)
        a["version_id"] = "v-" + digest(canonical(a["version"]).encode())[:20]
        a["article_id"] = f"s{a['source_id']}-{a['version_id']}-a{a['article_number']}"
        checks = [verify_file(root, a["source_file"], a["source_sha256"], files)]
        version = a["version"]
        # For DOC/DOCX seeds, also check the official PDF recorded for that version.
        if version.get("local_path") != a["source_file"]:
            checks.append(verify_file(root, version.get("local_path"), version.get("sha256"), files))
        reasons = [c["reason"] for c in checks if not c["ok"]]
        source = sources.get(a["source_id"], {})
        if any(a[key] != source.get(source_key) for key, source_key in
               (("law_title", "title"), ("source_page", "source_page"),
                ("source_file", "local_path"), ("source_sha256", "sha256"))):
            reasons.append("source_metadata_mismatch")
        if body_hash(a["paragraphs"]) != a["body_sha256"]:
            reasons.append("body_hash_mismatch")
        proof = {"ok": False, "reason": "source_not_verified"}
        if not reasons:
            try:
                proof = verify_paragraphs(a, root, parsed, convert_doc, antiword)
            except (ValueError, OSError, ET.ParseError, subprocess.TimeoutExpired) as error:
                proof = {"ok": False, "reason": str(error)}
            if not proof["ok"]:
                reasons.append(proof["reason"])
        a.update(hash_algorithm=HASH_ALGORITHM, file_checks=checks, parse_proof=proof,
                 integrity_status="verified" if not reasons else "quarantined",
                 # Integrity does not establish present-day validity or applicability.
                 applicability_status="unknown", legal_review_status="pending",
                 source_verified_at=version.get("checked_date", seed.get("checked_date")),
                 coverage_note=version.get("version_note", version.get("content_note", "selected_articles_only")))
        if reasons:
            quarantined.append({"article_id": a["article_id"], "law_title": a["law_title"],
                                "article_number": a["article_number"], "reasons": reasons})
        else:
            articles.append(a)
    pages = []
    manifest = root / "02_生活场景/案例来源.json"
    if manifest.exists():
        for index, page in enumerate(json.loads(manifest.read_text()), 1):
            proof = verify_file(root, "02_生活场景/" + page["local_path"], page["sha256"], files)
            pages.append({**page, "page_id": f"case-page-{index}", "file_check": proof,
                          "entity_type": "publication_page", "case_extraction_status": "pending"})
    payload = {"seed_sha256": digest(raw), "parser_version": PARSER_VERSION,
               "articles": articles, "quarantined": quarantined, "case_pages": pages}
    snapshot_id = "corpus-" + digest(canonical(payload).encode())[:24]
    report = {"snapshot_id": snapshot_id, "seed_checked_date": seed.get("checked_date"),
              "built_at": datetime.now(timezone.utc).isoformat(), "article_total": len(seed["articles"]),
              "indexed_articles": len(articles), "quarantined": quarantined,
              "verified_case_pages": sum(p["file_check"]["ok"] for p in pages),
              "structured_cases": 0, "legal_review_status": "pending",
              "hash_algorithm": HASH_ALGORITHM, "parser_version": PARSER_VERSION,
              "seed_sha256": digest(raw)}
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError("snapshot_output_exists: use a new path, then explicitly switch the service")
    handle, temporary = tempfile.mkstemp(prefix=".snapshot-", dir=output.parent)
    os.close(handle)
    try:
        with sqlite3.connect(temporary) as db:
            db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE articles (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
            db.execute("CREATE TABLE case_pages (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
            db.execute("INSERT INTO meta VALUES ('report', ?)", (canonical(report),))
            db.executemany("INSERT INTO articles VALUES (?, ?)", [(a["article_id"], canonical(a)) for a in articles])
            db.executemany("INSERT INTO case_pages VALUES (?, ?)", [(p["page_id"], canonical(p)) for p in pages])
        # Link creation fails if another builder won the race; never overwrite a published snapshot.
        os.link(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return report


class Corpus:
    def __init__(self, database: Path, root: Path):
        self.database, self.root = database.resolve(), root.resolve()
        with sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True) as db:
            self.report = json.loads(db.execute("SELECT value FROM meta WHERE key='report'").fetchone()[0])
            self.articles = {key: json.loads(value) for key, value in db.execute("SELECT id,data FROM articles ORDER BY id")}
            case_pages = [json.loads(value) for _, value in db.execute("SELECT id,data FROM case_pages ORDER BY id")]
        self.snapshot_id = self.report["snapshot_id"]
        # Reproduce original selection order before hashing; SQL order is different.
        payload = {"seed_sha256": self.report["seed_sha256"], "parser_version": self.report["parser_version"],
                   "articles": sorted(self.articles.values(), key=lambda a: a["index"]),
                   "quarantined": self.report["quarantined"],
                   "case_pages": sorted(case_pages, key=lambda p: int(p["page_id"].rsplit("-", 1)[1]))}
        expected = "corpus-" + digest(canonical(payload).encode())[:24]
        if expected != self.snapshot_id or any(key != value["article_id"] for key, value in self.articles.items()):
            raise ValueError("snapshot_content_hash_mismatch")

    def check_snapshot(self, snapshot_id):
        if snapshot_id is not None and snapshot_id != self.snapshot_id:
            raise ValueError("snapshot_mismatch")

    def get(self, article_id: str, snapshot_id=None) -> dict:
        self.check_snapshot(snapshot_id)
        if article_id not in self.articles:
            raise ValueError("unknown_article_id")
        return json.loads(canonical(self.articles[article_id]))

    def live_integrity(self, article: dict) -> list[str]:
        errors, cache = [], {}
        if body_hash(article["paragraphs"]) != article["body_sha256"]:
            errors.append("body_hash_mismatch")
        if article["hash_algorithm"] != HASH_ALGORITHM or not article["parse_proof"].get("ok"):
            errors.append("parse_or_hash_algorithm_unverified")
        for recorded in article["file_checks"]:
            check = verify_file(self.root, recorded["path"], recorded["expected_sha256"], cache)
            if not check["ok"]:
                errors.append(check["reason"])
        return errors
