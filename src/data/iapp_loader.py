"""iApp Thai Wikipedia QA dataset loader, deduplicator, and LangChain chunker."""
from __future__ import annotations

import hashlib
import json
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def verify_zip_md5(zip_path: Path, expected_md5: str) -> str:
    """Verify MD5 checksum of the iApp dataset archive."""
    h = hashlib.md5()
    with open(zip_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    actual = h.hexdigest().lower()
    if expected_md5 and actual != expected_md5.lower():
        raise ValueError(
            f"MD5 mismatch for {zip_path}: expected {expected_md5}, got {actual}"
        )
    return actual


def load_iapp_splits(zip_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load train/valid/test splits from data.zip (each .jsonl member is a JSON array)."""
    splits: dict[str, list[dict[str, Any]]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for split_name in ("train", "valid", "test"):
            member = f"{split_name}.jsonl"
            raw = zf.read(member).decode("utf-8")
            rows = json.loads(raw)
            if not isinstance(rows, list):
                raise ValueError(f"Expected JSON array in {member}, got {type(rows)}")
            splits[split_name] = rows
    return splits


def canonical_passage_id(context: str) -> str:
    """Deterministic canonical passage ID from exact passage text."""
    digest = hashlib.sha256(context.encode("utf-8")).hexdigest()[:12]
    return f"pass_{digest}"


def wikipedia_source_url(title: str) -> str:
    """Build Thai Wikipedia URL from article title."""
    slug = title.strip().replace(" ", "_")
    return "https://th.wikipedia.org/wiki/" + urllib.parse.quote(slug, safe="")


def build_canonical_corpus(
    splits: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Deduplicate exact contexts across splits with zero QA annotation leakage."""
    by_pid: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "valid", "test"):
        for row in splits.get(split_name, []):
            context = row["context"]
            pid = canonical_passage_id(context)
            title = (row.get("title") or "").strip()
            aid = str(row.get("article_id") or "").strip()
            if pid not in by_pid:
                by_pid[pid] = {
                    "passage_id": pid,
                    "context": context,
                    "title": title,
                    "article_ids": [aid] if aid else [],
                    "splits_seen": [split_name],
                    "source_url": wikipedia_source_url(title),
                }
            else:
                entry = by_pid[pid]
                if not entry["title"] and title:
                    entry["title"] = title
                    entry["source_url"] = wikipedia_source_url(title)
                if aid and aid not in entry["article_ids"]:
                    entry["article_ids"].append(aid)
                if split_name not in entry["splits_seen"]:
                    entry["splits_seen"].append(split_name)

    passages = list(by_pid.values())
    for p in passages:
        p["article_ids"].sort()
        p["splits_seen"].sort()
    passages.sort(key=lambda p: p["passage_id"])
    return passages


def chunk_passages(
    passages: list[dict[str, Any]],
    chunk_size: int = 800,
    chunk_overlap: int = 160,
) -> list[Document]:
    """Chunk canonical passages into LangChain Documents with exact char offsets and title prefix."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,
    )
    documents: list[Document] = []
    for p in passages:
        context = p["context"]
        title = p["title"]
        pid = p["passage_id"]
        source_url = p["source_url"]
        article_ids = p["article_ids"]

        split_docs = splitter.create_documents([context])
        for idx, sd in enumerate(split_docs):
            raw_text = sd.page_content
            char_start = int(sd.metadata["start_index"])
            char_end = char_start + len(raw_text)
            if context[char_start:char_end] != raw_text:
                raise ValueError(
                    f"Offset alignment mismatch in {pid} chunk {idx}: "
                    f"[{char_start}:{char_end}]"
                )
            chunk_id = f"{pid}__c{idx:03d}"
            indexed_content = f"บทความ: {title}\n{raw_text}"
            documents.append(
                Document(
                    page_content=indexed_content,
                    metadata={
                        "chunk_id": chunk_id,
                        "passage_id": pid,
                        "chunk_index": idx,
                        "title": title,
                        "source_url": source_url,
                        "article_ids": list(article_ids),
                        "char_start": char_start,
                        "char_end": char_end,
                        "raw_text": raw_text,
                    },
                )
            )
    return documents


def verify_answer_span_coverage(
    documents: list[Document],
    splits: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Verify how many annotated answer spans fall completely inside at least one chunk."""
    by_pid: dict[str, list[tuple[int, int]]] = {}
    for doc in documents:
        pid = doc.metadata["passage_id"]
        by_pid.setdefault(pid, []).append(
            (int(doc.metadata["char_start"]), int(doc.metadata["char_end"]))
        )

    report: dict[str, dict[str, Any]] = {}
    for split_name, rows in splits.items():
        total = len(rows)
        covered = 0
        for row in rows:
            pid = canonical_passage_id(row["context"])
            spans = by_pid.get(pid, [])
            ans = row.get("answers", {})
            starts = ans.get("answer_start", [])
            ends = ans.get("answer_end", [])
            texts = ans.get("text", [])
            row_ok = False
            for idx, (s, t) in enumerate(zip(starts, texts)):
                e = ends[idx] if idx < len(ends) else (s + len(t))
                if any(cs <= s and e <= ce for cs, ce in spans):
                    row_ok = True
                    break
            if row_ok:
                covered += 1
        report[split_name] = {
            "total": total,
            "covered": covered,
            "coverage_rate": round(covered / total, 6) if total else 1.0,
        }
    return report
