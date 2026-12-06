"""Tests for iApp loader, deduplicator, chunk offsets, and zero QA leakage."""
from __future__ import annotations

import pytest

from src.config import Settings
from src.data.iapp_loader import (
    build_canonical_corpus,
    chunk_passages,
    load_iapp_splits,
    verify_answer_span_coverage,
    verify_zip_md5,
)


def test_dedup_chunking_offsets_and_zero_leakage_unit() -> None:
    """Self-contained CI-safe test using in-memory iApp-schema fixture splits."""
    shared_ctx = "คลีโอพัตราที่ 7 มีบิดาคือทอเลมีที่ 12 ออเลติส แห่งราชวงศ์ทอเลมี"
    long_ctx = ("กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย " * 35).strip()
    splits = {
        "train": [
            {
                "article_id": "a1",
                "question_id": "a1_001",
                "title": "คลีโอพัตรา",
                "context": shared_ctx,
                "question": "บิดาของคลีโอพัตราเป็นใคร",
                "answers": {"text": ["ทอเลมีที่ 12 ออเลติส"], "answer_start": [24], "answer_end": [44]},
            }
        ],
        "valid": [
            {
                "article_id": "a1_dup",
                "question_id": "a1_dup_001",
                "title": "คลีโอพัตรา",
                "context": shared_ctx,
                "question": "ราชวงศ์ใด",
                "answers": {"text": ["ราชวงศ์ทอเลมี"], "answer_start": [49], "answer_end": [62]},
            }
        ],
        "test": [
            {
                "article_id": "a2",
                "question_id": "a2_001",
                "title": "กรุงเทพมหานคร",
                "context": long_ctx,
                "question": "เมืองหลวงของประเทศไทยคือที่ใด",
                "answers": {"text": ["กรุงเทพมหานคร"], "answer_start": [0], "answer_end": [13]},
            }
        ],
    }

    passages = build_canonical_corpus(splits)
    assert len(passages) == 2  # shared_ctx deduplicated across train/valid
    cleo = next(p for p in passages if p["title"] == "คลีโอพัตรา")
    assert cleo["article_ids"] == ["a1", "a1_dup"]
    assert cleo["splits_seen"] == ["train", "valid"]

    docs = chunk_passages(passages, chunk_size=300, chunk_overlap=60)
    assert len(docs) >= 3
    for doc in docs:
        m = doc.metadata
        assert doc.page_content == f"บทความ: {m['title']}\n{m['raw_text']}"
        assert m["char_end"] - m["char_start"] == len(m["raw_text"])
        for forbidden in ("question", "question_id", "answers", "created_by", "is_pay"):
            assert forbidden not in m

    coverage = verify_answer_span_coverage(docs, splits)
    assert coverage["train"]["coverage_rate"] == 1.0
    assert coverage["valid"]["coverage_rate"] == 1.0
    assert coverage["test"]["coverage_rate"] == 1.0


@pytest.mark.skipif(
    not Settings.from_env().data_zip_path.exists(),
    reason="Local iApp data.zip not present",
)
def test_iapp_loader_dedup_offsets_and_zero_leakage() -> None:
    settings = Settings.from_env()
    md5 = verify_zip_md5(settings.data_zip_path, settings.expected_zip_md5)
    assert md5 == "6d2aba3470300ae8ea9bf78f75248a65"

    splits = load_iapp_splits(settings.data_zip_path)
    assert len(splits["train"]) == 5733
    assert len(splits["valid"]) == 750
    assert len(splits["test"]) == 759

    passages = build_canonical_corpus(splits)
    assert len(passages) == 1904

    docs = chunk_passages(passages, chunk_size=800, chunk_overlap=160)
    assert len(docs) >= 1904

    for doc in docs:
        m = doc.metadata
        assert doc.page_content == f"บทความ: {m['title']}\n{m['raw_text']}"
        assert m["char_end"] - m["char_start"] == len(m["raw_text"])
        assert m["source_url"].startswith("https://th.wikipedia.org/wiki/")
        for forbidden in ("question", "question_id", "answers", "created_by", "is_pay"):
            assert forbidden not in m

    coverage = verify_answer_span_coverage(docs, splits)
    for split_name in ("train", "valid", "test"):
        assert coverage[split_name]["coverage_rate"] > 0.98
