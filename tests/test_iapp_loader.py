"""Tests for iApp loader, deduplicator, chunk offsets, and zero QA leakage."""
from __future__ import annotations

from pathlib import Path

from src.config import Settings
from src.data.iapp_loader import (
    build_canonical_corpus,
    canonical_passage_id,
    chunk_passages,
    load_iapp_splits,
    verify_answer_span_coverage,
    verify_zip_md5,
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
        # Zero QA annotation leakage
        for forbidden in ("question", "question_id", "answers", "created_by", "is_pay"):
            assert forbidden not in m

    coverage = verify_answer_span_coverage(docs, splits)
    for split_name in ("train", "valid", "test"):
        assert coverage[split_name]["coverage_rate"] > 0.98
