"""Unit tests for MediaWiki corpus expansion and deduplicated merge logic."""
from __future__ import annotations

import httpx

from scripts.expand_wiki_corpus import (
    fetch_random_thai_wiki_articles,
    merge_iapp_and_wiki_articles,
)
from src.data.iapp_loader import canonical_passage_id, chunk_passages


def test_fetch_and_merge_wiki_articles() -> None:
    payload = {
        "query": {
            "pages": {
                "101": {
                    "pageid": 101,
                    "title": "จังหวัดขอนแก่น",
                    "extract": "จังหวัดขอนแก่นเป็นจังหวัดหนึ่งในภาคตะวันออกเฉียงเหนือของประเทศไทย มีศูนย์กลางการปกครองและการศึกษาที่สำคัญของภูมิภาค",
                    "fullurl": "https://th.wikipedia.org/wiki/จังหวัดขอนแก่น",
                },
                "102": {
                    "pageid": 102,
                    "title": "บทความสั้นเกิน",
                    "extract": "สั้น",
                    "fullurl": "https://th.wikipedia.org/wiki/บทความสั้นเกิน",
                },
            }
        }
    }
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
    with httpx.Client(transport=transport) as client:
        fetched = fetch_random_thai_wiki_articles(limit=1, min_chars=50, client=client)

    assert len(fetched) == 1
    assert fetched[0]["title"] == "จังหวัดขอนแก่น"

    existing_text = "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย"
    iapp_passages = [
        {
            "passage_id": canonical_passage_id(existing_text),
            "context": existing_text,
            "title": "กรุงเทพมหานคร",
            "article_ids": ["a1"],
            "splits_seen": ["train"],
            "source_url": "https://th.wikipedia.org/wiki/กรุงเทพมหานคร",
        }
    ]
    # Include a duplicate of existing_text to verify dedup
    merged = merge_iapp_and_wiki_articles(
        iapp_passages,
        fetched + [{"pageid": 999, "title": "ซ้ำ", "extract": existing_text}],
    )
    assert len(merged) == 2
    docs = chunk_passages(merged, chunk_size=800, chunk_overlap=160)
    assert len(docs) == 2
