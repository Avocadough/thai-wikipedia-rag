"""Expand Thai Wikipedia RAG corpus via official MediaWiki API into a separate collection."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.data.iapp_loader import (
    build_canonical_corpus,
    canonical_passage_id,
    chunk_passages,
    load_iapp_splits,
    wikipedia_source_url,
)
from src.providers import get_embeddings
from src.retrieval.dense_qdrant import build_qdrant_index
from src.retrieval.lexical import ThaiLexicalRetriever

MEDIAWIKI_API = "https://th.wikipedia.org/w/api.php"
USER_AGENT = "ThaiWikipediaRAG/1.0 (https://github.com/Avocadough/thai-wikipedia-rag)"


def fetch_random_thai_wiki_articles(
    limit: int = 100,
    min_chars: int = 120,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Fetch random Thai Wikipedia articles (namespace 0) with plain-text extracts."""
    articles: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    own_client = client is None
    http = client or httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=20.0,
        follow_redirects=True,
    )
    try:
        attempts = 0
        while len(articles) < limit and attempts < max(10, limit // 5 + 10):
            attempts += 1
            batch_size = min(20, max(5, limit - len(articles)))
            resp = http.get(
                MEDIAWIKI_API,
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "random",
                    "grnnamespace": "0",
                    "grnlimit": str(batch_size),
                    "prop": "extracts|info",
                    "explaintext": "1",
                    "exintro": "1",
                    "inprop": "url",
                },
            )
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            for page in pages.values():
                title = (page.get("title") or "").strip()
                extract = (page.get("extract") or "").strip()
                if not title or title in seen_titles or len(extract) < min_chars:
                    continue
                seen_titles.add(title)
                articles.append(
                    {
                        "pageid": int(page.get("pageid", 0)),
                        "title": title,
                        "extract": extract,
                        "source_url": page.get("fullurl") or wikipedia_source_url(title),
                    }
                )
                if len(articles) >= limit:
                    break
            time.sleep(0.15)
    finally:
        if own_client:
            http.close()
    return articles


def merge_iapp_and_wiki_articles(
    iapp_passages: list[dict[str, Any]],
    extra_articles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge canonical iApp passages with fetched MediaWiki extracts, deduplicated by context."""
    by_pid: dict[str, dict[str, Any]] = {p["passage_id"]: dict(p) for p in iapp_passages}
    for art in extra_articles:
        context = art["extract"].strip()
        if not context:
            continue
        pid = canonical_passage_id(context)
        if pid not in by_pid:
            title = art["title"].strip()
            by_pid[pid] = {
                "passage_id": pid,
                "context": context,
                "title": title,
                "article_ids": [f"mw_{art.get('pageid', 0)}"],
                "splits_seen": ["mediawiki_extra"],
                "source_url": art.get("source_url") or wikipedia_source_url(title),
            }
    merged = list(by_pid.values())
    merged.sort(key=lambda p: p["passage_id"])
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand Thai Wikipedia corpus via MediaWiki API.")
    parser.add_argument("--limit", type=int, default=100, help="Number of extra articles to fetch")
    parser.add_argument(
        "--collection",
        type=str,
        default="thai_wiki_expanded_v1",
        help="Separate Qdrant collection name (keeps thai_wiki_iapp_v1 untouched)",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    t0 = time.perf_counter()

    print(f"Fetching {args.limit} Thai Wikipedia articles from MediaWiki API...")
    extra_articles = fetch_random_thai_wiki_articles(limit=args.limit)

    extra_dir = settings.project_root / "data" / "wiki_extra"
    extra_dir.mkdir(parents=True, exist_ok=True)
    extra_jsonl = extra_dir / "articles.jsonl"
    with open(extra_jsonl, "w", encoding="utf-8") as f:
        for art in extra_articles:
            f.write(json.dumps(art, ensure_ascii=False) + "\n")

    splits = load_iapp_splits(settings.data_zip_path)
    iapp_passages = build_canonical_corpus(splits)
    merged_passages = merge_iapp_and_wiki_articles(iapp_passages, extra_articles)
    documents = chunk_passages(
        merged_passages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    lex_path = settings.project_root / "data" / "index" / "lexical_expanded_bm25.json"
    meta_path = settings.project_root / "data" / "index" / "index_expanded_meta.json"

    lexical = ThaiLexicalRetriever.from_documents(documents)
    lexical.save(lex_path)

    embeddings = get_embeddings(settings)
    points_count = build_qdrant_index(
        documents=documents,
        embeddings=embeddings,
        qdrant_path=settings.qdrant_path,
        qdrant_url=settings.qdrant_url,
        collection_name=args.collection,
        batch_size=64,
    )

    meta = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "iapp_passages": len(iapp_passages),
        "fetched_extra_articles": len(extra_articles),
        "merged_total_passages": len(merged_passages),
        "total_chunks": len(documents),
        "qdrant_points_count": points_count,
        "qdrant_collection": args.collection,
        "lexical_index_path": str(lex_path),
        "extra_articles_path": str(extra_jsonl),
        "build_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
