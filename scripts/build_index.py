"""Build persisted Thai Lexical BM25 and Qdrant Dense indexes from iApp data.zip."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.data.iapp_loader import (
    build_canonical_corpus,
    chunk_passages,
    load_iapp_splits,
    verify_answer_span_coverage,
    verify_zip_md5,
)
from src.providers import get_embeddings
from src.retrieval.dense_qdrant import build_qdrant_index
from src.retrieval.lexical import ThaiLexicalRetriever


def build_all_indexes(settings: Settings) -> dict:
    t0 = time.perf_counter()
    actual_md5 = verify_zip_md5(settings.data_zip_path, settings.expected_zip_md5)
    splits = load_iapp_splits(settings.data_zip_path)
    passages = build_canonical_corpus(splits)
    documents = chunk_passages(
        passages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    span_coverage = verify_answer_span_coverage(documents, splits)

    t_lex = time.perf_counter()
    lexical = ThaiLexicalRetriever.from_documents(documents)
    lexical.save(settings.lexical_index_path)
    lex_sec = round(time.perf_counter() - t_lex, 2)

    t_q = time.perf_counter()
    embeddings = get_embeddings(settings)
    points_count = build_qdrant_index(
        documents=documents,
        embeddings=embeddings,
        qdrant_path=settings.qdrant_path,
        qdrant_url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
        batch_size=64,
    )
    qdrant_sec = round(time.perf_counter() - t_q, 2)

    meta = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_zip_md5": actual_md5,
        "total_questions": sum(len(v) for v in splits.values()),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "total_passages": len(passages),
        "total_chunks": len(documents),
        "qdrant_points_count": points_count,
        "qdrant_collection": settings.qdrant_collection,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embedding_model": settings.embedding_model,
        "embedding_mode": settings.embedding_mode,
        "span_coverage": span_coverage,
        "build_seconds": {
            "lexical": lex_sec,
            "qdrant": qdrant_sec,
            "total": round(time.perf_counter() - t0, 2),
        },
    }
    settings.index_meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(settings.index_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def main() -> None:
    settings = Settings.from_env()
    print(f"Building Thai Wikipedia RAG indexes (embedding_mode={settings.embedding_mode}, model={settings.embedding_model})...")
    meta = build_all_indexes(settings)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
