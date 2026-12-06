"""Tests for Lexical BM25, Qdrant Dense, and Hybrid RRF retrievers."""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

from src.providers import DeterministicFakeEmbeddings
from src.retrieval.dense_qdrant import QdrantDenseRetriever, build_qdrant_index
from src.retrieval.hybrid import HybridRRFRetriever
from src.retrieval.lexical import ThaiLexicalRetriever


def _sample_docs() -> list[Document]:
    items = [
        (
            "pass_cleo__c000",
            "pass_cleo",
            "คลีโอพัตรา",
            "คลีโอพัตราที่ 7 มีบิดาคือทอเลมีที่ 12 ออเลติส แห่งราชวงศ์ทอเลมี",
        ),
        (
            "pass_bkk__c000",
            "pass_bkk",
            "กรุงเทพมหานคร",
            "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย ตั้งอยู่ริมแม่น้ำเจ้าพระยา",
        ),
        (
            "pass_kku__c000",
            "pass_kku",
            "มหาวิทยาลัยขอนแก่น",
            "มหาวิทยาลัยขอนแก่นเป็นสถาบันอุดมศึกษาในภาคตะวันออกเฉียงเหนือ",
        ),
    ]
    docs: list[Document] = []
    for cid, pid, title, raw in items:
        docs.append(
            Document(
                page_content=f"บทความ: {title}\n{raw}",
                metadata={
                    "chunk_id": cid,
                    "passage_id": pid,
                    "chunk_index": 0,
                    "title": title,
                    "source_url": f"https://th.wikipedia.org/wiki/{title}",
                    "article_ids": [pid],
                    "char_start": 0,
                    "char_end": len(raw),
                    "raw_text": raw,
                },
            )
        )
    return docs


def test_lexical_dense_hybrid_and_compare(tmp_path: Path) -> None:
    docs = _sample_docs()
    embeddings = DeterministicFakeEmbeddings(dim=64)
    qdrant_dir = tmp_path / "qdrant"
    lex_path = tmp_path / "lexical.json"

    lex = ThaiLexicalRetriever.from_documents(docs)
    lex.save(lex_path)
    lex_loaded = ThaiLexicalRetriever.load(lex_path)

    count = build_qdrant_index(
        documents=docs,
        embeddings=embeddings,
        qdrant_path=qdrant_dir,
        qdrant_url=None,
        collection_name="test_wiki",
    )
    assert count == 3

    with QdrantDenseRetriever(
        embeddings=embeddings,
        qdrant_path=qdrant_dir,
        qdrant_url=None,
        collection_name="test_wiki",
    ) as dense:
        hybrid = HybridRRFRetriever(lexical=lex_loaded, dense=dense, rrf_k=60)
        for mode in ("lexical", "dense", "hybrid"):
            hits = hybrid.search("บิดาของคลีโอพัตรา ทอเลมี", mode=mode, k=2)
            assert len(hits) >= 1
            assert hits[0].passage_id == "pass_cleo"
            assert hits[0].method == mode

        comp = hybrid.compare("เมืองหลวงของประเทศไทย แม่น้ำเจ้าพระยา", k=2)
        assert comp["lexical"]["chunks"][0].passage_id == "pass_bkk"
        assert comp["dense"]["chunks"][0].passage_id == "pass_bkk"
        assert comp["hybrid"]["chunks"][0].passage_id == "pass_bkk"
