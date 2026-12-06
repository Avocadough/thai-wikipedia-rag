"""End-to-end FastAPI TestClient tests for Thai Wikipedia RAG."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src.api.server import create_app
from src.config import Settings
from src.providers import DeterministicFakeEmbeddings
from src.retrieval.dense_qdrant import build_qdrant_index
from src.retrieval.lexical import ThaiLexicalRetriever


def test_api_endpoints_e2e(tmp_path: Path) -> None:
    docs = [
        Document(
            page_content="บทความ: คลีโอพัตรา\nคลีโอพัตราที่ 7 มีบิดาคือทอเลมีที่ 12 ออเลติส",
            metadata={
                "chunk_id": "pass_111111111111__c000",
                "passage_id": "pass_111111111111",
                "chunk_index": 0,
                "title": "คลีโอพัตรา",
                "source_url": "https://th.wikipedia.org/wiki/คลีโอพัตรา",
                "article_ids": ["a1"],
                "char_start": 0,
                "char_end": 50,
                "raw_text": "คลีโอพัตราที่ 7 มีบิดาคือทอเลมีที่ 12 ออเลติส",
            },
        ),
        Document(
            page_content="บทความ: กรุงเทพมหานคร\nกรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย",
            metadata={
                "chunk_id": "pass_222222222222__c000",
                "passage_id": "pass_222222222222",
                "chunk_index": 0,
                "title": "กรุงเทพมหานคร",
                "source_url": "https://th.wikipedia.org/wiki/กรุงเทพมหานคร",
                "article_ids": ["a2"],
                "char_start": 0,
                "char_end": 41,
                "raw_text": "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย",
            },
        ),
    ]
    lex_path = tmp_path / "lexical.json"
    qdrant_dir = tmp_path / "qdrant"
    meta_path = tmp_path / "meta.json"
    meta_path.write_text('{"total_passages": 2, "total_chunks": 2}', encoding="utf-8")

    lex = ThaiLexicalRetriever.from_documents(docs)
    lex.save(lex_path)
    build_qdrant_index(docs, DeterministicFakeEmbeddings(dim=64), qdrant_dir, None, "api_test")

    settings = Settings(
        qdrant_path=qdrant_dir,
        qdrant_collection="api_test",
        lexical_index_path=lex_path,
        index_meta_path=meta_path,
        embedding_mode="fake",
        llm_mode="mock",
    )
    app = create_app(settings)

    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "Thai Wikipedia RAG" in r_root.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["qdrant_points"] == 2

        r_search = client.post("/api/search", json={"query": "บิดาของคลีโอพัตรา", "mode": "hybrid", "top_k": 2})
        assert r_search.status_code == 200
        assert r_search.json()["chunks"][0]["title"] == "คลีโอพัตรา"

        r_ask = client.post("/api/ask", json={"query": "บิดาของคลีโอพัตราคือใคร", "mode": "hybrid", "top_k": 2})
        assert r_ask.status_code == 200
        ask_data = r_ask.json()
        assert ask_data["abstained"] is False
        assert "ทอเลมีที่ 12 ออเลติส" in ask_data["answer"]
        assert ask_data["citations"] == ["pass_111111111111__c000"]

        r_comp = client.post("/api/compare", json={"query": "เมืองหลวงของประเทศไทย", "top_k": 2})
        assert r_comp.status_code == 200
        comp_data = r_comp.json()
        assert comp_data["lexical"]["chunks"][0]["title"] == "กรุงเทพมหานคร"
        assert comp_data["dense"]["chunks"][0]["title"] == "กรุงเทพมหานคร"
        assert comp_data["hybrid"]["chunks"][0]["title"] == "กรุงเทพมหานคร"
