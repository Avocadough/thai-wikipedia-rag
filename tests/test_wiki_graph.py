"""Unit tests for Thai Wikipedia LangGraph workflow (mock + fake LLM edge cases)."""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.config import Settings
from src.graph.wiki_graph import ABSTAIN_MESSAGE, build_wiki_graph, run_wiki_rag
from src.providers import DeterministicFakeEmbeddings
from src.retrieval.dense_qdrant import QdrantDenseRetriever, build_qdrant_index
from src.retrieval.hybrid import HybridRRFRetriever
from src.retrieval.lexical import ThaiLexicalRetriever


def _setup_retriever(tmp_path: Path) -> HybridRRFRetriever:
    docs = [
        Document(
            page_content="บทความ: คลีโอพัตรา\nคลีโอพัตราที่ 7 มีบิดาคือทอเลมีที่ 12 ออเลติส แห่งราชวงศ์ทอเลมี",
            metadata={
                "chunk_id": "pass_111111111111__c000",
                "passage_id": "pass_111111111111",
                "chunk_index": 0,
                "title": "คลีโอพัตรา",
                "source_url": "https://th.wikipedia.org/wiki/คลีโอพัตรา",
                "article_ids": ["a1"],
                "char_start": 0,
                "char_end": 65,
                "raw_text": "คลีโอพัตราที่ 7 มีบิดาคือทอเลมีที่ 12 ออเลติส แห่งราชวงศ์ทอเลมี",
            },
        ),
        Document(
            page_content="บทความ: กรุงเทพมหานคร\nกรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย ตั้งอยู่ริมแม่น้ำเจ้าพระยา",
            metadata={
                "chunk_id": "pass_222222222222__c000",
                "passage_id": "pass_222222222222",
                "chunk_index": 0,
                "title": "กรุงเทพมหานคร",
                "source_url": "https://th.wikipedia.org/wiki/กรุงเทพมหานคร",
                "article_ids": ["a2"],
                "char_start": 0,
                "char_end": 68,
                "raw_text": "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย ตั้งอยู่ริมแม่น้ำเจ้าพระยา",
            },
        ),
    ]
    embeddings = DeterministicFakeEmbeddings(dim=64)
    lex = ThaiLexicalRetriever.from_documents(docs)
    q_dir = tmp_path / "qdrant"
    build_qdrant_index(docs, embeddings, q_dir, None, "graph_test")
    dense = QdrantDenseRetriever(embeddings, q_dir, None, "graph_test")
    return HybridRRFRetriever(lex, dense, rrf_k=60)


def test_graph_direct_grounded_answer(tmp_path: Path) -> None:
    retriever = _setup_retriever(tmp_path)
    try:
        settings = Settings(llm_mode="mock", embedding_mode="fake")
        resp = run_wiki_rag("บิดาของคลีโอพัตราคือใคร", retriever, settings, mode="hybrid", top_k=2)
        assert not resp.abstained
        assert resp.citations == ["pass_111111111111__c000"]
        assert "ทอเลมีที่ 12 ออเลติส" in resp.answer
        assert resp.rewrite_used is False
    finally:
        retriever.close()


def test_graph_bounded_rewrite_and_abstain(tmp_path: Path) -> None:
    retriever = _setup_retriever(tmp_path)
    try:
        settings = Settings(llm_mode="mock", embedding_mode="fake")
        resp = run_wiki_rag("ผลรางวัลโนเบลสาขาฟิสิกส์ปี 2099 คือใคร", retriever, settings, mode="hybrid", top_k=2)
        assert resp.abstained is True
        assert resp.answer == ABSTAIN_MESSAGE
        assert resp.citations == []
        assert resp.rewrite_used is True
        # Ensure bounded rewrite happens at most once
        rewrite_events = [t for t in resp.trace if t.node == "rewrite_query"]
        assert len(rewrite_events) == 1
    finally:
        retriever.close()


class _HallucinatingCitationLLM:
    """Fake LLM that passes assessment but hallucinates an invalid chunk_id during synthesis."""

    def with_structured_output(self, schema_cls):  # noqa: D401
        raise RuntimeError("force fallback")

    def invoke(self, messages):
        sys_txt = messages[0].content
        if "ผู้ตรวจสอบหลักฐาน" in sys_txt:
            return AIMessage(
                content='{"sufficient": true, "confidence": "high", "reason": "ok", "relevant_chunk_ids": ["pass_111111111111__c000"]}'
            )
        return AIMessage(
            content='{"answer": "คำตอบหลอก [pass_deadbeef0000__c999]", "cited_chunk_ids": ["pass_deadbeef0000__c999"], "abstained": false}'
        )


def test_graph_abstains_on_hallucinated_citation(tmp_path: Path) -> None:
    retriever = _setup_retriever(tmp_path)
    try:
        settings = Settings(llm_mode="mock", embedding_mode="fake")
        graph = build_wiki_graph(retriever, settings, llm_override=_HallucinatingCitationLLM())
        resp = run_wiki_rag("บิดาของคลีโอพัตรา", retriever, settings, compiled_graph=graph)
        assert resp.abstained is True
        assert resp.citations == []
        assert "invalid_chunk_ids" in (resp.abstain_reason or "")
    finally:
        retriever.close()
