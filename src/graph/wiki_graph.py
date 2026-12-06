"""Wikipedia-specific LangGraph workflow: retrieve -> assess -> rewrite (max 1x) -> synthesize -> verify/abstain."""
from __future__ import annotations

import json
import re
import time
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from src.config import Settings
from src.graph.schemas import (
    CitedAnswer,
    EvidenceAssessment,
    QueryRewrite,
    RAGResponse,
    TraceEvent,
)
from src.providers import get_chat_model
from src.retrieval.hybrid import HybridRRFRetriever
from src.retrieval.lexical import tokenize_thai
from src.retrieval.types import RetrievedChunk

ABSTAIN_MESSAGE = (
    "ไม่พบข้อมูลที่เพียงพอในชุดบทความวิกิพีเดียภาษาไทยที่จัดทำดัชนีไว้ "
    "เพื่อตอบคำถามนี้อย่างมั่นใจ กรุณาตรวจสอบย่อหน้าที่ใกล้เคียงด้านล่างหรือปรับคำค้นหา"
)

_CHUNK_ID_RE = re.compile(r"pass_[a-f0-9]+__c\d{3}")


class WikiGraphState(TypedDict, total=False):
    query: str
    effective_query: str
    mode: Literal["hybrid", "dense", "lexical"]
    top_k: int
    rewrite_count: int
    first_pass_chunks: list[RetrievedChunk]
    retrieved_chunks: list[RetrievedChunk]
    assessment: EvidenceAssessment
    answer: str
    cited_chunk_ids: list[str]
    abstained: bool
    abstain_reason: str | None
    trace: list[TraceEvent]


def _extract_json_block(text: str) -> dict[str, Any] | None:
    """Extract first JSON object from LLM text output (handles markdown fences)."""
    if not text:
        return None
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _invoke_structured(
    llm: Any,
    schema_cls: type[BaseModel],
    system_prompt: str,
    user_prompt: str,
) -> tuple[BaseModel | None, str]:
    """Invoke ChatOllama with structured output first, then JSON-text fallback."""
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    try:
        structured = llm.with_structured_output(schema_cls)
        result = structured.invoke(messages)
        if isinstance(result, schema_cls):
            return result, "structured"
    except Exception:
        pass

    try:
        raw_msg = llm.invoke(messages)
        raw_text = getattr(raw_msg, "content", str(raw_msg))
        data = _extract_json_block(raw_text)
        if data is not None:
            return schema_cls.model_validate(data), "json_fallback"
        return None, f"unparsed:{raw_text[:120]}"
    except Exception as exc:
        return None, f"error:{exc}"


def _lexical_overlap_ratio(query: str, chunks: list[RetrievedChunk]) -> float:
    q_toks = {t for t in tokenize_thai(query) if len(t) >= 2}
    if not q_toks or not chunks:
        return 0.0
    corpus_toks: set[str] = set()
    for c in chunks:
        corpus_toks.update(tokenize_thai(f"{c.title} {c.text}"))
    return len(q_toks & corpus_toks) / len(q_toks)


def _format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    for c in chunks:
        parts.append(
            f"[{c.chunk_id}] บทความ: {c.title}\n"
            f"เนื้อหา: {c.text}"
        )
    return "\n\n---\n\n".join(parts)


def build_wiki_graph(
    retriever: HybridRRFRetriever,
    settings: Settings,
    llm_override: Any | None = None,
) -> Any:
    """Compile the Thai Wikipedia LangGraph workflow."""
    llm = llm_override if llm_override is not None else get_chat_model(settings)

    def retrieve_node(state: WikiGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query_str = state["effective_query"]
        mode = state.get("mode", "hybrid")
        top_k = int(state.get("top_k", settings.default_top_k))
        rewrite_count = int(state.get("rewrite_count", 0))

        chunks = retriever.search(query_str, mode=mode, k=top_k)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace", []))
        trace.append(
            TraceEvent(
                node="retrieve",
                detail=f"pass={rewrite_count + 1}, mode={mode}, hits={len(chunks)}, top={chunks[0].chunk_id if chunks else 'none'}",
                latency_ms=ms,
            )
        )
        out: dict[str, Any] = {
            "retrieved_chunks": chunks,
            "trace": trace,
        }
        if rewrite_count == 0:
            out["first_pass_chunks"] = list(chunks)
        return out

    def assess_evidence_node(state: WikiGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query_str = state["query"]
        chunks = state.get("retrieved_chunks", [])
        overlap = _lexical_overlap_ratio(query_str, chunks)
        top_dense = max((c.dense_score or (c.score if c.method == "dense" else 0.0)) for c in chunks) if chunks else 0.0

        # Fast deterministic floor check before calling LLM
        if not chunks:
            assessment = EvidenceAssessment(
                sufficient=False,
                confidence="low",
                reason="ไม่พบย่อหน้าที่เกี่ยวข้องจากการค้นหา",
                relevant_chunk_ids=[],
            )
            gate_kind = "empty_floor"
        elif overlap == 0.0 and top_dense < 0.38:
            assessment = EvidenceAssessment(
                sufficient=False,
                confidence="low",
                reason=f"คะแนนความคล้ายและคำสำคัญต่ำเกินไป (overlap=0, dense={top_dense:.3f})",
                relevant_chunk_ids=[],
            )
            gate_kind = "low_score_floor"
        elif llm is None:
            # Deterministic mock mode for tests
            sufficient = overlap >= 0.35 or top_dense >= 0.45
            assessment = EvidenceAssessment(
                sufficient=sufficient,
                confidence="high" if sufficient else "low",
                reason=f"mock_gate(overlap={overlap:.2f}, dense={top_dense:.2f})",
                relevant_chunk_ids=[chunks[0].chunk_id] if sufficient else [],
            )
            gate_kind = "mock"
        else:
            system_prompt = (
                "คุณเป็นผู้ตรวจสอบหลักฐานจากวิกิพีเดียภาษาไทย\n"
                "กติกาการตัดสิน:\n"
                "1. ตั้ง sufficient=true หากมีอย่างน้อย 1 ย่อหน้าที่มีข้อเท็จจริงที่ใช้ตอบคำถามได้ (แม้ใช้ถ้อยคำต่างจากคำถามเล็กน้อย หรือชื่อหัวข้อหลักถูกระบุไว้ในชื่อบทความของย่อหน้านั้น)\n"
                "2. ตั้ง sufficient=false เฉพาะเมื่อย่อหน้าเป็นคนละเรื่อง/คนละหัวข้อ หรือไม่มีข้อมูลเฉพาะที่ถามจริง (เช่น ปีที่อยู่นอกคลัง หรือคุณสมบัติที่ไม่ได้กล่าวถึงเลย)\n"
                "ตอบกลับเป็น JSON ตามสคีมาเท่านั้น: "
                '{"sufficient": bool, "confidence": "high"|"medium"|"low", "reason": str, "relevant_chunk_ids": [str]}'
            )
            user_prompt = (
                f"คำถาม: {query_str}\n\n"
                f"ย่อหน้าหลักฐาน:\n{_format_chunks_for_prompt(chunks)}"
            )
            parsed, how = _invoke_structured(llm, EvidenceAssessment, system_prompt, user_prompt)
            if isinstance(parsed, EvidenceAssessment):
                valid_ids = {c.chunk_id for c in chunks}
                parsed.relevant_chunk_ids = [cid for cid in parsed.relevant_chunk_ids if cid in valid_ids]
                assessment = parsed
                gate_kind = f"llm_{how}"
            else:
                # Safe fallback: rely on lexical/dense signal rather than crashing
                sufficient = overlap >= 0.40 or top_dense >= 0.50
                assessment = EvidenceAssessment(
                    sufficient=sufficient,
                    confidence="medium" if sufficient else "low",
                    reason=f"grader_fallback({how})",
                    relevant_chunk_ids=[chunks[0].chunk_id] if sufficient else [],
                )
                gate_kind = "llm_fallback"

        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace", []))
        trace.append(
            TraceEvent(
                node="assess_evidence",
                detail=f"sufficient={assessment.sufficient}, via={gate_kind}, overlap={overlap:.2f}",
                latency_ms=ms,
            )
        )
        return {"assessment": assessment, "trace": trace}

    def route_after_assess(state: WikiGraphState) -> Literal["synthesize", "rewrite", "abstain"]:
        assessment = state["assessment"]
        rewrite_count = int(state.get("rewrite_count", 0))
        if assessment.sufficient:
            return "synthesize"
        if rewrite_count < 1:
            return "rewrite"
        return "abstain"

    def rewrite_query_node(state: WikiGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        orig_query = state["query"]
        rewrite_count = int(state.get("rewrite_count", 0)) + 1

        if llm is None:
            # Mock rewrite strips question marks/filler
            rewritten = re.sub(r"[?？]|คืออะไร|เป็นใคร|ที่ไหน|เมื่อไร", "", orig_query).strip() or orig_query
            via = "mock"
        else:
            system_prompt = (
                "คุณเป็นผู้ช่วยปรับคำค้นสำหรับวิกิพีเดียภาษาไทย "
                "ให้ปรับคำถามเป็นคำค้นที่กระชับ คงชื่อบุคคล สถานที่ และคำสำคัญครบถ้วน ตัดคำฟุ่มเฟือยออก "
                'ตอบเป็น JSON เท่านั้น: {"rewritten_query": str, "rationale": str}'
            )
            user_prompt = f"คำถามเดิม: {orig_query}"
            parsed, how = _invoke_structured(llm, QueryRewrite, system_prompt, user_prompt)
            if isinstance(parsed, QueryRewrite) and parsed.rewritten_query.strip():
                rewritten = parsed.rewritten_query.strip()
                via = f"llm_{how}"
            else:
                rewritten = re.sub(r"[?？]", "", orig_query).strip() or orig_query
                via = "fallback"

        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace", []))
        trace.append(
            TraceEvent(
                node="rewrite_query",
                detail=f"attempt={rewrite_count}, via={via}, new_query={rewritten}",
                latency_ms=ms,
            )
        )
        return {
            "effective_query": rewritten,
            "rewrite_count": rewrite_count,
            "trace": trace,
        }

    def synthesize_node(state: WikiGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query_str = state["query"]
        chunks = state.get("retrieved_chunks", [])

        if llm is None:
            top = chunks[0]
            snippet = top.text[:220].strip()
            cited = CitedAnswer(
                answer=f"จากบทความ '{top.title}': {snippet} [{top.chunk_id}]",
                cited_chunk_ids=[top.chunk_id],
                abstained=False,
            )
            via = "mock"
        else:
            system_prompt = (
                "คุณเป็นผู้ช่วยตอบคำถามจากวิกิพีเดียภาษาไทยอย่างตรงไปตรงมาและกระชับ\n"
                "กติกาเคร่งครัด:\n"
                "1. ใช้ข้อมูลจากย่อหน้าหลักฐานที่ให้มาเท่านั้น ห้ามเดาหรือเติมข้อเท็จจริงจากความจำ\n"
                "2. อ้างอิงรหัส [chunk_id] ที่ใช้ตอบใน cited_chunk_ids และในข้อความคำตอบ\n"
                "3. หากย่อหน้าไม่มีคำตอบของคำถาม ให้ตั้ง abstained=true\n"
                'ตอบเป็น JSON เท่านั้น: {"answer": str, "cited_chunk_ids": [str], "abstained": bool, "abstain_reason": str|null}'
            )
            user_prompt = (
                f"คำถาม: {query_str}\n\n"
                f"ย่อหน้าหลักฐาน:\n{_format_chunks_for_prompt(chunks)}"
            )
            parsed, how = _invoke_structured(llm, CitedAnswer, system_prompt, user_prompt)
            if isinstance(parsed, CitedAnswer):
                # Recover chunk IDs mentioned inline if list was omitted
                if not parsed.cited_chunk_ids and parsed.answer:
                    parsed.cited_chunk_ids = _CHUNK_ID_RE.findall(parsed.answer)
                cited = parsed
                via = f"llm_{how}"
            else:
                cited = CitedAnswer(
                    answer="",
                    cited_chunk_ids=[],
                    abstained=True,
                    abstain_reason=f"synthesis_parse_failed({how})",
                )
                via = "parse_failed"

        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace", []))
        trace.append(
            TraceEvent(
                node="synthesize_with_citations",
                detail=f"via={via}, abstained={cited.abstained}, cited={cited.cited_chunk_ids}",
                latency_ms=ms,
            )
        )
        return {
            "answer": cited.answer,
            "cited_chunk_ids": cited.cited_chunk_ids,
            "abstained": cited.abstained,
            "abstain_reason": cited.abstain_reason,
            "trace": trace,
        }

    def verify_citations_node(state: WikiGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = state.get("retrieved_chunks", [])
        valid_ids = {c.chunk_id for c in chunks}
        abstained = bool(state.get("abstained", False))
        answer = (state.get("answer") or "").strip()
        cited_ids = list(dict.fromkeys(state.get("cited_chunk_ids", [])))

        reason: str | None = state.get("abstain_reason")
        if abstained:
            passed = False
            reason = reason or "model_abstained"
        elif not answer:
            passed = False
            reason = "empty_answer"
        elif not cited_ids:
            passed = False
            reason = "missing_citations"
        elif any(cid not in valid_ids for cid in cited_ids):
            bad = [cid for cid in cited_ids if cid not in valid_ids]
            passed = False
            reason = f"invalid_chunk_ids:{bad}"
        else:
            passed = True

        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace", []))
        trace.append(
            TraceEvent(
                node="verify_citations",
                detail=f"passed={passed}, reason={reason or 'ok'}",
                latency_ms=ms,
            )
        )
        return {
            "abstained": not passed,
            "abstain_reason": None if passed else reason,
            "cited_chunk_ids": cited_ids if passed else [],
            "trace": trace,
        }

    def route_after_verify(state: WikiGraphState) -> Literal["done", "abstain"]:
        return "abstain" if state.get("abstained", False) else "done"

    def abstain_node(state: WikiGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        reason = state.get("abstain_reason") or getattr(state.get("assessment"), "reason", None) or "insufficient_evidence"
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace", []))
        trace.append(
            TraceEvent(
                node="abstain",
                detail=f"reason={reason}",
                latency_ms=ms,
            )
        )
        return {
            "answer": ABSTAIN_MESSAGE,
            "cited_chunk_ids": [],
            "abstained": True,
            "abstain_reason": reason,
            "trace": trace,
        }

    graph = StateGraph(WikiGraphState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("assess_evidence", assess_evidence_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("synthesize_with_citations", synthesize_node)
    graph.add_node("verify_citations", verify_citations_node)
    graph.add_node("abstain", abstain_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "assess_evidence")
    graph.add_conditional_edges(
        "assess_evidence",
        route_after_assess,
        {
            "synthesize": "synthesize_with_citations",
            "rewrite": "rewrite_query",
            "abstain": "abstain",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("synthesize_with_citations", "verify_citations")
    graph.add_conditional_edges(
        "verify_citations",
        route_after_verify,
        {
            "done": END,
            "abstain": "abstain",
        },
    )
    graph.add_edge("abstain", END)

    return graph.compile()


def run_wiki_rag(
    query: str,
    retriever: HybridRRFRetriever,
    settings: Settings,
    mode: Literal["hybrid", "dense", "lexical"] = "hybrid",
    top_k: int | None = None,
    compiled_graph: Any | None = None,
) -> RAGResponse:
    """Execute Thai Wikipedia LangGraph RAG for a single query."""
    t0 = time.perf_counter()
    graph = compiled_graph or build_wiki_graph(retriever, settings)
    k = top_k if top_k is not None else settings.default_top_k
    final_state: WikiGraphState = graph.invoke(
        {
            "query": query,
            "effective_query": query,
            "mode": mode,
            "top_k": k,
            "rewrite_count": 0,
            "trace": [],
        }
    )
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rewrite_used = int(final_state.get("rewrite_count", 0)) > 0
    return RAGResponse(
        query=query,
        effective_query=final_state.get("effective_query", query),
        mode=mode,
        answer=final_state.get("answer", ""),
        abstained=bool(final_state.get("abstained", False)),
        abstain_reason=final_state.get("abstain_reason"),
        citations=final_state.get("cited_chunk_ids", []),
        retrieved_chunks=final_state.get("retrieved_chunks", []),
        first_pass_chunks=final_state.get("first_pass_chunks", []),
        rewrite_used=rewrite_used,
        rewritten_query=final_state.get("effective_query") if rewrite_used else None,
        trace=final_state.get("trace", []),
        latency_ms=total_ms,
    )
