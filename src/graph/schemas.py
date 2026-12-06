"""Pydantic v2 schemas for Thai Wikipedia LangGraph workflow and API responses."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.retrieval.types import RetrievedChunk


class EvidenceAssessment(BaseModel):
    """Structured grader judgment on whether retrieved chunks suffice to answer."""

    sufficient: bool
    confidence: Literal["high", "medium", "low"] = "low"
    reason: str = ""
    relevant_chunk_ids: list[str] = Field(default_factory=list)


class QueryRewrite(BaseModel):
    """Bounded query reformulation for Thai Wikipedia search."""

    rewritten_query: str
    rationale: str = ""


class CitedAnswer(BaseModel):
    """Grounded Thai answer with explicit chunk citations."""

    answer: str = ""
    cited_chunk_ids: list[str] = Field(default_factory=list)
    abstained: bool = False
    abstain_reason: str | None = None


class TraceEvent(BaseModel):
    """Single node execution trace item."""

    node: str
    detail: str
    latency_ms: float


class RAGResponse(BaseModel):
    """Full end-to-end LangGraph RAG response."""

    query: str
    effective_query: str
    mode: Literal["hybrid", "dense", "lexical"]
    answer: str
    abstained: bool
    abstain_reason: str | None = None
    citations: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    first_pass_chunks: list[RetrievedChunk] = Field(default_factory=list)
    rewrite_used: bool = False
    rewritten_query: str | None = None
    trace: list[TraceEvent] = Field(default_factory=list)
    latency_ms: float = 0.0


class ModeCompareResult(BaseModel):
    """Single-mode result inside 3-way compare response."""

    chunks: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float = 0.0


class CompareResponse(BaseModel):
    """3-way side-by-side retrieval comparison response."""

    query: str
    top_k: int
    lexical: ModeCompareResult
    dense: ModeCompareResult
    hybrid: ModeCompareResult
