"""Shared retrieval result schema."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """Unified chunk representation across lexical, dense, and hybrid retrievers."""

    chunk_id: str
    passage_id: str
    title: str
    source_url: str
    char_start: int
    char_end: int
    text: str = Field(description="Raw passage slice text (without title prefix) for display and span verification.")
    score: float
    rank: int
    method: Literal["lexical", "dense", "hybrid"]
    lexical_rank: int | None = None
    dense_rank: int | None = None
    lexical_score: float | None = None
    dense_score: float | None = None
