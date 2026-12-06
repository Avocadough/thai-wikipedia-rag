"""FastAPI server for Thai Wikipedia RAG (Search, LangGraph RAG, and 3-Way Compare)."""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import Settings
from src.graph.schemas import CompareResponse, ModeCompareResult, RAGResponse
from src.graph.wiki_graph import build_wiki_graph, run_wiki_rag
from src.providers import get_embeddings
from src.retrieval.dense_qdrant import QdrantDenseRetriever
from src.retrieval.hybrid import HybridRRFRetriever
from src.retrieval.lexical import ThaiLexicalRetriever
from src.retrieval.types import RetrievedChunk

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    mode: Literal["hybrid", "dense", "lexical"] = "hybrid"
    top_k: int = Field(default=3, ge=1, le=10)


class SearchResponse(BaseModel):
    query: str
    mode: Literal["hybrid", "dense", "lexical"]
    chunks: list[RetrievedChunk]
    latency_ms: float


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not cfg.lexical_index_path.exists():
            raise RuntimeError(
                f"Lexical index missing at {cfg.lexical_index_path}. Run scripts/build_index.py first."
            )
        lexical = ThaiLexicalRetriever.load(cfg.lexical_index_path)
        embeddings = get_embeddings(cfg)
        dense = QdrantDenseRetriever(
            embeddings=embeddings,
            qdrant_path=cfg.qdrant_path,
            qdrant_url=cfg.qdrant_url,
            collection_name=cfg.qdrant_collection,
        )
        retriever = HybridRRFRetriever(lexical=lexical, dense=dense, rrf_k=cfg.rrf_k)
        graph = build_wiki_graph(retriever, cfg)

        meta = {}
        if cfg.index_meta_path.exists():
            meta = json.loads(cfg.index_meta_path.read_text(encoding="utf-8"))

        app.state.settings = cfg
        app.state.retriever = retriever
        app.state.graph = graph
        app.state.index_meta = meta
        try:
            yield
        finally:
            retriever.close()

    app = FastAPI(
        title="Thai Wikipedia RAG",
        description="Search & Grounded QA over Thai Wikipedia (iApp QA 1,904-passage corpus)",
        version="1.0.0",
        lifespan=lifespan,
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict:
        retriever: HybridRRFRetriever = app.state.retriever
        meta: dict = app.state.index_meta
        return {
            "status": "ok",
            "collection": cfg.qdrant_collection,
            "total_passages": meta.get("total_passages", 0),
            "total_chunks": meta.get("total_chunks", len(retriever.lexical.docs_meta)),
            "qdrant_points": retriever.dense.collection_points_count(),
            "embedding_model": cfg.embedding_model,
            "embedding_mode": cfg.embedding_mode,
            "llm_model": cfg.llm_model,
            "llm_mode": cfg.llm_mode,
        }

    @app.post("/api/search", response_model=SearchResponse)
    def search_endpoint(req: SearchRequest) -> SearchResponse:
        q = req.query.strip()
        if not q:
            raise HTTPException(status_code=400, detail="Query must not be empty.")
        retriever: HybridRRFRetriever = app.state.retriever
        t0 = time.perf_counter()
        chunks = retriever.search(q, mode=req.mode, k=req.top_k)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SearchResponse(query=q, mode=req.mode, chunks=chunks, latency_ms=ms)

    @app.post("/api/ask", response_model=RAGResponse)
    def ask_endpoint(req: SearchRequest) -> RAGResponse:
        q = req.query.strip()
        if not q:
            raise HTTPException(status_code=400, detail="Query must not be empty.")
        retriever: HybridRRFRetriever = app.state.retriever
        return run_wiki_rag(
            query=q,
            retriever=retriever,
            settings=cfg,
            mode=req.mode,
            top_k=req.top_k,
            compiled_graph=app.state.graph,
        )

    @app.post("/api/compare", response_model=CompareResponse)
    def compare_endpoint(req: CompareRequest) -> CompareResponse:
        q = req.query.strip()
        if not q:
            raise HTTPException(status_code=400, detail="Query must not be empty.")
        retriever: HybridRRFRetriever = app.state.retriever
        comp = retriever.compare(q, k=req.top_k)
        return CompareResponse(
            query=q,
            top_k=req.top_k,
            lexical=ModeCompareResult(**comp["lexical"]),
            dense=ModeCompareResult(**comp["dense"]),
            hybrid=ModeCompareResult(**comp["hybrid"]),
        )

    return app


app = create_app()
