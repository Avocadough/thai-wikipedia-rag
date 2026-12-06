"""Persistent Qdrant dense retriever using LangChain QdrantVectorStore."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.retrieval.types import RetrievedChunk


def create_qdrant_client(
    qdrant_path: Path | None = None,
    qdrant_url: str | None = None,
) -> QdrantClient:
    """Create a QdrantClient for either remote/Docker URL or local persistent disk."""
    if qdrant_url:
        return QdrantClient(url=qdrant_url)
    if qdrant_path is None:
        raise ValueError("Either qdrant_path or qdrant_url must be provided.")
    Path(qdrant_path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(qdrant_path))


def chunk_uuid(chunk_id: str) -> str:
    """Deterministic UUIDv5 point ID for a chunk_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def build_qdrant_index(
    documents: list[Document],
    embeddings: Embeddings,
    qdrant_path: Path | None,
    qdrant_url: str | None,
    collection_name: str,
    batch_size: int = 64,
) -> int:
    """Create/recreate Qdrant collection and upsert all document chunks with embeddings."""
    if not documents:
        raise ValueError("Cannot build Qdrant index from empty documents list.")

    probe_vec = embeddings.embed_query("ทดสอบ")
    vector_size = len(probe_vec)

    client = create_qdrant_client(qdrant_path=qdrant_path, qdrant_url=qdrant_url)
    try:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

        total = len(documents)
        for start in range(0, total, batch_size):
            batch_docs = documents[start : start + batch_size]
            texts = [d.page_content for d in batch_docs]
            vectors = embeddings.embed_documents(texts)
            points = [
                PointStruct(
                    id=chunk_uuid(doc.metadata["chunk_id"]),
                    vector=vec,
                    payload={
                        "page_content": doc.page_content,
                        "metadata": doc.metadata,
                    },
                )
                for doc, vec in zip(batch_docs, vectors)
            ]
            client.upsert(collection_name=collection_name, points=points, wait=True)

        info = client.get_collection(collection_name)
        return int(info.points_count or 0)
    finally:
        client.close()


class QdrantDenseRetriever:
    """Load an existing Qdrant collection from disk/server without re-indexing."""

    def __init__(
        self,
        embeddings: Embeddings,
        qdrant_path: Path | None,
        qdrant_url: str | None,
        collection_name: str,
    ) -> None:
        self.client = create_qdrant_client(qdrant_path=qdrant_path, qdrant_url=qdrant_url)
        if not self.client.collection_exists(collection_name):
            self.client.close()
            raise FileNotFoundError(
                f"Qdrant collection '{collection_name}' does not exist. Run build_index.py first."
            )
        self.collection_name = collection_name
        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=collection_name,
            embedding=embeddings,
        )

    def collection_points_count(self) -> int:
        info = self.client.get_collection(self.collection_name)
        return int(info.points_count or 0)

    def search(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        if k <= 0:
            return []
        pairs: list[tuple[Document, float]] = (
            self.vector_store.similarity_search_with_score(query, k=k)
        )
        results: list[RetrievedChunk] = []
        for rank_idx, (doc, score) in enumerate(pairs, start=1):
            m: dict[str, Any] = doc.metadata
            results.append(
                RetrievedChunk(
                    chunk_id=m["chunk_id"],
                    passage_id=m["passage_id"],
                    title=m["title"],
                    source_url=m["source_url"],
                    char_start=int(m["char_start"]),
                    char_end=int(m["char_end"]),
                    text=m.get("raw_text", doc.page_content),
                    score=round(float(score), 6),
                    rank=rank_idx,
                    method="dense",
                    dense_rank=rank_idx,
                    dense_score=round(float(score), 6),
                )
            )
        return results

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "QdrantDenseRetriever":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
