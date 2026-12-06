"""Central configuration for Thai Wikipedia RAG."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with safe defaults."""

    project_root: Path = PROJECT_ROOT
    data_zip_path: Path = PROJECT_ROOT / "data" / "iapp-wiki-qa" / "data.zip"
    expected_zip_md5: str = "6d2aba3470300ae8ea9bf78f75248a65"

    qdrant_path: Path = PROJECT_ROOT / "data" / "qdrant"
    qdrant_url: str | None = None
    qdrant_collection: str = "thai_wiki_iapp_v1"

    lexical_index_path: Path = PROJECT_ROOT / "data" / "index" / "lexical_bm25.json"
    index_meta_path: Path = PROJECT_ROOT / "data" / "index" / "index_meta.json"

    ollama_base_url: str = "http://127.0.0.1:11434"
    embedding_model: str = "bge-m3"
    embedding_mode: str = "ollama"  # "ollama" | "fake"
    llm_model: str = "typhoon25-4b-chatml"
    llm_mode: str = "ollama"  # "ollama" | "mock"

    chunk_size: int = 800
    chunk_overlap: int = 160
    default_top_k: int = 3
    rrf_k: int = 60

    @classmethod
    def from_env(cls) -> "Settings":
        """Build Settings from current environment variables."""
        qdrant_url_raw = os.getenv("QDRANT_URL", "").strip()
        return cls(
            data_zip_path=_resolve_path(
                os.getenv("DATA_ZIP_PATH", "data/iapp-wiki-qa/data.zip")
            ),
            expected_zip_md5=os.getenv(
                "EXPECTED_ZIP_MD5", "6d2aba3470300ae8ea9bf78f75248a65"
            ).strip(),
            qdrant_path=_resolve_path(os.getenv("QDRANT_PATH", "data/qdrant")),
            qdrant_url=qdrant_url_raw or None,
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "thai_wiki_iapp_v1").strip(),
            lexical_index_path=_resolve_path(
                os.getenv("LEXICAL_INDEX_PATH", "data/index/lexical_bm25.json")
            ),
            index_meta_path=_resolve_path(
                os.getenv("INDEX_META_PATH", "data/index/index_meta.json")
            ),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "bge-m3").strip(),
            embedding_mode=os.getenv("EMBEDDING_MODE", "ollama").strip().lower(),
            llm_model=os.getenv("LLM_MODEL", "typhoon25-4b-chatml").strip(),
            llm_mode=os.getenv("LLM_MODE", "ollama").strip().lower(),
            chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "160")),
            default_top_k=int(os.getenv("DEFAULT_TOP_K", "3")),
            rrf_k=int(os.getenv("RRF_K", "60")),
        )
