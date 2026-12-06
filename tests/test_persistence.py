"""Subprocess restart-persistence test for Lexical + Qdrant disk indexes."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_subprocess_restart_persistence(tmp_path: Path) -> None:
    qdrant_dir = tmp_path / "qdrant"
    lex_path = tmp_path / "lexical.json"

    # Subprocess A: build persisted indexes and exit
    script_a = f"""
import sys
sys.path.insert(0, r"{PROJECT_ROOT}")
from langchain_core.documents import Document
from src.providers import DeterministicFakeEmbeddings
from src.retrieval.dense_qdrant import build_qdrant_index
from src.retrieval.lexical import ThaiLexicalRetriever

docs = [
    Document(
        page_content="บทความ: คลีโอพัตรา\\nบิดาของคลีโอพัตราคือทอเลมีที่ 12 ออเลติส",
        metadata={{
            "chunk_id": "pass_cleo__c000",
            "passage_id": "pass_cleo",
            "chunk_index": 0,
            "title": "คลีโอพัตรา",
            "source_url": "https://th.wikipedia.org/wiki/%E0%B8%84%E0%B8%A5%E0%B8%B5%E0%B9%82%E0%B8%AD%E0%B8%9E%E0%B8%B1%E0%B8%95%E0%B8%A3%E0%B8%B2",
            "article_ids": ["a1"],
            "char_start": 0,
            "char_end": 46,
            "raw_text": "บิดาของคลีโอพัตราคือทอเลมีที่ 12 ออเลติส",
        }},
    ),
    Document(
        page_content="บทความ: เชียงใหม่\\nจังหวัดเชียงใหม่ตั้งอยู่ทางภาคเหนือของประเทศไทย",
        metadata={{
            "chunk_id": "pass_cnx__c000",
            "passage_id": "pass_cnx",
            "chunk_index": 0,
            "title": "เชียงใหม่",
            "source_url": "https://th.wikipedia.org/wiki/%E0%B9%80%E0%B8%8A%E0%B8%B5%E0%B8%A2%E0%B8%87%E0%B9%83%E0%B8%AB%E0%B8%A1%E0%B9%88",
            "article_ids": ["a2"],
            "char_start": 0,
            "char_end": 48,
            "raw_text": "จังหวัดเชียงใหม่ตั้งอยู่ทางภาคเหนือของประเทศไทย",
        }},
    ),
]
lex = ThaiLexicalRetriever.from_documents(docs)
from pathlib import Path
lex_p = Path(r"{lex_path}")
lex.save(lex_p)
cnt = build_qdrant_index(docs, DeterministicFakeEmbeddings(dim=64), Path(r"{qdrant_dir}"), None, "persist_test")
assert cnt == 2
"""
    res_a = subprocess.run([sys.executable, "-c", script_a], capture_output=True, text=True, check=True)
    assert res_a.returncode == 0

    # Subprocess B: fresh process loads persisted indexes ONLY (no build) and queries
    script_b = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, r"{PROJECT_ROOT}")
from src.providers import DeterministicFakeEmbeddings
from src.retrieval.dense_qdrant import QdrantDenseRetriever
from src.retrieval.hybrid import HybridRRFRetriever
from src.retrieval.lexical import ThaiLexicalRetriever

lex = ThaiLexicalRetriever.load(Path(r"{lex_path}"))
with QdrantDenseRetriever(DeterministicFakeEmbeddings(dim=64), Path(r"{qdrant_dir}"), None, "persist_test") as dense:
    assert dense.collection_points_count() == 2
    hybrid = HybridRRFRetriever(lex, dense, rrf_k=60)
    hits = hybrid.search("บิดาของคลีโอพัตรา", mode="hybrid", k=1)
    print(json.dumps([h.model_dump() for h in hits], ensure_ascii=False))
"""
    res_b = subprocess.run([sys.executable, "-c", script_b], capture_output=True, text=True, check=True)
    hits = json.loads(res_b.stdout.strip())
    assert len(hits) == 1
    assert hits[0]["title"] == "คลีโอพัตรา"
    assert "ทอเลมีที่ 12 ออเลติส" in hits[0]["text"]
    assert hits[0]["source_url"].startswith("https://th.wikipedia.org/wiki/")
