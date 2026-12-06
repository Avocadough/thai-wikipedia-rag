# Thai Wikipedia RAG

[![CI](https://github.com/Avocadough/thai-wikipedia-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Avocadough/thai-wikipedia-rag/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![VectorDB: Qdrant](https://img.shields.io/badge/VectorDB-Qdrant-DC244C)
![Workflow: LangGraph](https://img.shields.io/badge/Workflow-LangGraph-1C3C3C)

บริการค้นหาและถาม-ตอบวิกิพีเดียภาษาไทยที่แสดงย่อหน้าหลักฐานและลิงก์แหล่งที่มา (`th.wikipedia.org`) พัฒนาด้วย **LangChain + LangGraph + Qdrant VectorDB + Thai BM25 (`pythainlp`) + Local Ollama (`bge-m3` / `typhoon25-4b-chatml` / `typhoon2.1-gemma3-12b`)**

---

## สถาปัตยกรรม (Architecture)

```mermaid
flowchart TD
    Z["iApp Thai Wikipedia QA (1,904 unique passages)"] --> C["LangChain Chunking (800 / 160) + Title Prefix"]
    C --> Q[("Qdrant Persistent VectorDB (bge-m3 1024-d)")]
    C --> B[("Persisted Thai Lexical BM25 (pythainlp newmm + 3-gram)")]

    U["User Query (CLI / Web UI / FastAPI)"] --> R["1. retrieve (Lexical | Dense | Hybrid RRF)"]
    Q --> R
    B --> R
    R --> G["2. assess_evidence (Hybrid Gate: Floor + Structured LLM)"]
    G -->|"Weak & rewrite < 1"| RW["3. rewrite_query (Bounded 1x)"]
    RW --> R
    G -->|"Weak & rewrite >= 1"| AB["4b. abstain"]
    G -->|"Sufficient"| SY["4a. synthesize_with_citations"]
    SY --> V["5. verify_citations (Deterministic)"]
    V -->|"Invalid"| AB
    V -->|"Valid"| OUT["Grounded Thai Answer + Passages + Wikipedia URL"]
```

### จุดเด่นทางวิศวกรรม
- **Persistent Local VectorDB & Lexical Index:** สร้างดัชนีครั้งเดียวลงดิสก์ (`data/qdrant/` และ `data/index/lexical_bm25.json`) ปิดแล้วเปิดโปรแกรมใหม่ค้นต่อได้ทันทีโดยไม่ต้อง re-index พร้อมสลับใช้ `QDRANT_URL` สำหรับ Qdrant Server / Docker ได้
- **3-Way Hybrid Retrieval (RRF):** รวมอันดับระหว่าง Lexical BM25 (`pythainlp` `newmm` + Thai char 3-gram) และ Qdrant Dense (`bge-m3` 1024-d) ด้วย Reciprocal Rank Fusion (`k=60`) บนข้อความที่มี title prefix เหมือนกัน (`บทความ: {title}\n{raw_text}`) โดยแยก `raw_text` และ `char_start`/`char_end` สำหรับตรวจ span
- **Wikipedia-Specific LangGraph Workflow:** Hybrid Evidence Gate → Bounded Query Rewrite (สูงสุด 1 ครั้ง) → Grounded Synthesis → Deterministic Citation Verifier & Safe Abstention
- **FastAPI + Web UI (Search & RAG + 3-Way Compare Mode):** มีหน้าเว็บพร้อมใช้งานทันที คลิก citation เพื่อไฮไลต์ย่อหน้าหลักฐาน ดู LangGraph Trace และเปรียบเทียบผล Top-3 ของ Lexical vs Qdrant Dense vs Hybrid RRF ข้างกันสดๆ

---

## โครงสร้างโปรเจกต์ (Repository Structure)

```text
thai-wikipedia-rag/
├── .github/workflows/ci.yml       # GitHub Actions pytest CI (Python 3.12)
├── data/eval/
│   ├── eval_manifest.json         # Frozen split counts, test IDs, SHA-256 manifest
│   └── unanswerable_probes.json   # 25 verified out-of-corpus unanswerable probes
├── docs/screenshots/              # Verified Web UI screenshots
├── research/
│   ├── EVAL_REPORT.md             # Full retrieval & LangGraph evaluation report
│   └── results/                   # Raw JSON benchmark outputs (valid, test, 4B vs 12B)
├── scripts/
│   ├── download_dataset.py        # Download & MD5-verify iApp data.zip from Zenodo
│   ├── build_index.py             # Build persisted Lexical BM25 + Qdrant bge-m3 index
│   ├── query_cli.py               # CLI search & RAG over persisted index
│   ├── prepare_eval_manifest.py   # Freeze test manifest & unanswerable probes
│   ├── eval_retrieval.py          # First-pass 3-way retrieval benchmark
│   ├── eval_graph.py              # End-to-end LangGraph benchmark
│   └── expand_wiki_corpus.py      # MediaWiki API corpus expansion (separate collection)
├── src/
│   ├── config.py                  # Environment-driven Settings
│   ├── providers.py               # Pluggable Embeddings & Chat model factories
│   ├── data/iapp_loader.py        # Deduplicator, chunker, offset & span verifier
│   ├── retrieval/                 # lexical.py, dense_qdrant.py, hybrid.py, types.py
│   ├── graph/                     # schemas.py, wiki_graph.py
│   └── api/                       # FastAPI server.py + static Web UI (HTML/CSS/JS)
├── tests/                         # Unit, subprocess persistence, graph, and API E2E tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## การติดตั้งและเริ่มต้นใช้งาน (Quickstart)

```powershell
git clone https://github.com/Avocadough/thai-wikipedia-rag.git
cd thai-wikipedia-rag
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
ollama pull bge-m3
ollama pull hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M   # หรือใช้โมเดล Ollama ภาษาไทยที่มีในเครื่อง
```

### 1. ดาวน์โหลดชุดข้อมูลและสร้างดัชนีครั้งเดียว (1,904 บทความ / 3,436 chunks)
```powershell
.\.venv\Scripts\python.exe scripts/download_dataset.py
.\.venv\Scripts\python.exe -u scripts/build_index.py
```

### 2. ทดสอบค้นหาและถาม-ตอบผ่าน CLI (จากดัชนีที่บันทึกไว้บนดิสก์)
```powershell
.\.venv\Scripts\python.exe scripts/query_cli.py "บิดาของคลีโอพัตราเป็นใคร" --mode hybrid --rag
```

### 3. เปิด Web UI (`http://127.0.0.1:8000`)
```powershell
.\.venv\Scripts\uvicorn.exe src.api.server:app --host 127.0.0.1 --port 8000
```

### 4. รันด้วย Docker Compose (Qdrant Server + FastAPI App)
เหมาะสำหรับรัน Qdrant แบบ Client–Server พร้อม Qdrant Web Dashboard (`http://127.0.0.1:6333/dashboard`):
```powershell
docker compose up -d qdrant
$env:QDRANT_URL = "http://127.0.0.1:6333"; .\.venv\Scripts\python.exe -u scripts/build_index.py
$env:APP_PORT = "8010"; docker compose up -d --build app
```
*(ค่าเริ่มต้นของ `APP_PORT` คือ `8000` และสามารถกำหนดเป็น `8010` ได้หากพอร์ต `8000` ถูกบริการอื่นใช้อยู่; container `app` เชื่อมต่อ Ollama บนเครื่องโฮสต์ผ่าน `http://host.docker.internal:11434`)*

---

## ตัวอย่างหน้าจอการใช้งาน (Web UI Screenshots)

1. **Search & RAG (Grounded Answer + Citation Highlight + LangGraph Trace):**
   ![Thai Wikipedia RAG Search & Answer](docs/screenshots/search-rag.png)
2. **Compare Mode (3-Way Side-by-Side: Lexical BM25 vs Qdrant Dense vs Hybrid RRF):**
   ![Thai Wikipedia RAG 3-Way Compare Mode](docs/screenshots/compare-mode.png)

---

## ผลการประเมินบนชุดตรึง (Frozen Benchmark Results)

รายละเอียดฉบับเต็มและ paired win/loss examples อยู่ใน [research/EVAL_REPORT.md](research/EVAL_REPORT.md)

### First-Pass Retrieval (`test.jsonl`, n = 759)

| Method | Gold Evidence Hit@3 | Hit@1 | MRR@5 | Warm Latency P50 |
|---|---:|---:|---:|---:|
| Lexical BM25 (`pythainlp` + 3-gram) | 0.9618 | 0.8669 | 0.9152 | **4.54 ms** |
| Qdrant Dense (`bge-m3` 1024-d) | 0.9473 | 0.8959 | 0.9230 | 179.44 ms |
| **Hybrid RRF (`k=60`)** | **0.9684** | **0.9051** | **0.9371** | 186.29 ms |

### LangGraph End-to-End (50 Test Sample + 25 Unanswerable Probes)

| Model / Grader Config | Answer Coverage (n=50) | Citation Validity | Unanswerable Abstention (n=25) | Latency P50 |
|---|---:|---:|---:|---:|
| `typhoon25-4b-chatml` (v1 strict) | 0.6800 (34/50) | **1.0000** (34/34) | **1.0000** (25/25) | 3,525 ms |
| `typhoon25-4b-chatml` (v2 calibrated) | 0.9200 (46/50) | **1.0000** (46/46) | 0.8400 (21/25) | **3,236 ms** |
| `scb10x/typhoon2.1-gemma3-12b:latest` (v2) | **1.0000** (50/50) | **1.0000** (50/50) | 0.8000 (20/25) | 6,241 ms |

---

## การทดสอบและขยายคลังบทความ

### รันชุดทดสอบและประเมินผล
```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe scripts/eval_retrieval.py --split test
.\.venv\Scripts\python.exe scripts/eval_graph.py
```

### ขยายคลังบทความวิกิพีเดียไทยผ่าน MediaWiki API (แยก Collection)
ดึงบทความจริงจาก `th.wikipedia.org/w/api.php` มารวมกับ 1,904 ย่อหน้าเดิมใน collection แยก (`thai_wiki_expanded_v1`) โดยไม่กระทบชุดวัดผล `thai_wiki_iapp_v1`:
```powershell
.\.venv\Scripts\python.exe -u scripts/expand_wiki_corpus.py --limit 100
$env:QDRANT_COLLECTION = "thai_wiki_expanded_v1"
$env:LEXICAL_INDEX_PATH = "data/index/lexical_expanded_bm25.json"
.\.venv\Scripts\uvicorn.exe src.api.server:app --host 127.0.0.1 --port 8000
```

---

## แหล่งที่มาข้อมูลและข้อจำกัด (Attribution & Scope)
- **Dataset Attribution:** คำถามและเฉลยจาก **iApp Thai Wikipedia QA** ([Zenodo 4539916](https://zenodo.org/records/4539916), [Hugging Face `iapp/iapp_wiki_qa_squad`](https://huggingface.co/datasets/iapp/iapp_wiki_qa_squad)) และเนื้อหาบทความจากผู้ร่วมแก้ไขวิกิพีเดียภาษาไทย (`th.wikipedia.org`)
- **Scope:** เวอร์ชันวัดผลครอบคลุม 1,904 ย่อหน้าคัดสรรจาก iApp (และมี `expand_wiki_corpus.py` สำหรับขยายบทความเพิ่มเติม); ยังไม่ได้ deploy ขึ้น cloud สาธารณะ
