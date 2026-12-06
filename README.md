# Thai Wikipedia RAG (`thai-wikipedia-rag`)

บริการค้นหาและถาม-ตอบวิกิพีเดียภาษาไทยที่แสดงย่อหน้าหลักฐานและลิงก์แหล่งที่มา (`th.wikipedia.org`) พัฒนาด้วย **LangChain + LangGraph + Qdrant VectorDB + Thai BM25 (`pythainlp`) + Local Ollama (`bge-m3` / `typhoon25-4b-chatml`)** แบบงบประมาณ **0 บาท** และแยกโปรเจกต์จาก `thai-policy-crag`

## สถาปัตยกรรม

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

## คุณสมบัติหลัก
1. **Persistent Local VectorDB & Lexical Index:** สร้างดัชนีครั้งเดียวลง `data/qdrant/` และ `data/index/lexical_bm25.json` ปิดแล้วเปิดโปรแกรมใหม่ค้นต่อได้ทันทีโดยไม่ต้อง re-index (และรองรับ `QDRANT_URL` สำหรับ Docker Qdrant Server + Dashboard ที่ `:6333/dashboard`)
2. **3-Way Hybrid Retrieval (RRF):** เทียบและรวมอันดับระหว่าง Lexical BM25 (`pythainlp` `newmm` + Thai char 3-gram) กับ Qdrant Dense (`bge-m3` 1024-d) ด้วย Reciprocal Rank Fusion (`k=60`)
3. **Wikipedia-Specific LangGraph Workflow:** มี Hybrid Evidence Gate, Bounded Query Rewrite (สูงสุด 1 ครั้ง), Deterministic Citation Verification, และ Safe Abstention เมื่อหลักฐานไม่เพียงพอ
4. **FastAPI + Web UI (Search & RAG + 3-Way Compare Mode):** มีหน้าเว็บพร้อมใช้งานทันทีสำหรับค้นหา ถาม-ตอบพร้อมคลิกไฮไลต์หลักฐาน ดู LangGraph Trace และเทียบผล Top-3 ของทั้ง 3 วิธีข้างกันสดๆ

## การติดตั้งและใช้งาน

```powershell
cd c:\Users\Admin\Desktop\born-to-win\thai-wikipedia-rag
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
ollama pull bge-m3
```

### 1. สร้างดัชนีครั้งเดียว (1,904 บทความ / 3,436 chunks)
```powershell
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
เหมาะสำหรับฝึกใช้งาน Qdrant แบบ Client–Server พร้อมเปิด Qdrant Web Dashboard (`http://127.0.0.1:6333/dashboard`):
```powershell
docker compose up -d qdrant
$env:QDRANT_URL = "http://127.0.0.1:6333"; .\.venv\Scripts\python.exe -u scripts/build_index.py
$env:APP_PORT = "8010"; docker compose up -d --build app
```
*(หมายเหตุ: ค่าเริ่มต้นของ `APP_PORT` คือ `8000` และสามารถกำหนดเป็น `8010` ได้หากพอร์ต `8000` ถูกบริการอื่นใช้อยู่; container `app` เชื่อมต่อ Ollama บนเครื่องโฮสต์ผ่าน `http://host.docker.internal:11434`)*

## ตัวอย่างหน้าจอการใช้งาน (Web UI Screenshots)

1. **Search & RAG (Grounded Answer + Citation Highlight + LangGraph Trace):**
   ![Thai Wikipedia RAG Search & Answer](docs/screenshots/search-rag.png)
2. **Compare Mode (3-Way Side-by-Side: Lexical BM25 vs Qdrant Dense vs Hybrid RRF):**
   ![Thai Wikipedia RAG 3-Way Compare Mode](docs/screenshots/compare-mode.png)

### 5. รันชุดทดสอบและประเมินผล
```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe scripts/eval_retrieval.py --split test
.\.venv\Scripts\python.exe scripts/eval_graph.py
```

### 6. ขยายคลังบทความวิกิพีเดียไทยผ่าน MediaWiki API (แยก Collection)
ดึงบทความจริงจาก `th.wikipedia.org/w/api.php` มารวมกับ 1,904 ย่อหน้าเดิมใน collection แยก (`thai_wiki_expanded_v1`) โดยไม่กระทบชุดวัดผล `thai_wiki_iapp_v1`:
```powershell
.\.venv\Scripts\python.exe -u scripts/expand_wiki_corpus.py --limit 100
$env:QDRANT_COLLECTION = "thai_wiki_expanded_v1"
$env:LEXICAL_INDEX_PATH = "data/index/lexical_expanded_bm25.json"
.\.venv\Scripts\uvicorn.exe src.api.server:app --host 127.0.0.1 --port 8000
```

## สรุปผลประเมินบนชุดตรึง `test` (n = 759)
ดูรายละเอียดฉบับเต็มที่ [research/EVAL_REPORT.md](research/EVAL_REPORT.md):
- **Lexical BM25:** Gold Evidence Hit@3 `0.9618` · Hit@1 `0.8669` · MRR@5 `0.9152` · P50 `4.54 ms`
- **Qdrant Dense (`bge-m3`):** Gold Evidence Hit@3 `0.9473` · Hit@1 `0.8959` · MRR@5 `0.9230` · P50 `179.44 ms`
- **Hybrid RRF (`k=60`):** Gold Evidence Hit@3 **`0.9684`** · Hit@1 **`0.9051`** · MRR@5 **`0.9371`** · P50 `186.29 ms`
- **LangGraph End-to-End (50 Test + 25 Unanswerable Probes):**
  - `typhoon25-4b-chatml` (v1 strict): Citation Validity `1.0000` (34/34) · Unanswerable Abstention **`1.0000`** (25/25) · Answer Coverage `0.6800` (34/50)
  - `typhoon25-4b-chatml` (v2 calibrated): Citation Validity `1.0000` (46/46) · Unanswerable Abstention `0.8400` (21/25) · Answer Coverage **`0.9200`** (46/50) · P50 `3,236 ms`
  - `scb10x/typhoon2.1-gemma3-12b:latest` (v2 calibrated): Citation Validity `1.0000` (50/50) · Unanswerable Abstention `0.8000` (20/25) · Answer Coverage **`1.0000`** (50/50) · P50 `6,241 ms`

## ข้อจำกัดของ v1
- ขอบเขตบทความ v1 ครอบคลุมเฉพาะ **1,904 ย่อหน้าคัดสรรจาก iApp Thai Wikipedia QA** (ไม่ใช่คลังวิกิพีเดียไทยทั้งเว็บ) โดยโครงสร้าง ingestion พร้อมรองรับการเติมบทความชุดใหญ่ขึ้นในรอบถัดไป
- ออกแบบมาเพื่อรันในเครื่องหรือ Docker (`docker compose up`) ในงบ 0 บาท ยังไม่ได้ deploy ขึ้น cloud สาธารณะ
