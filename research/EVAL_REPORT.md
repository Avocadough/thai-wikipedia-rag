# Thai Wikipedia RAG — Evaluation Report

**วันที่ประเมิน:** 6 ธันวาคม 2026  
**ชุดข้อมูล:** iApp Thai Wikipedia QA (`data.zip`, MD5 `6d2aba3470300ae8ea9bf78f75248a65`, Zenodo 4539916)  
**คลังข้อมูลที่จัดทำดัชนี:** `1,904` canonical passages (`3,436` chunks; `chunk_size=800`, `chunk_overlap=160`, title prefix `บทความ: {title}\n{raw_text}`)  
**ฮาร์ดแวร์:** NVIDIA GeForce RTX 5060 Ti (16 GB VRAM), RAM 31.6 GB, Python 3.12.10, Ollama Local (`bge-m3` + `typhoon25-4b-chatml`)

---

## 1. First-Pass Retrieval Comparison (No LangGraph Correction)

ประเมินการค้นหาด่านแรกแยกจาก LangGraph บน corpus, chunking, `top_k=3`, และฮาร์ดแวร์เดียวกัน โดยวัด **Gold Evidence Hit@3** (canonical `passage_id` ตรงกับเฉลย และ chunk `[char_start, char_end)` ครอบคลุม `[answer_start, answer_end)` อย่างน้อย 1 เฉลย)

### 1.1 Validation Split (`valid.jsonl`, n = 750)

| Method | Gold Evidence Hit@3 | Hit@1 | Hit@5 | Passage Hit@3 | MRR@5 | Warm Latency P50 (ms) | Warm Latency P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lexical BM25 (`pythainlp` + 3-gram) | **0.9347** | 0.8413 | **0.9493** | **0.9400** | 0.8884 | **5.70** | **14.42** |
| Qdrant Dense (`bge-m3` 1024-d) | 0.8920 | 0.8413 | 0.9093 | 0.8973 | 0.8696 | 181.54 | 235.71 |
| Hybrid RRF (`k=60`) | 0.9320 | **0.8640** | 0.9453 | 0.9347 | **0.8980** | 190.23 | 247.40 |

### 1.2 Frozen Test Split (`test.jsonl`, n = 759)

| Method | Gold Evidence Hit@3 | Hit@1 | Hit@5 | Passage Hit@3 | MRR@5 | Warm Latency P50 (ms) | Warm Latency P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lexical BM25 (`pythainlp` + 3-gram) | 0.9618 | 0.8669 | 0.9736 | **0.9697** | 0.9152 | **4.54** | **12.45** |
| Qdrant Dense (`bge-m3` 1024-d) | 0.9473 | 0.8959 | 0.9578 | 0.9526 | 0.9230 | 179.44 | 241.23 |
| **Hybrid RRF (`k=60`)** | **0.9684** | **0.9051** | **0.9776** | **0.9697** | **0.9371** | 186.29 | 243.52 |

> **ข้อสังเกตเชิงประจักษ์:** บนชุดตรึง `test` (n=759) **Hybrid RRF** ทำคะแนนสูงสุดเหนือทั้ง Lexical และ Dense เดี่ยวๆ ในทุกตัวชี้วัดความแม่นยำ (Hit@1 เพิ่มจาก `0.8669` / `0.8959` เป็น `0.9051` และ Hit@3 เพิ่มเป็น `0.9684`) โดยแลกกับ latency รวม ~186 ms (P50) ซึ่งส่วนใหญ่มาจากเวลาเรียก embedding `bge-m3` ผ่าน Ollama HTTP

### 1.3 Paired Win/Loss Examples (`test`, n = 759)
- **Lexical พลาด แต่ Dense & Hybrid เจอ (5 กรณี):**
  - `ระหว่างทางผ่านมหาวิทยาลัยอะไร` (Gold: `ถนนพญาไท`) — คำถามไม่มีคำสำคัญชื่อถนนหรือชื่อมหาวิทยาลัยตรงๆ แต่ Dense จับบริบทเชิงความหมายได้
  - `โทน บทประพันธ์โดยใคร` (Gold: `โทน (ละครโทรทัศน์)`)
- **Dense พลาด แต่ Lexical & Hybrid เจอ (5 กรณี):**
  - `อาคารเรียนที่ชาวบ้านร่วมกันสร้างมีชื่อว่า` (Gold: `โรงเรียนบ้านสันโค้ง (เชียงรายจรูญราษฎร์)`)
  - `โดยอัญเชิญยกองค์พระนอนขึ้นให้สูงจากลานเมื่อปีอะไร` (Gold: `วัดเศวตฉัตรวรวิหาร`)
- **RRF ช่วยพลิกขึ้นมาติด Top-3 (1 กรณี):**
  - `ใครเป็นผู้ประพันธ์` (Gold: `นวนิยาย เชอร์ล็อก โฮมส์`) — ทั้ง Lexical และ Dense เดี่ยวไม่ติด Top-3 แต่ RRF รวมอันดับจาก candidate pool แล้วดันขึ้นมาได้
- **พลาดทั้งหมด (All-miss examples):**
  - คำถาม SQuAD-style ที่ขาดชื่อเรื่อง/บริบท เช่น `ก่อตั้งขึ้นเมื่อใด` หรือ `ปัจจุบันมีตำแหน่งอะไร` ซึ่งโดยธรรมชาติไม่สามารถระบุบทความเป้าหมายได้หากไม่มีบริบทบทความนำหน้า

---

## 2. End-to-End LangGraph Evaluation (`typhoon25-4b-chatml` vs `typhoon2.1-gemma3-12b`)

ประเมินบนชุดตัวอย่างสุ่มแบบตรึงจาก `test` จำนวน **50 ข้อ** (seed `42` ใน `data/eval/eval_manifest.json`) ร่วมกับชุดคำถามนอกขอบเขต **25 ข้อ** ที่ตรวจแล้วว่าไม่มีคำตอบใน 1,904 ย่อหน้า (`data/eval/unanswerable_probes.json`)

| Model / Grader Config | First-Pass Passage Hit@3 | Answer Coverage (n=50) | False Abstentions | Citation Validity | Unanswerable Abstention (n=25) | Latency P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `typhoon25-4b-chatml` (v1 strict grader) | 1.0000 | 0.6800 (34/50) | 16 | **1.0000** (34/34) | **1.0000** (25/25) | 3,525 / 7,757 |
| `typhoon25-4b-chatml` (v2 calibrated) | 1.0000 | 0.9200 (46/50) | 4 | **1.0000** (46/46) | 0.8400 (21/25) | **3,236 / 5,589** |
| `scb10x/typhoon2.1-gemma3-12b:latest` (v2 calibrated) | 1.0000 | **1.0000** (50/50) | **0** | **1.0000** (50/50) | 0.8000 (20/25) | 6,241 / 8,010 |

### Failure Mode & Tradeoff Analysis (Honest Findings)
1. **Precision–Recall Tradeoff ของ Evidence Grader:**
   - เมื่อใช้ prompt แบบเข้ม (`v1`) กับ `typhoon25-4b-chatml` ได้ Abstention Accuracy **25/25 (100%)** แต่ปฏิเสธคำถามที่ดึงหลักฐานถูกไปแล้วถึง 16/50 ข้อ (เช่น ระแวงว่า "อ่าวเนเปิลส์" ไม่ได้ตอบตรงคำถามว่า "อยู่ทางทิศใต้ของอ่าวใด")
   - หลังปรับเทียบ prompt (`v2`) ให้ยอมรับคำตอบที่ชื่อบทความและเนื้อหาสอดคล้องกัน: `typhoon25-4b-chatml` เพิ่ม Answer Coverage เป็น **0.9200 (46/50)** และ `typhoon2.1-gemma3-12b` ทำได้ถึง **1.0000 (50/50)** โดย **Citation Validity = 1.0000** ทุกรุ่น (ไม่มี citation หลุดกรอบ)
   - ในทางกลับกัน `v2` ทำให้คำถามนอกขอบเขตหลุดจากการปฏิเสธ 4/25 ข้อบน 4B และ 5/25 ข้อบน 12B (ส่วนใหญ่เป็นคำถามลักษณะใกล้เคียงบทความหรือโมเดลพยายามตอบจากความรู้เดิมเมื่อ grader เปิดผ่าน) — สามารถเลือกโหมดให้เหมาะกับงานได้ผ่าน `LLM_MODEL`

---

## 3. ข้อจำกัดของชุดวัดผล (Caveats)
- **Alternative Valid Passages May Lack Annotations:** การวัด Gold Evidence Hit@3 อิงเฉพาะ `passage_id` และ `[answer_start, answer_end)` ที่คนกำกับไว้ใน iApp เท่านั้น อาจมีย่อหน้าอื่นใน 1,904 บทความที่ตอบคำถามได้ถูกต้องเช่นกันแต่ไม่มีป้ายเฉลยกำกับไว้
- **Single-Passage Question Artifacts:** คำถามบางข้อใน iApp ถูกเขียนขึ้นขณะผู้กำกับเห็นย่อหน้าอยู่ตรงหน้า จึงละชื่อประธาน (เช่น `"ก่อตั้งขึ้นเมื่อใด"`) ซึ่งทำให้ระบบค้นหาแบบ open-domain ค้นเจอได้ยากหากไม่ทราบชื่อบทความ
