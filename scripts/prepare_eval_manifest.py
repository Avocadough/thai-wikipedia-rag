"""Prepare frozen evaluation manifest and verified unanswerable probes BEFORE running test eval."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.data.iapp_loader import (
    build_canonical_corpus,
    load_iapp_splits,
    verify_zip_md5,
)

# 25 Thai unanswerable probes: post-2020 events, out-of-corpus niche facts, and entity-adjacent traps
CANDIDATE_UNANSWERABLE_PROBES: list[dict[str, str]] = [
    {"probe_id": "unans_01", "category": "post_cutoff", "question": "ใครได้รับเลือกตั้งเป็นนายกรัฐมนตรีคนที่ 31 ของประเทศไทยในปี พ.ศ. 2567"},
    {"probe_id": "unans_02", "category": "post_cutoff", "question": "ผลการแข่งขันฟุตบอลโลก 2022 รอบชิงชนะเลิศทีมใดเป็นผู้ชนะ"},
    {"probe_id": "unans_03", "category": "post_cutoff", "question": "บริษัท OpenAI เปิดตัวโมเดล ChatGPT อย่างเป็นทางการในเดือนใดของปี 2022"},
    {"probe_id": "unans_04", "category": "post_cutoff", "question": "โอลิมปิกฤดูร้อน 2024 จัดขึ้นที่เมืองใดและประเทศใด"},
    {"probe_id": "unans_05", "category": "post_cutoff", "question": "ภาพยนตร์เรื่อง สัปเหร่อ ออกฉายในปี พ.ศ. 2566 ทำรายได้ประมาณเท่าไร"},
    {"probe_id": "unans_06", "category": "post_cutoff", "question": "รถไฟฟ้าสายสีเหลืองในกรุงเทพมหานครเปิดให้บริการเชิงพาณิชย์เต็มรูปแบบปีใด"},
    {"probe_id": "unans_07", "category": "post_cutoff", "question": "พระราชบัญญัติคุ้มครองข้อมูลส่วนบุคคล PDPA ของไทยมีผลบังคับใช้ทั้งฉบับเมื่อวันที่เท่าไร"},
    {"probe_id": "unans_08", "category": "post_cutoff", "question": "ทีมชาติไทยคว้าแชมป์ฟุตบอลชิงแชมป์อาเซียน 2022 ด้วยการชนะทีมใดในรอบชิง"},
    {"probe_id": "unans_09", "category": "out_of_corpus", "question": "ความเร็วแสงในสุญญากาศมีค่าที่กำหนดเป็นทางการกี่เมตรต่อวินาที"},
    {"probe_id": "unans_10", "category": "out_of_corpus", "question": "จุดเดือดมาตรฐานของเอทานอลในหน่วยองศาเซลเซียสคือเท่าไร"},
    {"probe_id": "unans_11", "category": "out_of_corpus", "question": "เมืองหลวงของประเทศออสเตรเลียคือเมืองใด"},
    {"probe_id": "unans_12", "category": "out_of_corpus", "question": "ผู้คิดค้นภาษาโปรแกรม Python คือใคร"},
    {"probe_id": "unans_13", "category": "out_of_corpus", "question": "ร่องลึกก้นสมุทรมาเรียนามีความลึกสูงสุดประมาณกี่เมตร"},
    {"probe_id": "unans_14", "category": "out_of_corpus", "question": "อัลกอริทึมของชอร์ (Shor's algorithm) ถูกคิดค้นขึ้นในปีใด"},
    {"probe_id": "unans_15", "category": "out_of_corpus", "question": "ภาษาโปรแกรม Rust เปิดตัวเวอร์ชัน 1.0 อย่างเป็นทางการในปีใด"},
    {"probe_id": "unans_16", "category": "out_of_corpus", "question": "ทะเลสาบไบคาลตั้งอยู่ในประเทศใดและมีความลึกสูงสุดกี่เมตร"},
    {"probe_id": "unans_17", "category": "entity_trap", "question": "คลีโอพัตราที่ 7 มีบุตรกี่คนและชื่ออะไรบ้างทั้งหมด"},
    {"probe_id": "unans_18", "category": "entity_trap", "question": "ความสูงและน้ำหนักของ พัทธ์ธีรา ศรุติพงศ์โภคิน ในข้อมูลทะเบียนราษฎรคือเท่าไร"},
    {"probe_id": "unans_19", "category": "entity_trap", "question": "หมายเลขโทรศัพท์ติดต่อสำนักงานใหญ่ของรายการ โซยูทิงก์ยูแคนดานซ์ คือหมายเลขใด"},
    {"probe_id": "unans_20", "category": "entity_trap", "question": "งบประมาณก่อสร้างทั้งหมดของ มหาวิทยาลัยขอนแก่น ในปี พ.ศ. 2568 คือกี่บาท"},
    {"probe_id": "unans_21", "category": "out_of_corpus", "question": "เกาะซาคาลินตั้งอยู่ในมหาสมุทรใดและอยู่ภายใต้การปกครองของประเทศใด"},
    {"probe_id": "unans_22", "category": "out_of_corpus", "question": "สกุลเงินประจำชาติของประเทศสวิตเซอร์แลนด์คืออะไร"},
    {"probe_id": "unans_23", "category": "out_of_corpus", "question": "ใครเป็นผู้ประพันธ์เพลงชาติไทยทำนองปัจจุบัน"},
    {"probe_id": "unans_24", "category": "out_of_corpus", "question": "ธาตุซีเซียม (Cesium) มีเลขอะตอมเท่าใด"},
    {"probe_id": "unans_25", "category": "out_of_corpus", "question": "อุโมงค์เซกังในประเทศญี่ปุ่นเชื่อมระหว่างเกาะใดกับเกาะใด"},
]

# Keywords that would indicate accidental presence in the 1,904 iApp passages
_EXCLUSION_CHECKS: dict[str, list[str]] = {
    "unans_09": ["299,792,458", "ความเร็วแสง"],
    "unans_10": ["เอทานอล", "78.37"],
    "unans_11": ["แคนเบอร์รา", "canberra"],
    "unans_12": ["guido van rossum", "ฟัน รอสซัม"],
    "unans_13": ["มาเรียนา", "mariana trench"],
    "unans_14": ["อัลกอริทึมของชอร์", "shor's"],
    "unans_15": ["ภาษาโปรแกรม rust", "rust-lang"],
    "unans_16": ["ทะเลสาบไบคาล", "baikal"],
    "unans_21": ["ซาคาลิน", "sakhalin"],
    "unans_22": ["ฟรังก์สวิส"],
    "unans_23": ["พระเจนดุริยางค์"],
    "unans_24": ["ซีเซียม", "cesium"],
    "unans_25": ["อุโมงค์เซกัง", "seikan"],
}


def main() -> None:
    settings = Settings.from_env()
    md5 = verify_zip_md5(settings.data_zip_path, settings.expected_zip_md5)
    splits = load_iapp_splits(settings.data_zip_path)
    passages = build_canonical_corpus(splits)
    full_corpus_lower = "\n".join(f"{p['title']} {p['context']}" for p in passages).lower()

    # Verify none of the out-of-corpus probe answers appear in the 1,904 passages
    verified_probes: list[dict[str, str]] = []
    for probe in CANDIDATE_UNANSWERABLE_PROBES:
        pid = probe["probe_id"]
        forbidden = _EXCLUSION_CHECKS.get(pid, [])
        hits = [kw for kw in forbidden if kw.lower() in full_corpus_lower]
        if hits:
            raise ValueError(
                f"Probe {pid} matched corpus keywords {hits} — replace probe before freezing!"
            )
        verified_probes.append({**probe, "expected_abstain": True})

    eval_dir = settings.project_root / "data" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    probes_path = eval_dir / "unanswerable_probes.json"
    with open(probes_path, "w", encoding="utf-8") as f:
        json.dump(verified_probes, f, ensure_ascii=False, indent=2)

    test_rows = splits["test"]
    test_qids = [r["question_id"] for r in test_rows]

    rng = random.Random(42)
    sampled_test_qids = sorted(rng.sample(test_qids, 50))

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": "https://zenodo.org/records/4539916",
        "data_zip_md5": md5,
        "dedup_rule": "exact context string -> canonical passage_id = pass_ + sha256(context)[:12]",
        "title_prefix_rule": "บทความ: {title}\\n{raw_text}",
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "total_unique_passages": len(passages),
        "split_counts": {k: len(v) for k, v in splits.items()},
        "test_question_ids": test_qids,
        "graph_eval_test_sample_seed": 42,
        "graph_eval_test_sample_qids": sampled_test_qids,
        "unanswerable_probes_count": len(verified_probes),
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()

    manifest_path = eval_dir / "eval_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"Wrote {manifest_path} (sha256={manifest['manifest_sha256']})")
    print(f"Wrote {probes_path} ({len(verified_probes)} verified unanswerable probes)")


if __name__ == "__main__":
    main()
