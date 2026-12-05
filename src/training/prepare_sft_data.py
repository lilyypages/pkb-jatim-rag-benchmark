"""Format data train.jsonl menjadi dataset instruksi SFT untuk fine-tuning LoRA/QLoRA (B5 & A4).

Anti-Leakage Guard:
- HANYA membaca data/benchmark/splits/train.jsonl (70 query).
- Memverifikasi secara eksplisit bahwa ZERO qid/teks dari dev.jsonl maupun test_locked.jsonl masuk ke SFT data.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml


LOGGER = logging.getLogger("pkb_jatim.prepare_sft")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def prepare_sft_dataset(config_path: Path | str = "configs/ablations/a4_lora.yaml") -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))["training"]
    train_path = Path(cfg["train_split"])
    qrels_path = Path(cfg["qrels_path"])
    out_path = Path(cfg["sft_output_path"])

    train_rows = _load_jsonl(train_path)
    dev_rows = _load_jsonl(Path("data/benchmark/splits/dev.jsonl"))
    test_rows = _load_jsonl(Path("data/benchmark/splits/test_locked.jsonl"))

    forbidden_qids = {r["qid"] for r in dev_rows + test_rows}
    forbidden_texts = {_norm(r["query"]) for r in dev_rows + test_rows}

    # Muat qrels & teks chunk heading_aware
    qrels_by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for qr in _load_jsonl(qrels_path):
        qrels_by_qid[qr["qid"]].append(qr)

    chunk_text_map: dict[str, dict[str, Any]] = {}
    chunks_file = Path("data/processed/chunks_heading_aware/chunks.jsonl")
    if chunks_file.is_file():
        with chunks_file.open("r", encoding="utf-8") as cf:
            for line in cf:
                if line.strip():
                    rec = json.loads(line)
                    chunk_text_map[rec["chunk_id"]] = rec

    system_msg = (
        "Anda adalah asisten regulasi dan layanan Pajak Kendaraan Bermotor (PKB) Provinsi Jawa Timur. "
        "Jawablah HANYA berdasarkan BUKTI DOKUMEN dalam format JSON valid dengan field: "
        "answer, citations, valid_time, abstain, abstain_reason. "
        "Jika bukti tidak tersedia, PII, atau di luar cakupan PKB Jawa Timur, set abstain=true."
    )

    sft_examples: list[dict[str, Any]] = []
    for row in train_rows:
        qid = row["qid"]
        q_text = row["query"]
        assert qid not in forbidden_qids, f"LEAKAGE DETECTED: {qid}"
        assert _norm(q_text) not in forbidden_texts, f"TEXT LEAKAGE DETECTED: {qid}"

        qrels = [r for r in qrels_by_qid.get(qid, []) if not r.get("unanswerable") and r.get("passage_id")]
        ctx_blocks: list[str] = []
        citations: list[dict[str, Any]] = []

        for idx, qr in enumerate(qrels, start=1):
            pid = qr["passage_id"]
            ch = chunk_text_map.get(pid)
            body = ch["text"] if ch else (qr.get("evidence_snippet") or "")
            status = ch.get("validity_status", "berlaku") if ch else "berlaku"
            pasal = qr.get("pasal_or_heading") or ""
            title = qr.get("doc_title") or ""
            ctx_blocks.append(
                f"[BUKTI {idx}] chunk_id={pid} | doc_id={qr['doc_id']} | title={title} | pasal={pasal} | status={status}\n{body[:1200]}"
            )
            citations.append(
                {
                    "chunk_id": pid,
                    "doc_id": qr["doc_id"],
                    "title": title,
                    "pasal_or_section": pasal,
                    "validity_status": status,
                }
            )

        is_unans = bool(row.get("unanswerable", False))
        target_obj = {
            "answer": row["expected_answer"],
            "citations": [] if is_unans else citations,
            "valid_time": row.get("valid_time_note", "Tidak ditentukan"),
            "abstain": is_unans,
            "abstain_reason": row.get("valid_time_note") if is_unans else None,
        }

        context_str = "\n\n".join(ctx_blocks) if ctx_blocks else "(Tidak ada bukti dokumen relevan di korpus PKB Jawa Timur)"
        user_msg = f"=== BUKTI DOKUMEN ===\n{context_str}\n\n=== PERTANYAAN PENGGUNA ===\n{q_text}\n\nJSON:"
        assistant_msg = json.dumps(target_obj, ensure_ascii=False)

        sft_examples.append(
            {
                "qid": qid,
                "category": row["category"],
                "query_style": row.get("query_style", "formal"),
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ],
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in sft_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Split internal 85% train / 15% val KHUSUS dari train.jsonl untuk pantau val_loss QLoRA (0 leakage ke dev/test)
    val_count = max(6, int(round(len(sft_examples) * 0.15)))
    val_indices = set(range(0, len(sft_examples), max(1, len(sft_examples) // val_count)))
    val_examples = [ex for i, ex in enumerate(sft_examples) if i in val_indices][:val_count]
    val_qids = {ex["qid"] for ex in val_examples}
    tr_examples = [ex for ex in sft_examples if ex["qid"] not in val_qids]

    tr_path = out_path.parent / "sft_qlora_train.jsonl"
    val_path = out_path.parent / "sft_qlora_val.jsonl"
    with tr_path.open("w", encoding="utf-8") as f:
        for ex in tr_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for ex in val_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    summary = {
        "output_path": out_path.as_posix(),
        "qlora_train_path": tr_path.as_posix(),
        "qlora_val_path": val_path.as_posix(),
        "num_sft_examples": len(sft_examples),
        "qlora_train_count": len(tr_examples),
        "qlora_val_count": len(val_examples),
        "answerable_examples": sum(1 for r in train_rows if not r.get("unanswerable")),
        "unanswerable_examples": sum(1 for r in train_rows if r.get("unanswerable")),
        "leakage_check": "PASSED (0 overlap with dev.jsonl & test_locked.jsonl)",
    }
    LOGGER.info("SFT dataset siap: %s", summary)
    return summary


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Siapkan dataset SFT anti-leakage dari train.jsonl untuk LoRA A4")
    parser.add_argument("--config", default="configs/ablations/a4_lora.yaml")
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    res = prepare_sft_dataset(args.config)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
