"""Implementasi 3 metode chunking untuk Eksperimen A1:
- A1-1: Fixed Chunking (fixed token window + overlap)
- A1-2: Heading-Aware Chunking (berbasis struktur BAB/Bagian/Paragraf/Pasal/Ayat atau heading HTML)
- A1-3: Hierarchical Chunking (relasi parent-child untuk presisi retrieval + konteks luas)

Membaca parameter dari configs/chunking_a1.yaml dan menulis hasil JSONL + stats.json ke:
    data/processed/chunks_fixed/
    data/processed/chunks_heading_aware/
    data/processed/chunks_hierarchical/
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml


LOGGER = logging.getLogger("pkb_jatim.chunkers")

AYAT_SPLIT_RE = re.compile(r"(?m)(?=^\(\d+[a-z]?\)\s+)")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\(])")
BAB_INLINE_RE = re.compile(r"\b(BAB\s+[IVXLCDM]+)\b", re.IGNORECASE)
PASAL_INLINE_RE = re.compile(r"\b(Pasal\s+\d+[A-Za-z]?)\b")
AYAT_INLINE_RE = re.compile(r"(?m)^\((\d+[a-z]?)\)\s+")


def estimate_tokens(text: str) -> int:
    """Estimasi deterministik jumlah token (kata x 1.3 untuk teks hukum Indonesia)."""
    words = text.split()
    if not words:
        return 0
    return max(1, int(round(len(words) * 1.3)))


def words_for_tokens(token_budget: int) -> int:
    return max(1, int(round(token_budget / 1.3)))


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    strategy: str
    chunk_index: int
    text: str
    token_count: int
    char_count: int
    page_start: int
    page_end: int
    title: str
    doc_type: str
    year: str
    validity_status: str
    jurisdiction: str
    topic: str
    source_portal: str
    source_url: str
    bab: str = ""
    bagian: str = ""
    paragraf: str = ""
    pasal: str = ""
    ayats: list[str] = field(default_factory=list)
    heading_path: str = ""
    level: str = "chunk"  # "chunk" | "parent" | "child"
    parent_id: str | None = None
    child_ids: list[str] = field(default_factory=list)


def _base_doc_meta(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "doc_id": doc["doc_id"],
        "title": doc.get("title", ""),
        "doc_type": doc.get("doc_type", ""),
        "year": str(doc.get("year", "unknown")),
        "validity_status": doc.get("validity_status", ""),
        "jurisdiction": doc.get("jurisdiction", ""),
        "topic": doc.get("topic", ""),
        "source_portal": doc.get("source_portal", ""),
        "source_url": doc.get("source_url", ""),
    }


def _split_long_text_preserving_units(text: str, max_tokens: int, overlap_tokens: int = 0) -> list[str]:
    """Potong teks panjang secara bertahap: Ayat -> Paragraf -> Kalimat -> Jendela kata."""
    if estimate_tokens(text) <= max_tokens:
        return [text.strip()] if text.strip() else []

    # 1. Coba pecah berdasarkan Ayat terlebih dahulu
    units = [u.strip() for u in AYAT_SPLIT_RE.split(text) if u.strip()]
    if len(units) <= 1:
        # 2. Coba pecah berdasarkan paragraf
        units = [u.strip() for u in re.split(r"\n{2,}", text) if u.strip()]
    if len(units) <= 1:
        # 3. Coba pecah berdasarkan baris / kalimat
        units = [u.strip() for u in text.split("\n") if u.strip()]
    if len(units) <= 1:
        units = [u.strip() for u in SENTENCE_SPLIT_RE.split(text) if u.strip()]

    # Jika masih ada unit individual yang melebihi max_tokens, pecah per jendela kata
    normalized_units: list[str] = []
    max_words = words_for_tokens(max_tokens)
    ov_words = min(words_for_tokens(overlap_tokens), max(0, max_words // 3))
    step_words = max(1, max_words - ov_words)

    for u in units:
        if estimate_tokens(u) <= max_tokens:
            normalized_units.append(u)
        else:
            # Coba kalimat dulu sebelum word-window
            sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(u) if s.strip()]
            if len(sents) > 1 and all(estimate_tokens(s) <= max_tokens for s in sents):
                normalized_units.extend(sents)
            else:
                w = u.split()
                for start in range(0, len(w), step_words):
                    piece = " ".join(w[start : start + max_words]).strip()
                    if piece:
                        normalized_units.append(piece)
                    if start + max_words >= len(w):
                        break

    # Gabungkan unit kecil secara greedy hingga mendekati max_tokens
    chunks: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for u in normalized_units:
        u_tok = estimate_tokens(u)
        if buf and buf_tokens + u_tok > max_tokens:
            chunks.append("\n".join(buf).strip())
            if overlap_tokens > 0 and buf:
                # Bawa unit terakhir jika muat dalam budget overlap
                tail = buf[-1]
                if estimate_tokens(tail) <= overlap_tokens * 2:
                    buf = [tail]
                    buf_tokens = estimate_tokens(tail)
                else:
                    buf = []
                    buf_tokens = 0
            else:
                buf = []
                buf_tokens = 0
        buf.append(u)
        buf_tokens += u_tok
    if buf:
        chunks.append("\n".join(buf).strip())

    return [c for c in chunks if c]


# ----------------------------------------------------------------------
# A1-1: Fixed Chunking
# ----------------------------------------------------------------------
def chunk_fixed(
    doc: dict[str, Any],
    chunk_size_tokens: int = 500,
    overlap_tokens: int = 64,
    min_tokens: int = 40,
) -> list[ChunkRecord]:
    text = (doc.get("clean_text") or "").strip()
    if not text:
        return []

    meta = _base_doc_meta(doc)
    page_count = int((doc.get("extraction") or {}).get("page_count", 1) or 1)
    words = text.split()
    win_words = words_for_tokens(chunk_size_tokens)
    ov_words = min(words_for_tokens(overlap_tokens), max(0, win_words // 3))
    step = max(1, win_words - ov_words)

    records: list[ChunkRecord] = []
    total_words = len(words)

    for start in range(0, total_words, step):
        end = min(total_words, start + win_words)
        piece = " ".join(words[start:end]).strip()
        if not piece:
            continue
        tok = estimate_tokens(piece)
        if records and tok < min_tokens and end == total_words:
            # Gabungkan sisa sangat pendek ke chunk terakhir agar tidak jadi fragment yatim
            prev = records[-1]
            merged = f"{prev.text} {piece}".strip()
            prev.text = merged
            prev.token_count = estimate_tokens(merged)
            prev.char_count = len(merged)
            prev.page_end = page_count
            break

        p_start = max(1, int(1 + (start / max(total_words, 1)) * (page_count - 1)))
        p_end = max(p_start, int(1 + (end / max(total_words, 1)) * (page_count - 1)))
        babs = BAB_INLINE_RE.findall(piece)
        pasals = PASAL_INLINE_RE.findall(piece)
        ayats = [f"({m})" for m in AYAT_INLINE_RE.findall(piece)]

        idx = len(records) + 1
        records.append(
            ChunkRecord(
                chunk_id=f"{meta['doc_id']}__fixed_{idx:04d}",
                strategy="fixed",
                chunk_index=idx,
                text=piece,
                token_count=tok,
                char_count=len(piece),
                page_start=p_start,
                page_end=p_end,
                bab=babs[0].upper() if babs else "",
                pasal=pasals[0] if pasals else "",
                ayats=list(dict.fromkeys(ayats)),
                heading_path=" > ".join([x for x in (babs[0].upper() if babs else "", pasals[0] if pasals else "") if x]) or meta["title"],
                level="chunk",
                **meta,
            )
        )
        if end >= total_words:
            break

    return records


# ----------------------------------------------------------------------
# A1-2: Heading-Aware Chunking
# ----------------------------------------------------------------------
def chunk_heading_aware(
    doc: dict[str, Any],
    target_tokens: int = 450,
    max_tokens: int = 650,
    min_tokens: int = 80,
    prepend_heading_context: bool = True,
) -> list[ChunkRecord]:
    sections = doc.get("sections") or []
    if not sections:
        clean = (doc.get("clean_text") or "").strip()
        if not clean:
            return []
        sections = [
            {
                "heading_path": doc.get("title", ""),
                "bab": "",
                "bagian": "",
                "paragraf": "",
                "pasal": "",
                "ayats": [],
                "page_start": 1,
                "page_end": int((doc.get("extraction") or {}).get("page_count", 1) or 1),
                "text": clean,
            }
        ]

    meta = _base_doc_meta(doc)

    # Tahap 1: Gabungkan section kecil (mis. judul BAB standalone) dengan section berikutnya dalam BAB sama
    grouped: list[dict[str, Any]] = []
    for sec in sections:
        txt = (sec.get("text") or "").strip()
        if not txt:
            continue
        sec_tok = estimate_tokens(txt)
        if grouped:
            prev = grouped[-1]
            same_bab = (prev.get("bab", "") == sec.get("bab", ""))
            prev_is_header_only = (not prev.get("pasal")) and estimate_tokens(prev["text"]) < min_tokens
            can_merge_small = (
                same_bab
                and (prev_is_header_only or (estimate_tokens(prev["text"]) < min_tokens and sec_tok < target_tokens))
                and (estimate_tokens(prev["text"]) + sec_tok <= target_tokens)
            )
            if can_merge_small:
                prev["text"] = f"{prev['text']}\n\n{txt}".strip()
                prev["page_end"] = max(prev.get("page_end", 1), sec.get("page_end", 1))
                if sec.get("pasal") and not prev.get("pasal"):
                    prev["pasal"] = sec["pasal"]
                if sec.get("heading_path"):
                    prev["heading_path"] = sec["heading_path"]
                prev["ayats"] = list(dict.fromkeys((prev.get("ayats") or []) + (sec.get("ayats") or [])))
                continue
        grouped.append(dict(sec))

    # Tahap 2: Pecah section yang melampaui max_tokens berdasarkan batas Ayat / paragraf / kalimat
    records: list[ChunkRecord] = []
    for sec in grouped:
        heading_path = sec.get("heading_path") or meta["title"]
        prefix = f"[{meta['title']} | {heading_path}]\n" if prepend_heading_context else ""
        prefix_tok = estimate_tokens(prefix)
        body_budget = max(100, max_tokens - prefix_tok)
        sub_texts = _split_long_text_preserving_units(sec["text"], max_tokens=body_budget, overlap_tokens=32)

        for sub in sub_texts:
            full_text = f"{prefix}{sub}".strip()
            ayats = [f"({m})" for m in AYAT_INLINE_RE.findall(sub)] or list(sec.get("ayats") or [])
            idx = len(records) + 1
            records.append(
                ChunkRecord(
                    chunk_id=f"{meta['doc_id']}__head_{idx:04d}",
                    strategy="heading_aware",
                    chunk_index=idx,
                    text=full_text,
                    token_count=estimate_tokens(full_text),
                    char_count=len(full_text),
                    page_start=int(sec.get("page_start", 1) or 1),
                    page_end=int(sec.get("page_end", 1) or 1),
                    bab=sec.get("bab", ""),
                    bagian=sec.get("bagian", ""),
                    paragraf=sec.get("paragraf", ""),
                    pasal=sec.get("pasal", ""),
                    ayats=list(dict.fromkeys(ayats)),
                    heading_path=heading_path,
                    level="chunk",
                    **meta,
                )
            )

    return records


# ----------------------------------------------------------------------
# A1-3: Hierarchical Chunking (Parent-Child)
# ----------------------------------------------------------------------
def chunk_hierarchical(
    doc: dict[str, Any],
    parent_max_tokens: int = 1100,
    parent_min_tokens: int = 200,
    child_target_tokens: int = 250,
    child_max_tokens: int = 320,
    child_overlap_tokens: int = 40,
    prepend_heading_context: bool = True,
) -> tuple[list[ChunkRecord], list[ChunkRecord]]:
    """Kembalikan (child_chunks, parent_chunks) yang saling terhubung via parent_id & child_ids."""
    sections = doc.get("sections") or []
    if not sections:
        clean = (doc.get("clean_text") or "").strip()
        if not clean:
            return [], []
        sections = [
            {
                "heading_path": doc.get("title", ""),
                "bab": "",
                "bagian": "",
                "paragraf": "",
                "pasal": "",
                "ayats": [],
                "page_start": 1,
                "page_end": int((doc.get("extraction") or {}).get("page_count", 1) or 1),
                "text": clean,
            }
        ]

    meta = _base_doc_meta(doc)

    # Tahap 1: Bentuk Parent Blocks (mengelompokkan Pasal/section dalam BAB yang sama hingga parent_max_tokens)
    parent_buckets: list[dict[str, Any]] = []
    for sec in sections:
        txt = (sec.get("text") or "").strip()
        if not txt:
            continue
        sec_tok = estimate_tokens(txt)
        if parent_buckets:
            cur = parent_buckets[-1]
            same_bab = cur.get("bab", "") == sec.get("bab", "")
            cur_tok = estimate_tokens(cur["text"])
            if same_bab and (cur_tok + sec_tok <= parent_max_tokens or cur_tok < parent_min_tokens and cur_tok + sec_tok <= int(parent_max_tokens * 1.15)):
                cur["text"] = f"{cur['text']}\n\n{txt}".strip()
                cur["page_end"] = max(cur.get("page_end", 1), sec.get("page_end", 1))
                if sec.get("pasal"):
                    cur["pasals"].append(sec["pasal"])
                cur["ayats"] = list(dict.fromkeys(cur["ayats"] + (sec.get("ayats") or [])))
                continue
        parent_buckets.append(
            {
                "bab": sec.get("bab", ""),
                "bagian": sec.get("bagian", ""),
                "paragraf": sec.get("paragraf", ""),
                "pasals": [sec["pasal"]] if sec.get("pasal") else [],
                "ayats": list(sec.get("ayats") or []),
                "heading_path": sec.get("heading_path") or meta["title"],
                "page_start": int(sec.get("page_start", 1) or 1),
                "page_end": int(sec.get("page_end", 1) or 1),
                "text": txt,
            }
        )

    parents: list[ChunkRecord] = []
    children: list[ChunkRecord] = []

    for bucket in parent_buckets:
        pasal_range = ""
        if len(bucket["pasals"]) == 1:
            pasal_range = bucket["pasals"][0]
        elif len(bucket["pasals"]) > 1:
            pasal_range = f"{bucket['pasals'][0]} - {bucket['pasals'][-1]}"

        heading_parts = [p for p in (bucket["bab"], bucket["bagian"], pasal_range) if p]
        parent_heading = " > ".join(heading_parts) if heading_parts else bucket["heading_path"]
        parent_prefix = f"[{meta['title']} | {parent_heading}]\n" if prepend_heading_context else ""
        parent_body_budget = max(250, parent_max_tokens - estimate_tokens(parent_prefix))

        parent_splits = _split_long_text_preserving_units(
            bucket["text"],
            max_tokens=parent_body_budget,
            overlap_tokens=64,
        )

        for p_body in parent_splits:
            p_idx = len(parents) + 1
            parent_id = f"{meta['doc_id']}__hier_p_{p_idx:04d}"
            parent_text = f"{parent_prefix}{p_body}".strip()
            child_ids_for_parent: list[str] = []

            # Tahap 2: Pecah setiap Parent menjadi Child chunks presisi tinggi
            child_prefix = f"[{meta['title']} | {parent_heading}]\n" if prepend_heading_context else ""
            child_body_budget = max(80, child_max_tokens - estimate_tokens(child_prefix))
            child_splits = _split_long_text_preserving_units(
                p_body,
                max_tokens=min(child_body_budget, max(120, child_target_tokens)),
                overlap_tokens=child_overlap_tokens,
            )

            for c_body in child_splits:
                c_idx = len(children) + 1
                child_id = f"{meta['doc_id']}__hier_c_{c_idx:04d}"
                child_text = f"{child_prefix}{c_body}".strip()
                c_pasals = PASAL_INLINE_RE.findall(c_body)
                c_ayats = [f"({m})" for m in AYAT_INLINE_RE.findall(c_body)]
                child_ids_for_parent.append(child_id)

                children.append(
                    ChunkRecord(
                        chunk_id=child_id,
                        strategy="hierarchical",
                        chunk_index=c_idx,
                        text=child_text,
                        token_count=estimate_tokens(child_text),
                        char_count=len(child_text),
                        page_start=bucket["page_start"],
                        page_end=bucket["page_end"],
                        bab=bucket["bab"],
                        bagian=bucket["bagian"],
                        paragraf=bucket["paragraf"],
                        pasal=c_pasals[0] if c_pasals else pasal_range,
                        ayats=list(dict.fromkeys(c_ayats)),
                        heading_path=parent_heading,
                        level="child",
                        parent_id=parent_id,
                        **meta,
                    )
                )

            parents.append(
                ChunkRecord(
                    chunk_id=parent_id,
                    strategy="hierarchical",
                    chunk_index=p_idx,
                    text=parent_text,
                    token_count=estimate_tokens(parent_text),
                    char_count=len(parent_text),
                    page_start=bucket["page_start"],
                    page_end=bucket["page_end"],
                    bab=bucket["bab"],
                    bagian=bucket["bagian"],
                    paragraf=bucket["paragraf"],
                    pasal=pasal_range,
                    ayats=bucket["ayats"],
                    heading_path=parent_heading,
                    level="parent",
                    parent_id=None,
                    child_ids=child_ids_for_parent,
                    **meta,
                )
            )

    return children, parents


def _write_jsonl(path: Path, records: list[ChunkRecord]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    return path.stat().st_size


def _compute_stats(records: list[ChunkRecord], file_size_bytes: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    tokens = sorted(r.token_count for r in records)
    n = len(tokens)
    stats: dict[str, Any] = {
        "total_chunks": n,
        "unique_docs": len({r.doc_id for r in records}),
        "jsonl_size_mb": round(file_size_bytes / (1024 * 1024), 3),
        "avg_tokens": round(sum(tokens) / n, 2) if n else 0.0,
        "median_tokens": tokens[n // 2] if n else 0,
        "p95_tokens": tokens[int(0.95 * (n - 1))] if n else 0,
        "min_tokens": tokens[0] if n else 0,
        "max_tokens": tokens[-1] if n else 0,
        "chunks_with_bab_or_pasal": sum(1 for r in records if r.bab or r.pasal),
        "chunks_with_pasal": sum(1 for r in records if r.pasal),
    }
    if extra:
        stats.update(extra)
    return stats


def run_all_chunkers(config_path: Path | str = "configs/chunking_a1.yaml") -> dict[str, Any]:
    """Jalankan A1-1, A1-2, dan A1-3 atas korpus teks hasil ekstraksi yang sama."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    corpus_dir = Path(cfg["corpus_dir"])
    doc_files = sorted(
        p for p in corpus_dir.glob("*.json") if p.name != "extraction_summary.json"
    )
    LOGGER.info("Memuat %d dokumen terekstrak dari %s ...", len(doc_files), corpus_dir)
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in doc_files]

    strategies = cfg["strategies"]
    summary: dict[str, Any] = {"corpus_docs": len(docs), "strategies": {}}

    # A1-1: Fixed
    f_cfg = strategies["fixed"]
    fixed_chunks: list[ChunkRecord] = []
    for d in docs:
        fixed_chunks.extend(
            chunk_fixed(
                d,
                chunk_size_tokens=f_cfg["chunk_size_tokens"],
                overlap_tokens=f_cfg["overlap_tokens"],
                min_tokens=f_cfg.get("min_tokens", 40),
            )
        )
    f_dir = Path(f_cfg["output_dir"])
    f_bytes = _write_jsonl(f_dir / "chunks.jsonl", fixed_chunks)
    f_stats = _compute_stats(fixed_chunks, f_bytes, {"id": f_cfg["id"], "strategy": "fixed"})
    (f_dir / "stats.json").write_text(json.dumps(f_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["strategies"]["fixed"] = f_stats
    LOGGER.info("A1-1 fixed: %d chunks (avg %.1f tok, %.2f MB)", f_stats["total_chunks"], f_stats["avg_tokens"], f_stats["jsonl_size_mb"])

    # A1-2: Heading-Aware
    h_cfg = strategies["heading_aware"]
    head_chunks: list[ChunkRecord] = []
    for d in docs:
        head_chunks.extend(
            chunk_heading_aware(
                d,
                target_tokens=h_cfg["target_tokens"],
                max_tokens=h_cfg["max_tokens"],
                min_tokens=h_cfg["min_tokens"],
                prepend_heading_context=h_cfg.get("prepend_heading_context", True),
            )
        )
    h_dir = Path(h_cfg["output_dir"])
    h_bytes = _write_jsonl(h_dir / "chunks.jsonl", head_chunks)
    h_stats = _compute_stats(head_chunks, h_bytes, {"id": h_cfg["id"], "strategy": "heading_aware"})
    (h_dir / "stats.json").write_text(json.dumps(h_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["strategies"]["heading_aware"] = h_stats
    LOGGER.info("A1-2 heading_aware: %d chunks (avg %.1f tok, %.2f MB)", h_stats["total_chunks"], h_stats["avg_tokens"], h_stats["jsonl_size_mb"])

    # A1-3: Hierarchical
    r_cfg = strategies["hierarchical"]
    hier_children: list[ChunkRecord] = []
    hier_parents: list[ChunkRecord] = []
    for d in docs:
        ch, pa = chunk_hierarchical(
            d,
            parent_max_tokens=r_cfg["parent_max_tokens"],
            parent_min_tokens=r_cfg["parent_min_tokens"],
            child_target_tokens=r_cfg["child_target_tokens"],
            child_max_tokens=r_cfg["child_max_tokens"],
            child_overlap_tokens=r_cfg["child_overlap_tokens"],
            prepend_heading_context=r_cfg.get("prepend_heading_context", True),
        )
        hier_children.extend(ch)
        hier_parents.extend(pa)
    r_dir = Path(r_cfg["output_dir"])
    c_bytes = _write_jsonl(r_dir / "chunks.jsonl", hier_children)
    p_bytes = _write_jsonl(r_dir / "parents.jsonl", hier_parents)
    parent_tokens = [p.token_count for p in hier_parents]
    r_stats = _compute_stats(
        hier_children,
        c_bytes + p_bytes,
        {
            "id": r_cfg["id"],
            "strategy": "hierarchical",
            "child_chunks": len(hier_children),
            "parent_chunks": len(hier_parents),
            "children_jsonl_size_mb": round(c_bytes / (1024 * 1024), 3),
            "parents_jsonl_size_mb": round(p_bytes / (1024 * 1024), 3),
            "avg_parent_tokens": round(sum(parent_tokens) / len(parent_tokens), 2) if parent_tokens else 0.0,
            "avg_children_per_parent": round(len(hier_children) / max(len(hier_parents), 1), 2),
        },
    )
    (r_dir / "stats.json").write_text(json.dumps(r_stats, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["strategies"]["hierarchical"] = r_stats
    LOGGER.info(
        "A1-3 hierarchical: %d children + %d parents (avg child %.1f tok, avg parent %.1f tok, %.2f MB total)",
        r_stats["child_chunks"],
        r_stats["parent_chunks"],
        r_stats["avg_tokens"],
        r_stats["avg_parent_tokens"],
        r_stats["jsonl_size_mb"],
    )

    return summary


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tahap 2 — Eksperimen A1 Chunking (Fixed, Heading-Aware, Hierarchical)")
    parser.add_argument("--config", default="configs/chunking_a1.yaml")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    summary = run_all_chunkers(args.config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
