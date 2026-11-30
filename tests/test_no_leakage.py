"""Pengujian anti-leakage & integritas benchmark (Tahap 5):
- Memastikan split_manifest.sha256 valid (0 error)
- Memastikan ID & teks test_locked.jsonl tidak bocor ke train.jsonl, dev.jsonl, atau prompts/
- Memastikan tidak ada near-duplicate (cosine >= 0.85) antara train dan test_locked
- Memastikan seluruh qrels merujuk ke doc_id resmi di source_register.csv
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.observability.hashing import verify_sha256_manifest


BM_DIR = Path("data/benchmark")
SPLITS_DIR = BM_DIR / "splits"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def test_split_manifest_sha256_valid() -> None:
    ok, errors = verify_sha256_manifest(BM_DIR / "split_manifest.sha256", base_dir=BM_DIR)
    assert ok, f"split_manifest.sha256 invalid: {errors}"


def test_splits_disjoint_and_complete() -> None:
    all_q = _load_jsonl(BM_DIR / "queries_all.jsonl")
    train_q = _load_jsonl(SPLITS_DIR / "train.jsonl")
    dev_q = _load_jsonl(SPLITS_DIR / "dev.jsonl")
    test_q = _load_jsonl(SPLITS_DIR / "test_locked.jsonl")

    assert len(all_q) >= 100
    assert len(train_q) + len(dev_q) + len(test_q) == len(all_q)

    tr_ids = {q["qid"] for q in train_q}
    dv_ids = {q["qid"] for q in dev_q}
    te_ids = {q["qid"] for q in test_q}
    assert tr_ids.isdisjoint(dv_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert dv_ids.isdisjoint(te_ids)

    tr_txt = {_norm(q["query"]) for q in train_q}
    dv_txt = {_norm(q["query"]) for q in dev_q}
    te_txt = {_norm(q["query"]) for q in test_q}
    assert tr_txt.isdisjoint(te_txt)
    assert dv_txt.isdisjoint(te_txt)
    assert tr_txt.isdisjoint(dv_txt)


def test_no_near_duplicate_leakage_between_train_and_test_locked() -> None:
    train_q = _load_jsonl(SPLITS_DIR / "train.jsonl")
    test_q = _load_jsonl(SPLITS_DIR / "test_locked.jsonl")

    tr_texts = [_norm(q["query"]) for q in train_q]
    te_texts = [_norm(q["query"]) for q in test_q]
    vec = TfidfVectorizer(ngram_range=(1, 2))
    mat = vec.fit_transform(tr_texts + te_texts)
    sim = cosine_similarity(mat[: len(tr_texts)], mat[len(tr_texts) :])
    max_cross_sim = float(sim.max())
    assert max_cross_sim < 0.85, f"Potential near-duplicate leakage detected: cosine={max_cross_sim:.4f}"


def test_no_test_locked_query_in_prompts() -> None:
    test_q = _load_jsonl(SPLITS_DIR / "test_locked.jsonl")
    prompt_corpus = "\n".join(
        p.read_text(encoding="utf-8") for p in Path("prompts").glob("*.txt")
    )
    prompt_norm = _norm(prompt_corpus)
    for q in test_q:
        assert q["qid"] not in prompt_corpus, f"test_locked qid leaked into prompts/: {q['qid']}"
        assert _norm(q["query"]) not in prompt_norm, f"test_locked query leaked into prompts/: {q['qid']}"


def test_qrels_reference_valid_corpus_docs() -> None:
    qrels = _load_jsonl(BM_DIR / "qrels.jsonl")
    all_qids = {q["qid"] for q in _load_jsonl(BM_DIR / "queries_all.jsonl")}
    reg_doc_ids = {
        row["doc_id"]
        for row in csv.DictReader(Path("data/raw/source_register.csv").open(encoding="utf-8"))
    }
    qrel_qids = set()
    for row in qrels:
        qrel_qids.add(row["qid"])
        if row["unanswerable"]:
            assert row["doc_id"] is None
            assert row["rel_level"] == 0
        else:
            assert row["doc_id"] in reg_doc_ids, f"Invalid doc_id in qrels: {row['doc_id']}"
            assert row["passage_id"], f"Missing passage_id in qrels: {row['qrels_id']}"
            assert row["rel_level"] in (1, 2, 3)

    assert qrel_qids == all_qids, "Every query in queries_all.jsonl must have at least one qrels entry"
