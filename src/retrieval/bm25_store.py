"""Keyword search store berbasis BM25 (rank_bm25) untuk Eksperimen A1 & A2."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi


TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize_id(text: str) -> list[str]:
    """Tokenisasi ringan case-insensitive untuk Bahasa Indonesia & istilah hukum PKB."""
    return TOKEN_RE.findall(text.lower())


class BM25Store:
    """Wrapper BM25Okapi dengan serialisasi ke disk dan dukungan lookup parent hierarchical."""

    def __init__(
        self,
        bm25: BM25Okapi,
        chunk_ids: list[str],
        metadata: list[dict[str, Any]],
        parents: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.bm25 = bm25
        self.chunk_ids = chunk_ids
        self.metadata = metadata
        self.parents = parents or {}

    @classmethod
    def build_from_jsonl(
        cls,
        chunks_jsonl: Path | str,
        parents_jsonl: Path | str | None = None,
    ) -> "BM25Store":
        chunks_path = Path(chunks_jsonl)
        chunk_ids: list[str] = []
        metadata: list[dict[str, Any]] = []
        tokenized_corpus: list[list[str]] = []

        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                chunk_ids.append(rec["chunk_id"])
                metadata.append(rec)
                # Gabungkan judul + heading_path + teks agar pencarian pasal/dokumen akurat
                searchable = f"{rec.get('title', '')} {rec.get('heading_path', '')} {rec.get('text', '')}"
                tokenized_corpus.append(tokenize_id(searchable))

        parents_map: dict[str, dict[str, Any]] = {}
        if parents_jsonl and Path(parents_jsonl).is_file():
            with Path(parents_jsonl).open("r", encoding="utf-8") as pf:
                for line in pf:
                    if not line.strip():
                        continue
                    prec = json.loads(line)
                    parents_map[prec["chunk_id"]] = prec

        bm25 = BM25Okapi(tokenized_corpus)
        return cls(bm25=bm25, chunk_ids=chunk_ids, metadata=metadata, parents=parents_map)

    def save(self, index_path: Path | str) -> int:
        out = Path(index_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as f:
            pickle.dump(
                {
                    "bm25": self.bm25,
                    "chunk_ids": self.chunk_ids,
                    "metadata": self.metadata,
                    "parents": self.parents,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        return out.stat().st_size

    @classmethod
    def load(cls, index_path: Path | str) -> "BM25Store":
        with Path(index_path).open("rb") as f:
            payload = pickle.load(f)
        return cls(
            bm25=payload["bm25"],
            chunk_ids=payload["chunk_ids"],
            metadata=payload["metadata"],
            parents=payload.get("parents", {}),
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
        expand_parent: bool = False,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        q_tokens = tokenize_id(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results: list[dict[str, Any]] = []
        seen_parents: set[str] = set()

        for idx in ranked_indices:
            if len(results) >= top_k:
                break
            rec = self.metadata[idx]
            if filters:
                skip = False
                for fk, fv in filters.items():
                    if fv is not None and rec.get(fk) != fv:
                        skip = True
                        break
                if skip:
                    continue

            item = dict(rec)
            item["score"] = float(scores[idx])
            if expand_parent and rec.get("parent_id") and rec["parent_id"] in self.parents:
                pid = rec["parent_id"]
                if pid in seen_parents:
                    continue
                seen_parents.add(pid)
                parent_rec = self.parents[pid]
                item["expanded_parent_id"] = pid
                item["expanded_text"] = parent_rec["text"]
                item["expanded_token_count"] = parent_rec["token_count"]
            results.append(item)

        return results
