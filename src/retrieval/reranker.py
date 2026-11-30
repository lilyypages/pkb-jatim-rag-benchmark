"""Cross-encoder multilingual reranker untuk Hybrid+Rerank (A2-4, B3–B6)."""

from __future__ import annotations

import logging
from typing import Any

import torch
from sentence_transformers import CrossEncoder


LOGGER = logging.getLogger("pkb_jatim.reranker")


class MultilingualReranker:
    """Wrapper CrossEncoder multilingual dengan batching dan fallback aman."""

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        max_length: int = 512,
        batch_size: int = 16,
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        LOGGER.info("Memuat cross-encoder reranker %s pada device=%s ...", self.model_name, self.device)
        self.model = CrossEncoder(
            self.model_name,
            max_length=self.max_length,
            device=self.device,
        )
        LOGGER.info("Cross-encoder reranker siap: %s", self.model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 10,
        use_expanded_text: bool = False,
    ) -> list[dict[str, Any]]:
        """Skor ulang daftar kandidat (query, passage) dan kembalikan top_k teratas."""
        if not candidates:
            return []

        pairs: list[tuple[str, str]] = []
        for cand in candidates:
            passage = (
                cand.get("expanded_text")
                if use_expanded_text and cand.get("expanded_text")
                else cand.get("text", "")
            )
            pairs.append((query, passage))

        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        scored: list[dict[str, Any]] = []
        for cand, s in zip(candidates, scores):
            item = dict(cand)
            item["pre_rerank_score"] = item.get("score", 0.0)
            item["rerank_score"] = float(s)
            item["score"] = float(s)
            scored.append(item)

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]
