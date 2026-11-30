"""Wrapper model embedding multilingual (multilingual-e5 / BGE-M3) untuk Dense & Hybrid Retrieval."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


LOGGER = logging.getLogger("pkb_jatim.embedder")


class MultilingualEmbedder:
    """Config-driven wrapper SentenceTransformer dengan dukungan prefix E5 dan normalisasi L2."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
        normalize_embeddings: bool = True,
        max_seq_length: int = 512,
        batch_size: int = 64,
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size

        # Prefix E5 hanya wajib untuk keluarga E5; untuk BGE-M3 bisa kosong via config
        if "e5" in model_name.lower():
            self.query_prefix = query_prefix
            self.passage_prefix = passage_prefix
        else:
            self.query_prefix = query_prefix if query_prefix != "query: " else ""
            self.passage_prefix = passage_prefix if passage_prefix != "passage: " else ""

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        LOGGER.info("Memuat embedding model %s pada device=%s ...", self.model_name, self.device)
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.model.max_seq_length = self.max_seq_length
        dim_fn = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dimension = int(dim_fn())
        LOGGER.info("Embedding model siap: %s (dim=%d, max_seq=%d)", self.model_name, self.dimension, self.max_seq_length)

    def encode_passages(self, texts: Sequence[str], show_progress_bar: bool = False) -> np.ndarray:
        """Encode daftar chunk/passage menjadi matriks float32 (N, dim)."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        prefixed = [f"{self.passage_prefix}{t}" if self.passage_prefix else t for t in texts]
        vecs = self.model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode satu query menjadi vektor float32 (1, dim)."""
        prefixed = f"{self.query_prefix}{query}" if self.query_prefix else query
        vec = self.model.encode(
            [prefixed],
            batch_size=1,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vec, dtype=np.float32)
