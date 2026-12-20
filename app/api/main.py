"""Backend FastAPI Tahap 7 — Aplikasi RAG Regulasi & Layanan PKB Jawa Timur.

Menjalankan:
    uvicorn app.api.main:app --reload --port 8000
Lalu buka browser di:
    http://localhost:8000
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.api.fallback import run_with_graceful_fallback
from app.api.middleware import RequestObservabilityMiddleware, TraceStore
from src.rag.pipelines import RAGSystemPipeline, build_pipeline_from_yaml
from src.rag.tools import PKBToolRegistry


LOGGER = logging.getLogger("pkb_jatim.api")
UI_DIR = Path("app/ui")
PROD_CFG_PATH = Path("configs/production_selected.yaml")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1200, description="Pertanyaan pengguna terkait PKB/BBNKB/Opsen Jawa Timur")
    fast_mode: bool = Field(
        default=True,
        description="Gunakan Hybrid RRF cepat (~92 ms di CPU) tanpa cross-encoder reranker agar respons interaktif lebih cepat.",
    )


class PKBCalcRequest(BaseModel):
    njkb: float = Field(..., gt=0, description="Nilai Jual Kendaraan Bermotor (Rupiah)")
    ownership_order: int = Field(default=1, ge=1, le=5, description="Urutan kepemilikan kendaraan (1 s.d. 5)")
    bobot: float = Field(default=1.0, gt=0, le=3.0, description="Koefisien bobot kendaraan (default 1.0)")
    wheels: int = Field(default=4, ge=2, le=12, description="Jumlah roda kendaraan (2/3/4)")
    cylinder_cc: int = Field(default=1500, ge=50, description="Kapasitas silinder mesin (cc)")
    is_public_transport: bool = Field(default=False, description="Angkutan umum/ambulans/sosial (tarif 0,5%)")


class BBNKBCalcRequest(BaseModel):
    njkb: float = Field(..., gt=0, description="Nilai Jual Kendaraan Bermotor (Rupiah)")
    is_first_hand: bool = Field(default=True, description="True = kendaraan baru (12%), False = balik nama bekas (0%)")


class AppState:
    def __init__(self) -> None:
        self.prod_cfg: dict[str, Any] = yaml.safe_load(PROD_CFG_PATH.read_text(encoding="utf-8"))
        runtime_cfg = self.prod_cfg.get("runtime") or {}
        self.backend: str = os.getenv("PKB_APP_BACKEND") or runtime_cfg.get("default_backend", "ollama")
        self.ollama_base_url: str = os.getenv("OLLAMA_BASE_URL") or runtime_cfg.get("ollama_base_url", "http://localhost:11434/v1")
        self.ollama_model: str = runtime_cfg.get("ollama_model", "qwen2.5:1.5b")
        self.fast_retrieval_method: str = runtime_cfg.get("fast_retrieval_method", "hybrid")
        self.allow_fallback: bool = bool(runtime_cfg.get("enable_extractive_fallback_when_llm_offline", True))
        self.trace_store = TraceStore(runtime_cfg.get("trace_log_path", "app/demo_artifacts/api_traces.jsonl"))
        self.tools = PKBToolRegistry()
        self._pipeline: RAGSystemPipeline | None = None

    def get_pipeline(self) -> RAGSystemPipeline:
        if self._pipeline is None:
            sys_yaml = self.prod_cfg.get("system_config_path", "configs/systems/b6_agentic_guarded.yaml")
            overrides = self.prod_cfg.get("overrides") or {}
            LOGGER.info("Memuat pipeline produksi '%s' (backend=%s) ...", sys_yaml, self.backend)
            self._pipeline = build_pipeline_from_yaml(
                system_yaml_path=sys_yaml,
                overrides=overrides,
                backend_override=self.backend,
            )
            if self.backend == "ollama" and self.ollama_model:
                # Jika model target (mis. qwen2.5:3b) sedang diunduh, pakai sementara qwen2.5:1.5b jika tersedia
                status = self.check_ollama()
                chosen = self.ollama_model
                if status.get("online") and not status.get("model_installed"):
                    avail = status.get("available_models") or []
                    if any("qwen2.5:1.5b" in m for m in avail):
                        chosen = "qwen2.5:1.5b"
                self._pipeline.llm.ollama_model = chosen
                self._pipeline.llm._active_model_label = chosen
        return self._pipeline

    def check_ollama(self) -> dict[str, Any]:
        if self.backend != "ollama":
            return {"online": True, "backend": self.backend, "model": self.ollama_model, "model_installed": True}
        tags_url = self.ollama_base_url.replace("/v1", "").rstrip("/") + "/api/tags"
        try:
            r = requests.get(tags_url, timeout=1.5)
            r.raise_for_status()
            models = [m.get("name", "") for m in (r.json().get("models") or [])]
            installed = any(self.ollama_model in name for name in models)
            return {"online": True, "backend": "ollama", "model": self.ollama_model, "model_installed": installed, "installed_models": models}
        except Exception:
            return {"online": False, "backend": "ollama", "model": self.ollama_model, "model_installed": False, "installed_models": []}


def create_app(backend_override: str | None = None) -> FastAPI:
    if backend_override:
        os.environ["PKB_APP_BACKEND"] = backend_override

    state = AppState()
    app = FastAPI(
        title="Asisten Regulasi & Layanan PKB Jawa Timur",
        description="Aplikasi RAG Tahap 7 berbasis B6 Guarded Agentic RAG (Perda Jatim 8/2023, Perda 3/2026, UU HKPD 1/2022, & Bapenda Jatim).",
        version="1.0.0",
    )
    app.state.pkb = state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestObservabilityMiddleware)

    if UI_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        index_file = UI_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="UI index.html belum tersedia.")
        return FileResponse(index_file)

    @app.get("/health")
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        ollama_status = state.check_ollama()
        index_ok = Path("data/indexes/heading_aware/faiss.index").is_file()
        return {
            "status": "ok",
            "selected_system": state.prod_cfg.get("selected_system", "b6_agentic_guarded"),
            "backend": state.backend,
            "faiss_index_ready": index_ok,
            "ollama": ollama_status,
            "fallback_enabled": state.allow_fallback,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    @app.post("/query")
    @app.post("/api/query")
    def query_rag(req: QueryRequest) -> dict[str, Any]:
        pipe = state.get_pipeline()
        resp, trace, fallback_used = run_with_graceful_fallback(
            pipeline=pipe,
            query=req.query.strip(),
            fast_mode=req.fast_mode,
            fast_method=state.fast_retrieval_method,
            allow_extractive_fallback=state.allow_fallback,
        )
        trace_record = {
            "trace_id": resp.trace_id,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "system_id": resp.system_id,
            "query": req.query.strip(),
            "fast_mode": req.fast_mode,
            "fallback_used": fallback_used,
            "abstain": resp.abstain,
            "num_citations": len(resp.citations),
            "num_tools": len(resp.tool_calls),
            "tools": [t.tool_name for t in resp.tool_calls],
            "sufficiency": resp.verifier.evidence_sufficiency_score if resp.verifier else None,
            "total_duration_ms": trace.get("total_duration_ms", 0.0),
            "spans": trace.get("spans", []),
        }
        state.trace_store.record(trace_record)
        return {
            "response": resp.model_dump(),
            "trace": trace,
            "fallback_used": fallback_used,
        }

    @app.post("/api/calculator/pkb")
    def calc_pkb(req: PKBCalcRequest) -> dict[str, Any]:
        try:
            return state.tools.estimate_pkb_opsen(
                njkb=req.njkb,
                ownership_order=req.ownership_order,
                bobot=req.bobot,
                vehicle_category="angkutan_umum" if req.is_public_transport else "pribadi",
                cylinder_cc=req.cylinder_cc,
                wheels=req.wheels,
                include_opsen=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calculator/bbnkb")
    def calc_bbnkb(req: BBNKBCalcRequest) -> dict[str, Any]:
        try:
            return state.tools.estimate_bbnkb_opsen(
                njkb=req.njkb,
                penyerahan_ke=1 if req.is_first_hand else 2,
                include_opsen=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/regulations/status")
    def regulation_status(q: str) -> dict[str, Any]:
        try:
            return state.tools.check_regulation_status(q)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/traces")
    @app.get("/api/traces")
    def get_traces(limit: int = 30) -> dict[str, Any]:
        return {"traces": state.trace_store.recent(limit=max(1, min(limit, 100)))}

    return app


app = create_app()
