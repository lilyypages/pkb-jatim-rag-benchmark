"""Pydantic v2 output contracts untuk seluruh sistem B0–B6, verifier (A3), planner (A6), dan tools (B6/A5)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class Citation(BaseModel):
    """Sitasi terstruktur ke dokumen & pasal/chunk sumber."""

    chunk_id: str | None = None
    doc_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    pasal_or_section: str = ""
    validity_status: str = "perlu_verifikasi"
    score: float | None = None


class ToolCallTrace(BaseModel):
    """Rekaman eksekusi atau pemblokiran guardrail terhadap satu tool call."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    allowed: bool = True
    blocked_reason: str | None = None
    output: dict[str, Any] | None = None
    latency_ms: float = 0.0


class VerifierResult(BaseModel):
    """Hasil pemeriksaan dukungan evidence & bounded repair (Eksperimen A3)."""

    enabled: bool = False
    evidence_sufficiency_score: float = Field(default=0.0, ge=0.0, le=1.0)
    is_supported: bool = True
    unsupported_claims: list[str] = Field(default_factory=list)
    repaired: bool = False
    repair_steps_used: int = 0
    notes: str = ""


class QueryPlan(BaseModel):
    """Rencana adaptive retrieval dari Query Planner (B4 / A6)."""

    original_query: str
    category: Literal[
        "easy",
        "procedural",
        "multi_hop",
        "temporal",
        "conflict",
        "calculation",
        "unanswerable",
    ] = "easy"
    rewritten_query: str
    sub_queries: list[str] = Field(default_factory=list)
    include_revoked: bool = False
    needs_tools: bool = False
    recommended_method: Literal["dense", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    recommended_top_k: int = 6
    filters: dict[str, Any] | None = None
    abstain_precheck: bool = False
    abstain_precheck_reason: str | None = None


class UsageStats(BaseModel):
    """Pencatatan resource: token, latensi, dan estimasi biaya per permintaan."""

    model_name: str = ""
    backend: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class RAGResponse(BaseModel):
    """Kontrak keluaran JSON standar untuk seluruh sistem RAG PKB Jawa Timur."""

    system_id: str
    query: str
    answer: str = Field(..., min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    valid_time: str = Field(default="Tidak ditentukan")
    abstain: bool = False
    abstain_reason: str | None = None
    schema_valid: bool = True
    query_plan: QueryPlan | None = None
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    verifier: VerifierResult | None = None
    usage: UsageStats = Field(default_factory=UsageStats)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    context_tokens: int = 0
    trace_id: str | None = None

    @model_validator(mode="after")
    def _validate_abstain_consistency(self) -> "RAGResponse":
        if self.abstain and not self.abstain_reason:
            self.abstain_reason = "Bukti dokumen tidak mencukupi atau pertanyaan di luar cakupan."
        return self
