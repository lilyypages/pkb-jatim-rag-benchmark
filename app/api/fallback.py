"""Mekanisme fallback graceful untuk Tahap 7 jika Ollama/LLM offline, timeout, atau reranker lambat."""

from __future__ import annotations

import logging
import time
from typing import Any

from src.observability.tracer import RequestTracer
from src.rag.pipelines import RAGSystemPipeline
from src.rag.schemas import Citation, RAGResponse, ToolCallTrace, UsageStats, VerifierResult


LOGGER = logging.getLogger("pkb_jatim.api.fallback")


def _build_extractive_fallback(
    pipeline: RAGSystemPipeline,
    query: str,
    fast_method: str = "hybrid",
    error_note: str = "",
) -> tuple[RAGResponse, dict[str, Any]]:
    """Fallback deterministik berbasis Guardrails + Hybrid Retrieval + Tools tanpa crash saat LLM offline."""
    tracer = RequestTracer(system_id=f"{pipeline.system_id}_fallback", query=query)

    # 1. Input Guardrail tetap wajib aktif!
    with tracer.span("input_guardrail") as sp:
        g_ok, g_reason = pipeline.guardrails.check_query(query)
        sp.details = {"allowed": g_ok, "reason": g_reason}

    if not g_ok:
        trace_dict = tracer.finish()
        return (
            RAGResponse(
                system_id=pipeline.system_id,
                query=query,
                answer=f"Maaf, saya tidak dapat memproses permintaan ini. {g_reason}",
                citations=[],
                valid_time="Tidak berlaku (guardrail abstain)",
                abstain=True,
                abstain_reason=g_reason,
                schema_valid=True,
                usage=UsageStats(model_name="guardrail_offline_fallback", backend="fallback"),
                trace_id=tracer.trace_id,
            ),
            trace_dict,
        )

    # 2. Query Planner + Adaptive Retrieval cepat (hybrid 92 ms)
    plan = pipeline.planner.plan(query) if pipeline.planner else None
    if plan and plan.abstain_precheck:
        trace_dict = tracer.finish()
        return (
            RAGResponse(
                system_id=pipeline.system_id,
                query=query,
                answer=f"Maaf, saya tidak dapat menjawab pertanyaan ini. {plan.abstain_precheck_reason}",
                citations=[],
                valid_time="Tidak berlaku (abstain)",
                abstain=True,
                abstain_reason=plan.abstain_precheck_reason,
                schema_valid=True,
                query_plan=plan,
                usage=UsageStats(model_name="planner_offline_fallback", backend="fallback"),
                trace_id=tracer.trace_id,
            ),
            trace_dict,
        )

    retrieved: list[dict[str, Any]] = []
    if pipeline.retriever is not None:
        with tracer.span("fallback_retrieval") as sp:
            q_search = plan.rewritten_query if plan else query
            retrieved = pipeline.retriever.retrieve(
                q_search,
                method=fast_method,
                top_k=5,
                filters=plan.filters if plan else None,
            )
            sp.details = {"method": fast_method, "num_chunks": len(retrieved)}

    # 3. Tool Calling deterministik tetap berjalan (kalkulator PKB/BBNKB & cek status)
    tool_calls: list[ToolCallTrace] = []
    if pipeline.use_tools and pipeline.tool_registry is not None:
        with tracer.span("tool_execution") as sp:
            tool_calls = pipeline._execute_tools(query, plan)
            sp.details = {"num_calls": len(tool_calls), "tools": [t.tool_name for t in tool_calls]}

    citations = [
        Citation(
            chunk_id=c["chunk_id"],
            doc_id=c["doc_id"],
            title=c.get("title", ""),
            pasal_or_section=c.get("pasal") or c.get("heading_path") or "",
            validity_status=c.get("validity_status", "perlu_verifikasi"),
            score=c.get("score"),
        )
        for c in retrieved[:3]
    ]

    # Susun jawaban ekstraktif yang jelas & jujur
    parts: list[str] = []
    for tc in tool_calls:
        if tc.allowed and isinstance(tc.output, dict):
            if tc.tool_name == "estimate_pkb_opsen" and "total_pkb_dan_opsen_rp" in tc.output:
                o = tc.output
                parts.append(
                    f"Estimasi PKB & Opsen (kalkulator terverifikasi): Pokok PKB Rp {o['pokok_pkb_rp']:,.0f} "
                    f"(tarif {o['tarif_pkb_persen']}%) + Opsen PKB 66% Rp {o['opsen_pkb_rp']:,.0f} = "
                    f"Total Rp {o['total_pkb_dan_opsen_rp']:,.0f} ({o.get('basis_hukum', '')})."
                )
            elif tc.tool_name == "estimate_bbnkb_opsen" and "total_bbnkb_dan_opsen_rp" in tc.output:
                o = tc.output
                parts.append(
                    f"Estimasi BBNKB & Opsen: Pokok BBNKB Rp {o['pokok_bbnkb_rp']:,.0f} + "
                    f"Opsen BBNKB 66% Rp {o['opsen_bbnkb_rp']:,.0f} = Total Rp {o['total_bbnkb_dan_opsen_rp']:,.0f}."
                )
            elif tc.tool_name == "check_regulation_status" and tc.output.get("matched_regulations"):
                m0 = tc.output["matched_regulations"][0]
                parts.append(f"Status regulasi terverifikasi: {m0['title']} berstatus '{m0['validity_status']}' ({m0['notes']}).")

    if retrieved:
        top = retrieved[0]
        snippet = " ".join((top.get("text") or "").split())[:420]
        parts.append(
            f"Ringkasan bukti utama ({top.get('title', '')} — {top.get('pasal') or top.get('heading_path') or 'Dokumen Resmi'}): {snippet}..."
        )
    else:
        parts.append("Tidak ditemukan bukti dokumen resmi yang mencukupi di korpus lokal.")

    parts.append(
        "[Mode Fallback Ekstraktif aktif karena server LLM lokal belum merespons — jalankan Ollama (`ollama pull qwen2.5:1.5b`) untuk sintesis generatif penuh.]"
    )

    sufficiency = pipeline.verifier.compute_sufficiency(query, retrieved) if pipeline.verifier else 0.5
    trace_dict = tracer.finish()
    resp = RAGResponse(
        system_id=pipeline.system_id,
        query=query,
        answer="\n\n".join(parts),
        citations=citations,
        valid_time=f"Mode Fallback Ekstraktif ({error_note[:80]})" if error_note else "Mode Fallback Ekstraktif",
        abstain=(len(retrieved) == 0 and len(tool_calls) == 0),
        abstain_reason="Bukti tidak ditemukan pada mode fallback." if (len(retrieved) == 0 and len(tool_calls) == 0) else None,
        schema_valid=True,
        query_plan=plan,
        tool_calls=tool_calls,
        verifier=VerifierResult(
            enabled=True,
            evidence_sufficiency_score=sufficiency,
            is_supported=len(retrieved) > 0,
            unsupported_claims=[],
            repaired=False,
            repair_steps_used=0,
            notes="Extractive fallback active (LLM offline/timeout)",
        ),
        usage=UsageStats(model_name="extractive_fallback", backend="fallback", latency_ms=trace_dict["total_duration_ms"]),
        retrieved_chunk_ids=[c["chunk_id"] for c in retrieved],
        context_tokens=sum(int(c.get("token_count", 0)) for c in retrieved),
        trace_id=tracer.trace_id,
    )
    return resp, trace_dict


def run_with_graceful_fallback(
    pipeline: RAGSystemPipeline,
    query: str,
    fast_mode: bool = False,
    fast_method: str = "hybrid",
    allow_extractive_fallback: bool = True,
) -> tuple[RAGResponse, dict[str, Any], bool]:
    """Jalankan pipeline utama dengan opsi fast_mode (hybrid tanpa reranker CPU) dan fallback otomatis jika LLM gagal."""
    orig_method = pipeline.retrieval_method
    t0 = time.perf_counter()
    try:
        if fast_mode:
            pipeline.retrieval_method = fast_method
        resp, trace = pipeline.run(query)
        return resp, trace, False
    except Exception as exc:
        LOGGER.warning("Pipeline utama gagal setelah %.1f ms (%s); mengaktifkan fallback ekstraktif.", (time.perf_counter() - t0) * 1000.0, exc)
        if not allow_extractive_fallback:
            raise
        resp, trace = _build_extractive_fallback(
            pipeline=pipeline,
            query=query,
            fast_method=fast_method,
            error_note=str(exc),
        )
        return resp, trace, True
    finally:
        pipeline.retrieval_method = orig_method
