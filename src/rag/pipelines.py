"""Orkestrasi sistem B0, B1, B2, B3, B4, B5, dan B6 secara modular & config-driven (Tahap 4)."""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import yaml

from src.observability.tracer import RequestTracer
from src.rag.llm_client import LLMClient, estimate_tokens_simple, extract_json_object
from src.rag.query_planner import QueryPlanner
from src.rag.schemas import Citation, QueryPlan, RAGResponse, ToolCallTrace
from src.rag.tools import GuardrailChecker, PKBToolRegistry
from src.rag.verifier import EvidenceVerifier
from src.retrieval.retriever_pipeline import RetrieverPipeline


LOGGER = logging.getLogger("pkb_jatim.pipelines")


def load_prompt_from_registry(prompt_key: str, prompts_dir: Path | str = "prompts") -> str:
    pdir = Path(prompts_dir)
    reg = json.loads((pdir / "registry.json").read_text(encoding="utf-8"))
    entry = reg["prompts"][prompt_key]
    return (pdir / entry["file"]).read_text(encoding="utf-8")


def pack_context_within_budget(
    chunks: list[dict[str, Any]],
    budget_tokens: int = 2000,
    expand_parent: bool = False,
) -> tuple[str, list[dict[str, Any]], int]:
    """Kemas potongan bukti ke dalam prompt sambil mematuhi context budget (Eksperimen A7: 2k vs 6k)."""
    blocks: list[str] = []
    kept: list[dict[str, Any]] = []
    used_tokens = 0

    for idx, ch in enumerate(chunks, start=1):
        body = ch.get("expanded_text") if (expand_parent and ch.get("expanded_text")) else ch.get("text", "")
        pasal = ch.get("pasal") or ch.get("heading_path") or "-"
        status = ch.get("validity_status", "perlu_verifikasi")
        header = (
            f"[BUKTI {idx}] chunk_id={ch['chunk_id']} | doc_id={ch['doc_id']} | "
            f"title={ch.get('title', '')} | pasal={pasal} | status={status}"
        )
        block = f"{header}\n{body.strip()}"
        b_tok = estimate_tokens_simple(block)

        if used_tokens + b_tok > budget_tokens:
            remaining = budget_tokens - used_tokens
            if remaining >= 150 or not kept:
                budget_for_this = max(remaining, 300) if not kept else remaining
                max_words = max(40, int(budget_for_this / 2.0))
                truncated_body = " ".join(body.split()[:max_words]) + " ..."
                block = f"{header}\n{truncated_body}"
                blocks.append(block)
                kept.append(ch)
                used_tokens += estimate_tokens_simple(block)
            break

        blocks.append(block)
        kept.append(ch)
        used_tokens += b_tok

    return "\n\n".join(blocks), kept, used_tokens


class RAGSystemPipeline:
    """Implementasi terpadu untuk seluruh sistem B0–B6 dan ablasi A1–A7."""

    def __init__(
        self,
        system_config: dict[str, Any],
        llm_client: LLMClient | None = None,
        retriever: RetrieverPipeline | None = None,
        tool_registry: PKBToolRegistry | None = None,
        verifier: EvidenceVerifier | None = None,
        planner: QueryPlanner | None = None,
    ) -> None:
        self.cfg = dict(system_config)
        self.system_id = self.cfg["system_id"]
        self.use_retrieval = bool(self.cfg.get("use_retrieval", False))
        self.use_structured_schema = bool(self.cfg.get("use_structured_schema", True))
        self.use_verifier = bool(self.cfg.get("use_verifier", False))
        self.max_repair_steps = int(self.cfg.get("max_repair_steps", 1 if self.use_verifier else 0))
        self.use_adaptive_planner = bool(self.cfg.get("use_adaptive_planner", False))
        self.use_lora_adapter = bool(self.cfg.get("use_lora_adapter", False))
        self.use_tools = bool(self.cfg.get("use_tools", False))
        self.max_tool_calls = int(self.cfg.get("max_tool_calls", 3 if self.use_tools else 0))
        self.context_budget_tokens = int(self.cfg.get("context_budget_tokens", 2000))
        self.top_k = int(self.cfg.get("top_k", 5))
        self.chunking_variant = self.cfg.get("chunking_variant", "heading_aware")
        self.retrieval_method = self.cfg.get("retrieval_method", "hybrid_rerank")
        self.expand_parent = self.chunking_variant == "hierarchical"

        self.prompt_template = load_prompt_from_registry(self.cfg.get("prompt_key", "rag_answer"))
        self.guardrails = GuardrailChecker()
        self.planner = planner or (QueryPlanner() if self.use_adaptive_planner else None)
        self.verifier = verifier or (EvidenceVerifier() if self.use_verifier else None)
        self.tool_registry = tool_registry or (PKBToolRegistry() if self.use_tools else None)

        if llm_client is not None:
            self.llm = llm_client
        else:
            lora_path = self.cfg.get("lora_adapter_path") if self.use_lora_adapter else None
            self.llm = LLMClient(
                config_path=self.cfg.get("base_model_config", "configs/base_model.yaml"),
                lora_adapter_path=lora_path,
            )

        self.retriever = retriever
        if self.use_retrieval and self.retriever is None:
            self.retriever = RetrieverPipeline(
                variant=self.chunking_variant,
                config_path=self.cfg.get("retrieval_config", "configs/retrieval_a2.yaml"),
                load_reranker=(self.retrieval_method == "hybrid_rerank"),
            )

    def _retrieve_adaptive(self, query: str, plan: QueryPlan | None) -> list[dict[str, Any]]:
        assert self.retriever is not None
        if not plan:
            return self.retriever.retrieve(
                query,
                method=self.retrieval_method,
                top_k=self.top_k,
                expand_parent=self.expand_parent,
            )

        # Gabungkan hasil dari sub-queries (multi-hop/casual expansion) dengan deduplikasi chunk_id
        k_each = max(self.top_k, plan.recommended_top_k)
        merged: dict[str, dict[str, Any]] = {}
        queries_to_run = plan.sub_queries or [plan.rewritten_query]
        for sub_q in queries_to_run:
            hits = self.retriever.retrieve(
                sub_q,
                method=self.retrieval_method,
                top_k=k_each,
                filters=plan.filters,
                expand_parent=self.expand_parent,
            )
            for h in hits:
                cid = h["chunk_id"]
                if cid not in merged or float(h.get("score", 0.0)) > float(merged[cid].get("score", 0.0)):
                    merged[cid] = h

        ranked = sorted(merged.values(), key=lambda x: float(x.get("score", 0.0)), reverse=True)

        # Untuk pertanyaan layanan/regulasi aktif (non-historis), prioritaskan dokumen mutakhir (>=2020)
        # dan panduan resmi Bapenda agar Perda jadul 1969-2019 tidak menggeser aturan yang masih berlaku.
        if not plan.include_revoked:
            wants_ppid = any(tok in query.lower() for tok in ("ppid", "informasi publik", "pengaduan", "keberatan informasi"))

            def _fresh_priority(item: dict[str, Any]) -> tuple[int, int, float]:
                yr_str = str(item.get("year") or "")
                yr = int(yr_str) if yr_str.isdigit() else 2024
                is_modern = 1 if yr >= 2020 else 0
                doc_type = str(item.get("doc_type") or "")
                validity = str(item.get("validity_status") or "").lower()
                doc_id_low = str(item.get("doc_id") or "").lower()
                title_low = str(item.get("title") or "").lower()
                is_news = doc_type in {"berita_bapenda", "berita"} or validity == "berlaku_periodik"
                is_ppid = (not wants_ppid) and ("ppid" in doc_id_low or "ppid" in title_low or "informasi publik" in title_low)
                if plan.category == "procedural":
                    if is_ppid:
                        type_boost = -1
                    elif doc_type in {"panduan_bapenda", "sop_bapenda"}:
                        type_boost = 2
                    elif doc_type in {"perda_provinsi_jatim", "pergub_jatim"}:
                        type_boost = 1
                    elif is_news:
                        type_boost = -1
                    else:
                        type_boost = 0
                else:
                    if is_ppid:
                        type_boost = -1
                    elif doc_type in {"perda_provinsi_jatim", "uu", "pp", "permendagri", "panduan_bapenda"}:
                        type_boost = 1
                    elif is_news:
                        type_boost = -1
                    else:
                        type_boost = 0
                return (is_modern, type_boost, float(item.get("score", 0.0)))

            modern_only = [h for h in ranked if (str(h.get("year") or "").isdigit() and int(str(h.get("year"))) >= 2020) or str(h.get("year") or "") == "unknown"]
            pool = modern_only if len(modern_only) >= 2 else ranked
            ranked = sorted(pool, key=_fresh_priority, reverse=True)

        # Pada mode produksi ringkas (use_structured_schema=False), batasi output akhir tepat ke self.top_k
        # agar model kecil/lokal hanya membaca 2 chunk paling presisi hasil reranker.
        final_k = self.top_k if not self.use_structured_schema else k_each
        return ranked[:final_k]

    def _parse_llm_response(
        self,
        raw_text: str,
        query: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> tuple[str, list[Citation], str, bool, str | None, bool]:
        import re as _re

        def _dedup_lines(text: str) -> str:
            out_lines: list[str] = []
            seen: set[str] = set()
            for ln in text.splitlines():
                norm_ln = _re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", ln).strip().lower()
                if norm_ln and norm_ln in seen:
                    continue
                if norm_ln:
                    seen.add(norm_ln)
                out_lines.append(ln)
            return "\n".join(out_lines).strip()

        def _strip_json_wrapper(text: str) -> str:
            cleaned = (text or "").strip()
            if not cleaned:
                return ""
            # Jika model tetap mengeluarkan objek JSON utuh, ambil field "answer"
            maybe_parsed = extract_json_object(cleaned)
            if isinstance(maybe_parsed, dict) and maybe_parsed.get("answer"):
                return str(maybe_parsed["answer"]).strip()
            # Jika JSON terpotong sebelum kutip/kurung penutup, ekstrak nilai "answer" dengan regex
            ans_m = _re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\])*)"?', cleaned, flags=_re.DOTALL)
            if ans_m:
                return ans_m.group(1).replace("\\n", "\n").replace('\\"', '"').strip()
            # Hapus pagar markdown code block jika ada
            cleaned = _re.sub(r"^```(?:json|markdown|text)?\s*|\s*```$", "", cleaned, flags=_re.IGNORECASE).strip()
            return cleaned

        if not self.use_structured_schema:
            clean_plain = _dedup_lines(_strip_json_wrapper(raw_text or ""))
            if not retrieved_chunks:
                return clean_plain or "(kosong)", [], "Tidak ditentukan (B0 direct)", False, None, True
            auto_citations = [
                Citation(
                    chunk_id=c["chunk_id"],
                    doc_id=c["doc_id"],
                    title=c.get("title", ""),
                    pasal_or_section=c.get("pasal") or c.get("heading_path") or "",
                    validity_status=c.get("validity_status", "berlaku"),
                    score=c.get("score"),
                )
                for c in retrieved_chunks[:2]
            ]
            statuses = {c.validity_status for c in auto_citations}
            vt = "Berlaku"
            if "dicabut" in statuses:
                vt = "Memuat referensi regulasi yang telah dicabut"
            elif "diubah" in statuses:
                vt = "Berlaku (sebagian diubah Perda Jatim No. 3/2026)"
            return clean_plain or "(kosong)", auto_citations, vt, False, None, True

        parsed = extract_json_object(raw_text)
        if not parsed or not parsed.get("answer"):
            # Fallback aman: bersihkan potongan JSON terpotong (termasuk tanpa kutip penutup) & hapus baris berulang
            cleaned = (raw_text or "").strip()
            ans_m = _re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\])*)"?', cleaned, flags=_re.DOTALL)
            if ans_m:
                cleaned = ans_m.group(1).replace("\\n", "\n").replace('\\"', '"').strip()
            else:
                cleaned = _re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=_re.IGNORECASE).strip()

            cleaned = _dedup_lines(cleaned)
            # Jika jawaban berakhir menggantung pada ':' (daftar terpotong oleh model kecil), lengkapi dari bukti teratas
            if cleaned.endswith(":") and retrieved_chunks:
                bullet_lines: list[str] = []
                for ch in retrieved_chunks[:2]:
                    for ln in (ch.get("text") or "").splitlines():
                        s = ln.strip()
                        if s.startswith(("-", "•", "*")) or _re.match(r"^\d+[.)]\s+", s):
                            if s not in bullet_lines:
                                bullet_lines.append(s)
                if bullet_lines:
                    cleaned = cleaned + "\n" + "\n".join(bullet_lines[:6])
                else:
                    top_txt = " ".join((retrieved_chunks[0].get("text") or "").split())[:280]
                    cleaned = f"{cleaned} {top_txt}..."

            fallback_citations = [
                Citation(
                    chunk_id=c["chunk_id"],
                    doc_id=c["doc_id"],
                    title=c.get("title", ""),
                    pasal_or_section=c.get("pasal") or c.get("heading_path") or "",
                    validity_status=c.get("validity_status", "berlaku"),
                    score=c.get("score"),
                )
                for c in retrieved_chunks[:2]
            ]
            return (
                cleaned or "Maaf, informasi yang ditemukan belum dapat dirangkum dengan baik. Silakan periksa sumber resmi di bawah.",
                fallback_citations,
                "Berdasarkan dokumen rujukan terbaru",
                False,
                None,
                False,
            )

        citations: list[Citation] = []
        for raw_c in parsed.get("citations") or []:
            if isinstance(raw_c, dict) and raw_c.get("doc_id"):
                citations.append(
                    Citation(
                        chunk_id=raw_c.get("chunk_id"),
                        doc_id=str(raw_c.get("doc_id")),
                        title=str(raw_c.get("title") or raw_c.get("doc_id")),
                        pasal_or_section=str(raw_c.get("pasal_or_section") or ""),
                        validity_status=str(raw_c.get("validity_status") or "perlu_verifikasi"),
                    )
                )
        return (
            str(parsed["answer"]).strip(),
            citations,
            str(parsed.get("valid_time") or "Tidak ditentukan"),
            bool(parsed.get("abstain", False)),
            parsed.get("abstain_reason"),
            True,
        )

    def run(self, query: str) -> tuple[RAGResponse, dict[str, Any]]:
        """Jalankan pipeline penuh untuk 1 query dan kembalikan (RAGResponse, trace_dict)."""
        tracer = RequestTracer(query=query, system_id=self.system_id)
        plan: QueryPlan | None = None
        retrieved: list[dict[str, Any]] = []
        tool_traces: list[ToolCallTrace] = []
        context_str = ""
        context_tokens = 0

        # 1. Input Guardrail (khusus B6 atau saat planner aktif)
        if self.use_tools:
            t0 = time.perf_counter()
            g_ok, g_reason = self.guardrails.check_query(query)
            tracer.record("input_guardrail", (time.perf_counter() - t0) * 1000.0, allowed=g_ok, reason=g_reason)
            if not g_ok:
                resp = RAGResponse(
                    system_id=self.system_id,
                    query=query,
                    answer=f"Maaf, permintaan ini tidak dapat diproses. {g_reason}",
                    citations=[],
                    valid_time="Tidak berlaku (diblokir guardrail)",
                    abstain=True,
                    abstain_reason=g_reason,
                    schema_valid=True,
                    trace_id=tracer.trace_id,
                )
                return resp, tracer.to_dict()

            missing_njkb_msg = self.guardrails.check_missing_njkb_for_model(query)
            if missing_njkb_msg:
                resp = RAGResponse(
                    system_id=self.system_id,
                    query=query,
                    answer=missing_njkb_msg,
                    citations=[],
                    valid_time="Berlaku (Perda Provinsi Jawa Timur No. 8 Tahun 2023)",
                    abstain=False,
                    abstain_reason=None,
                    schema_valid=True,
                    trace_id=tracer.trace_id,
                )
                return resp, tracer.to_dict()

        # 2. Adaptive Query Planner (B4/B5/B6 / A6)
        if self.planner is not None:
            t0 = time.perf_counter()
            plan = self.planner.plan(query, default_top_k=self.top_k)
            tracer.record(
                "query_planner",
                (time.perf_counter() - t0) * 1000.0,
                category=plan.category,
                include_revoked=plan.include_revoked,
                sub_queries=len(plan.sub_queries),
                abstain_precheck=plan.abstain_precheck,
            )
            if plan.abstain_precheck:
                resp = RAGResponse(
                    system_id=self.system_id,
                    query=query,
                    answer=f"Maaf, saya tidak dapat menjawab pertanyaan ini. {plan.abstain_precheck_reason}",
                    citations=[],
                    valid_time="Tidak berlaku (abstain)",
                    abstain=True,
                    abstain_reason=plan.abstain_precheck_reason,
                    schema_valid=True,
                    query_plan=plan,
                    trace_id=tracer.trace_id,
                )
                return resp, tracer.to_dict()

        # 3. Retrieval (B2–B6)
        if self.use_retrieval:
            t0 = time.perf_counter()
            retrieved = self._retrieve_adaptive(query, plan)
            context_str, kept_chunks, context_tokens = pack_context_within_budget(
                retrieved,
                budget_tokens=self.context_budget_tokens,
                expand_parent=self.expand_parent,
            )
            retrieved = kept_chunks
            tracer.record(
                "retrieval",
                (time.perf_counter() - t0) * 1000.0,
                variant=self.chunking_variant,
                method=self.retrieval_method,
                num_chunks=len(retrieved),
                context_tokens=context_tokens,
                budget_tokens=self.context_budget_tokens,
            )

            # 3b. Jalur langsung bebas-halu untuk Panduan Resmi Bapenda (BBN, Bayar 1/5 Tahun, Mutasi, STNK Hilang, dll.)
            if (
                not self.use_structured_schema
                and plan is not None
                and plan.category == "procedural"
                and retrieved
                and not re.search(
                    r"\b(denda|sanksi|bunga|telat|tengat|tenggat|tunggakan|berapa\s+rupiah|hitung|estimasi|tarif\s+progresif)\b",
                    query.lower(),
                )
            ):
                top_ch = retrieved[0]
                top_doc_id = str(top_ch.get("doc_id") or "")
                if top_doc_id.startswith("bapenda_guide_") and "ppid" not in top_doc_id.lower():
                    same_doc_chunks = [c for c in retrieved if c.get("doc_id") == top_doc_id]
                    same_doc_chunks.sort(key=lambda c: int(c.get("chunk_index", 0)))
                    body_parts: list[str] = []
                    for ch in same_doc_chunks[:2]:
                        txt = str(ch.get("text") or "").strip()
                        txt = re.sub(r"^\[[^\]]+\]\s*", "", txt).strip()
                        if txt and txt not in body_parts:
                            body_parts.append(txt)
                    if body_parts:
                        title = str(top_ch.get("title") or "Panduan Resmi Bapenda Jawa Timur").strip()
                        clean_guide = f"**{title}**\n\n" + "\n\n".join(body_parts)
                        cits = [
                            Citation(
                                chunk_id=c["chunk_id"],
                                doc_id=c["doc_id"],
                                title=c.get("title", ""),
                                pasal_or_section=c.get("pasal") or c.get("heading_path") or "",
                                validity_status=c.get("validity_status", "berlaku"),
                                score=c.get("score"),
                            )
                            for c in same_doc_chunks[:2]
                        ]
                        resp = RAGResponse(
                            system_id=self.system_id,
                            query=query,
                            answer=clean_guide,
                            citations=cits,
                            valid_time="Berlaku (Panduan Resmi Bapenda Jawa Timur)",
                            abstain=False,
                            abstain_reason=None,
                            schema_valid=True,
                            query_plan=plan,
                            retrieved_chunk_ids=[c["chunk_id"] for c in retrieved],
                            context_tokens=context_tokens,
                            trace_id=tracer.trace_id,
                        )
                        return resp, tracer.to_dict()

        # 4. Tool Execution (B6 / A5)
        tool_results_str = "Tidak ada tool yang dipanggil."
        if self.use_tools and self.tool_registry is not None:
            t0 = time.perf_counter()
            tool_traces = self.tool_registry.plan_and_execute(query, max_tool_calls=self.max_tool_calls)
            if tool_traces:
                tool_results_str = json.dumps(
                    [t.model_dump() for t in tool_traces],
                    ensure_ascii=False,
                    indent=2,
                )
            tracer.record(
                "tool_execution",
                (time.perf_counter() - t0) * 1000.0,
                num_calls=len(tool_traces),
                tools=[t.tool_name for t in tool_traces],
            )

            # 4a. Jalur deterministik khusus mode produksi jika tool kalkulator PKB/BBNKB berhasil menghitung:
            # Menjamin narasi 100% konsisten dengan angka kalkulator & bebas kontradiksi/halusinasi LLM.
            if not self.use_structured_schema and tool_traces:
                calc_lines: list[str] = []
                for tc in tool_traces:
                    if not tc.allowed or not isinstance(tc.output, dict):
                        continue
                    o = tc.output
                    if tc.tool_name == "estimate_bbnkb_opsen" and o.get("total_bbnkb_dan_opsen_rp") is not None:
                        njkb_fmt = f"Rp {int(round(float(o.get('njkb_rp', 0)))):,}".replace(",", ".")
                        pokok_fmt = f"Rp {int(round(float(o.get('pokok_bbnkb_rp', 0)))):,}".replace(",", ".")
                        opsen_fmt = f"Rp {int(round(float(o.get('opsen_bbnkb_rp', 0)))):,}".replace(",", ".")
                        total_fmt = f"Rp {int(round(float(o.get('total_bbnkb_dan_opsen_rp', 0)))):,}".replace(",", ".")
                        basis = str(o.get("basis_hukum") or "Pasal 12 Perda Jatim 8/2023 & UU HKPD 1/2022").rstrip(".")
                        if float(o.get("tarif_bbnkb_persen", 0)) == 0.0:
                            calc_lines.append(
                                f"Untuk balik nama kendaraan bekas (penyerahan kedua dan seterusnya) dengan NJKB **{njkb_fmt}**, "
                                f"tarif **BBNKB adalah 0% (Rp 0)** dan **Opsen BBNKB Rp 0**, sehingga **total BBNKB & Opsen = Rp 0**.\n\n"
                                f"Berdasarkan **{basis}**, "
                                f"BBNKB hanya dikenakan atas penyerahan pertama (kendaraan baru). Biaya yang tetap berlaku saat balik nama "
                                f"adalah biaya PNBP (penerbitan STNK, BPKB, dan TNKB baru) serta PKB tahunan/tunggakan jika ada."
                            )
                        else:
                            calc_lines.append(
                                f"Estimasi BBNKB kendaraan baru (penyerahan pertama) untuk NJKB **{njkb_fmt}**:\n"
                                f"- Pokok BBNKB ({o.get('tarif_bbnkb_persen')}%): **{pokok_fmt}**\n"
                                f"- Opsen BBNKB (66% dari Pokok BBNKB): **{opsen_fmt}**\n"
                                f"- **Total Estimasi BBNKB & Opsen: {total_fmt}**\n\n"
                                f"Dasar hukum: {basis}."
                            )
                    elif tc.tool_name == "estimate_pkb_opsen" and o.get("total_pkb_dan_opsen_rp") is not None:
                        njkb_fmt = f"Rp {int(round(float(o.get('njkb_rp', 0)))):,}".replace(",", ".")
                        pokok_fmt = f"Rp {int(round(float(o.get('pokok_pkb_rp', 0)))):,}".replace(",", ".")
                        opsen_fmt = f"Rp {int(round(float(o.get('opsen_pkb_rp', 0)))):,}".replace(",", ".")
                        total_fmt = f"Rp {int(round(float(o.get('total_pkb_dan_opsen_rp', 0)))):,}".replace(",", ".")
                        own_order = (tc.arguments or {}).get("ownership_order", 1)
                        basis = str(o.get("basis_hukum") or "Perda Provinsi Jawa Timur No. 8 Tahun 2023").rstrip(".")
                        calc_lines.append(
                            f"Estimasi PKB & Opsen untuk NJKB **{njkb_fmt}** (kepemilikan ke-{own_order}):\n"
                            f"- Pokok PKB ({o.get('tarif_pkb_persen')}%): **{pokok_fmt}**\n"
                            f"- Opsen PKB (66% dari Pokok PKB): **{opsen_fmt}**\n"
                            f"- **Total Estimasi PKB & Opsen: {total_fmt}** *(belum termasuk SWDKLLJ Jasa Raharja)*\n\n"
                            f"Dasar hukum: {basis}."
                        )
                if calc_lines:
                    cits = [
                        Citation(
                            chunk_id=c["chunk_id"],
                            doc_id=c["doc_id"],
                            title=c.get("title", ""),
                            pasal_or_section=c.get("pasal") or c.get("heading_path") or "",
                            validity_status=c.get("validity_status", "berlaku"),
                            score=c.get("score"),
                        )
                        for c in retrieved[:2]
                    ]
                    resp = RAGResponse(
                        system_id=self.system_id,
                        query=query,
                        answer="\n\n".join(calc_lines),
                        citations=cits,
                        valid_time="Berlaku (Perda Provinsi Jawa Timur No. 8 Tahun 2023)",
                        abstain=False,
                        abstain_reason=None,
                        schema_valid=True,
                        query_plan=plan,
                        tool_calls=tool_traces,
                        retrieved_chunk_ids=[c["chunk_id"] for c in retrieved],
                        context_tokens=context_tokens,
                        trace_id=tracer.trace_id,
                    )
                    return resp, tracer.to_dict()

        # 4b. Pengaman Anti-Halusinasi Pra-LLM (khusus mode produksi citizen_local):
        # Jika tidak ada tool deterministik yang terpanggil dan skor kecukupan bukti sangat rendah (< 0.30),
        # langsung kembalikan jawaban jujur tanpa membiarkan LLM kecil mengarang.
        if (
            not self.use_structured_schema
            and self.use_retrieval
            and self.verifier is not None
            and not tool_traces
        ):
            t0 = time.perf_counter()
            pre_suff = self.verifier.compute_sufficiency(query, retrieved)
            if pre_suff < 0.30:
                tracer.record(
                    "low_sufficiency_guard",
                    (time.perf_counter() - t0) * 1000.0,
                    sufficiency=round(pre_suff, 4),
                    abstained=True,
                )
                resp = RAGResponse(
                    system_id=self.system_id,
                    query=query,
                    answer=(
                        "Maaf, informasi rinci mengenai pertanyaan tersebut belum ditemukan secara eksplisit "
                        "dalam dokumen regulasi maupun panduan layanan PKB Provinsi Jawa Timur yang tersedia. "
                        "Silakan ajukan pertanyaan yang lebih spesifik terkait PKB/BBNKB/Opsen Jawa Timur "
                        "atau hubungi layanan resmi Bapenda Jawa Timur (https://bapenda.jatimprov.go.id) / Samsat terdekat."
                    ),
                    citations=[],
                    valid_time="Tidak berlaku (bukti dokumen tidak mencukupi)",
                    abstain=True,
                    abstain_reason=f"Bukti dokumen tidak mencukupi (sufficiency={pre_suff:.2f})",
                    schema_valid=True,
                    query_plan=plan,
                    retrieved_chunk_ids=[c["chunk_id"] for c in retrieved],
                    context_tokens=context_tokens,
                    trace_id=tracer.trace_id,
                )
                return resp, tracer.to_dict()

        # 5. Prompt Formatting & LLM Generation
        prompt = (
            self.prompt_template.replace("{query}", query)
            .replace("{context}", context_str or "(Tidak ada bukti dokumen)")
            .replace("{tool_results}", tool_results_str)
        )
        t0 = time.perf_counter()
        raw_text, usage = self.llm.generate(prompt, expect_json=self.use_structured_schema)
        tracer.record(
            "llm_generation",
            (time.perf_counter() - t0) * 1000.0,
            model=usage.model_name,
            backend=usage.backend,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )

        answer, citations, valid_time, abstain, abstain_reason, schema_valid = self._parse_llm_response(
            raw_text, query, retrieved
        )
        response = RAGResponse(
            system_id=self.system_id,
            query=query,
            answer=answer,
            citations=citations,
            valid_time=valid_time,
            abstain=abstain,
            abstain_reason=abstain_reason,
            schema_valid=schema_valid,
            query_plan=plan,
            tool_calls=tool_traces,
            usage=usage,
            retrieved_chunk_ids=[c["chunk_id"] for c in retrieved],
            context_tokens=context_tokens,
            trace_id=tracer.trace_id,
        )

        # 6. Evidence Verifier & Bounded Repair (A3 / B4–B6)
        if self.verifier is not None and self.use_retrieval:
            t0 = time.perf_counter()
            response = self.verifier.verify_and_repair(
                response=response,
                retrieved_chunks=retrieved,
                context_str=context_str,
                llm_client=self.llm,
                max_repair_steps=self.max_repair_steps,
            )
            tracer.record(
                "verifier_repair",
                (time.perf_counter() - t0) * 1000.0,
                sufficiency=response.verifier.evidence_sufficiency_score if response.verifier else 0.0,
                repaired=response.verifier.repaired if response.verifier else False,
                unsupported_count=len(response.verifier.unsupported_claims) if response.verifier else 0,
            )

        return response, tracer.to_dict()


def build_pipeline_from_yaml(
    system_yaml_path: Path | str,
    overrides: dict[str, Any] | None = None,
    backend_override: str | None = None,
    shared_retrievers: dict[str, RetrieverPipeline] | None = None,
    shared_llm: LLMClient | None = None,
) -> RAGSystemPipeline:
    """Factory pembuat pipeline B0–B6 dari YAML dengan override 1 variabel untuk ablasi A1–A7."""
    cfg = yaml.safe_load(Path(system_yaml_path).read_text(encoding="utf-8"))
    if overrides:
        cfg.update(overrides)

    retriever = None
    if cfg.get("use_retrieval"):
        variant = cfg.get("chunking_variant", "heading_aware")
        if shared_retrievers and variant in shared_retrievers:
            retriever = shared_retrievers[variant]

    llm = shared_llm
    if llm is None:
        lora_path = cfg.get("lora_adapter_path") if cfg.get("use_lora_adapter") else None
        llm = LLMClient(
            config_path=cfg.get("base_model_config", "configs/base_model.yaml"),
            backend_override=backend_override,
            lora_adapter_path=lora_path,
        )

    return RAGSystemPipeline(system_config=cfg, llm_client=llm, retriever=retriever)
