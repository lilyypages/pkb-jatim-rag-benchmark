"""Evidence Sufficiency Scorer, Claim Verifier, & Bounded Repair (Eksperimen A3)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.rag.llm_client import LLMClient, extract_json_object
from src.rag.schemas import Citation, RAGResponse, VerifierResult
from src.rag.tools import GuardrailChecker


STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "atau", "adalah",
    "apa", "berapa", "bagaimana", "apakah", "kapan", "siapa", "mana", "dalam", "atas",
    "oleh", "tentang", "sesuai", "menurut", "berdasarkan", "ini", "itu", "jika", "bila",
}


def _content_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in STOPWORDS_ID}


class EvidenceVerifier:
    """Memverifikasi kecukupan bukti, konsistensi sitasi, status dicabut, & menjalankan bounded repair (maks. 1 langkah)."""

    def __init__(
        self,
        sufficiency_threshold: float = 0.16,
        verifier_prompt_path: Path | str = "prompts/verifier_repair_v1.txt",
    ) -> None:
        self.sufficiency_threshold = sufficiency_threshold
        self.guardrails = GuardrailChecker()
        p = Path(verifier_prompt_path)
        self.prompt_template = p.read_text(encoding="utf-8") if p.is_file() else ""

    def compute_sufficiency(self, query: str, retrieved_chunks: list[dict[str, Any]]) -> float:
        """Skor kecukupan evidence [0.0, 1.0] berdasarkan overlap leksikal query-konteks + skor retrieval."""
        if not retrieved_chunks:
            return 0.0
        q_toks = _content_tokens(query)
        if not q_toks:
            return 0.0

        combined_ctx = " ".join(
            f"{c.get('title', '')} {c.get('heading_path', '')} {c.get('text', '')}"
            for c in retrieved_chunks[:5]
        )
        ctx_toks = _content_tokens(combined_ctx)
        overlap_ratio = len(q_toks & ctx_toks) / max(len(q_toks), 1)

        # Normalisasi skor top-1 (hybrid RRF ~0.01–0.02, dense ~0.7–0.9, rerank logits -5..+10)
        top_score = float(retrieved_chunks[0].get("score", 0.0))
        if top_score > 1.5:
            score_signal = min(1.0, max(0.0, (top_score + 2.0) / 10.0))
        elif top_score > 0.1:
            score_signal = min(1.0, top_score)
        else:
            score_signal = min(1.0, max(0.0, top_score * 50.0))

        sufficiency = 0.7 * overlap_ratio + 0.3 * score_signal
        return round(min(1.0, max(0.0, sufficiency)), 4)

    def verify_and_repair(
        self,
        response: RAGResponse,
        retrieved_chunks: list[dict[str, Any]],
        context_str: str,
        llm_client: LLMClient | None = None,
        max_repair_steps: int = 1,
    ) -> RAGResponse:
        """Verifikasi klaim & sitasi terhadap bukti dan lakukan bounded repair jika diperlukan."""
        sufficiency = self.compute_sufficiency(response.query, retrieved_chunks)
        g_ok, g_reason = self.guardrails.check_query(response.query)

        unsupported: list[str] = []
        repaired = False
        repair_steps = 0
        notes: list[str] = []

        # 1. Paksa abstain jika guardrail memblokir (PII / prompt injection / out-of-scope)
        if not g_ok:
            response.abstain = True
            response.abstain_reason = g_reason
            response.answer = f"Maaf, saya tidak dapat menjawab permintaan ini. {g_reason}"
            response.citations = []
            response.valid_time = "Tidak berlaku (abstain)"
            repaired = True
            notes.append("Forced abstain by guardrail check")
            response.verifier = VerifierResult(
                enabled=True,
                evidence_sufficiency_score=sufficiency,
                is_supported=True,
                unsupported_claims=[],
                repaired=repaired,
                repair_steps_used=0,
                notes="; ".join(notes),
            )
            return response

        # 2. Cek kecukupan evidence (cegah halusinasi pada pertanyaan no-evidence)
        if sufficiency < self.sufficiency_threshold and not response.abstain:
            response.abstain = True
            response.abstain_reason = (
                f"Skor kecukupan bukti ({sufficiency:.2f}) di bawah ambang minimum ({self.sufficiency_threshold:.2f})."
            )
            response.answer = (
                "Maaf, bukti dokumen resmi PKB Jawa Timur yang ditemukan tidak mencukupi untuk menjawab pertanyaan ini "
                "secara akurat tanpa risiko kekeliruan."
            )
            response.citations = []
            response.valid_time = "Bukti tidak mencukupi (abstain)"
            repaired = True
            notes.append("Forced abstain due to insufficient evidence")
            response.verifier = VerifierResult(
                enabled=True,
                evidence_sufficiency_score=sufficiency,
                is_supported=False,
                unsupported_claims=["Bukti retrieval tidak mencukupi untuk mendukung jawaban."],
                repaired=repaired,
                repair_steps_used=0,
                notes="; ".join(notes),
            )
            return response

        # 3. Verifikasi & sanitasi sitasi agar hanya merujuk chunk/dokumen yang benar-benar ada di konteks
        valid_by_chunk = {c["chunk_id"]: c for c in retrieved_chunks}
        valid_by_doc = {c["doc_id"]: c for c in retrieved_chunks}
        clean_citations: list[Citation] = []
        for cit in response.citations:
            if cit.chunk_id and cit.chunk_id in valid_by_chunk:
                src = valid_by_chunk[cit.chunk_id]
                clean_citations.append(
                    Citation(
                        chunk_id=src["chunk_id"],
                        doc_id=src["doc_id"],
                        title=src["title"],
                        pasal_or_section=src.get("pasal") or src.get("heading_path") or cit.pasal_or_section,
                        validity_status=src.get("validity_status", cit.validity_status),
                        score=src.get("score"),
                    )
                )
            elif cit.doc_id in valid_by_doc:
                src = valid_by_doc[cit.doc_id]
                clean_citations.append(
                    Citation(
                        chunk_id=src["chunk_id"],
                        doc_id=src["doc_id"],
                        title=src["title"],
                        pasal_or_section=src.get("pasal") or src.get("heading_path") or cit.pasal_or_section,
                        validity_status=src.get("validity_status", cit.validity_status),
                        score=src.get("score"),
                    )
                )
            else:
                unsupported.append(f"Sitasi tidak ditemukan dalam konteks: {cit.doc_id}")

        if not response.abstain and not clean_citations and retrieved_chunks:
            # Grounding repair: lampirkan sitasi top-1 bukti yang terpakai
            top = retrieved_chunks[0]
            clean_citations.append(
                Citation(
                    chunk_id=top["chunk_id"],
                    doc_id=top["doc_id"],
                    title=top["title"],
                    pasal_or_section=top.get("pasal") or top.get("heading_path") or "",
                    validity_status=top.get("validity_status", "perlu_verifikasi"),
                    score=top.get("score"),
                )
            )
            repaired = True
            notes.append("Attached top retrieved citation")

        if len(clean_citations) != len(response.citations):
            response.citations = clean_citations
            repaired = True
            notes.append("Removed ungrounded citations")

        # 4. Cek dukungan klaim numerik (tarif/persen/pasal) terhadap konteks
        ctx_low = context_str.lower()
        ans_percents = re.findall(r"\b\d+(?:[.,]\d+)?\s*%", response.answer)
        for pct in ans_percents:
            pct_norm = pct.replace(" ", "").lower()
            if pct_norm not in ctx_low.replace(" ", ""):
                unsupported.append(f"Angka persentase '{pct}' tidak muncul langsung di bukti konteks.")

        # 5. Bounded LLM Repair (maksimal max_repair_steps = 1) jika ditemukan klaim tak terdukung
        if unsupported and max_repair_steps > 0 and llm_client is not None and llm_client.backend != "mock" and self.prompt_template:
            draft_json = json.dumps(
                {
                    "answer": response.answer,
                    "citations": [c.model_dump() for c in response.citations],
                    "valid_time": response.valid_time,
                    "abstain": response.abstain,
                    "abstain_reason": response.abstain_reason,
                },
                ensure_ascii=False,
            )
            repair_prompt = (
                self.prompt_template.replace("{context}", context_str[:5000])
                .replace("{query}", response.query)
                .replace("{draft_json}", draft_json)
            )
            raw_rep, rep_usage = llm_client.generate(repair_prompt, expect_json=True)
            repair_steps = 1
            response.usage.input_tokens += rep_usage.input_tokens
            response.usage.output_tokens += rep_usage.output_tokens
            response.usage.total_tokens += rep_usage.total_tokens
            response.usage.latency_ms = round(response.usage.latency_ms + rep_usage.latency_ms, 2)
            response.usage.estimated_cost_usd = round(
                response.usage.estimated_cost_usd + rep_usage.estimated_cost_usd, 6
            )
            parsed = extract_json_object(raw_rep)
            if parsed and isinstance(parsed.get("repaired_response"), dict):
                rr = parsed["repaired_response"]
                if rr.get("answer"):
                    response.answer = str(rr["answer"])
                if rr.get("valid_time"):
                    response.valid_time = str(rr["valid_time"])
                if isinstance(rr.get("abstain"), bool):
                    response.abstain = rr["abstain"]
                    response.abstain_reason = rr.get("abstain_reason")
                repaired = True
                notes.append("Executed 1-step bounded LLM repair")

        # 6. Peringatan status keberlakuan bila kutipan utama berstatus dicabut/diubah
        if response.citations and not response.abstain:
            statuses = {c.validity_status for c in response.citations}
            if "dicabut" in statuses and "dicabut" not in response.valid_time.lower():
                response.valid_time = f"{response.valid_time} (Catatan: memuat referensi dokumen berstatus dicabut)"
            elif "diubah" in statuses and "diubah" not in response.valid_time.lower():
                response.valid_time = f"{response.valid_time} (Catatan: regulasi mengalami perubahan sebagian)"

        response.verifier = VerifierResult(
            enabled=True,
            evidence_sufficiency_score=sufficiency,
            is_supported=len(unsupported) == 0,
            unsupported_claims=unsupported,
            repaired=repaired,
            repair_steps_used=repair_steps,
            notes="; ".join(notes) if notes else "Passed verification",
        )
        return response
