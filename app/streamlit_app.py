"""Antarmuka Streamlit bergaya ChatGPT (minimalis, tanpa emot) untuk RAG PKB Jawa Timur.

Menjalankan secara lokal:
    streamlit run app/streamlit_app.py --server.port 8501
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import requests
import streamlit as st

# Pastikan root proyek selalu ada di sys.path saat dijalankan via `streamlit run`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.api.fallback import run_with_graceful_fallback
from app.api.main import AppState


st.set_page_config(
    page_title="Asisten PKB Jawa Timur",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
  /* Sembunyikan chrome bawaan Streamlit agar bersih seperti ChatGPT */
  #MainMenu {visibility: hidden;}
  footer {visibility: hidden;}
  header[data-testid="stHeader"] {background: transparent;}
  .stDeployButton {display: none;}

  /* Tipografi & warna netral */
  html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }

  /* Pusatkan kolom utama seperti ChatGPT */
  .main .block-container {
    max-width: 820px;
    padding-top: 2rem;
    padding-bottom: 5rem;
  }

  /* Hilangkan avatar ikon/emot bawaan chat_message */
  [data-testid="stChatMessageAvatarUser"],
  [data-testid="stChatMessageAvatarAssistant"] {
    display: none;
  }

  /* Gaya gelembung pesan user & assistant */
  [data-testid="stChatMessage"] {
    padding: 0.85rem 1.1rem;
    border-radius: 12px;
    margin-bottom: 0.65rem;
    border: 1px solid rgba(128, 128, 128, 0.16);
  }

  .role-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    opacity: 0.58;
    margin-bottom: 0.35rem;
  }

  /* Kartu welcome */
  .welcome-wrap {
    text-align: center;
    padding: 3.2rem 1rem 1.8rem 1rem;
  }
  .welcome-title {
    font-size: 1.75rem;
    font-weight: 600;
    margin-bottom: 0.45rem;
    letter-spacing: -0.02em;
  }
  .welcome-sub {
    font-size: 0.95rem;
    opacity: 0.7;
    max-width: 560px;
    margin: 0 auto 1.2rem auto;
    line-height: 1.5;
  }

  /* Kartu estimasi kalkulator di dalam jawaban */
  .tool-card {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-top: 0.75rem;
    margin-bottom: 0.5rem;
    font-size: 0.9rem;
    line-height: 1.55;
  }
  .tool-card-title {
    font-weight: 600;
    margin-bottom: 0.25rem;
  }

  /* Daftar sumber regulasi */
  .source-item {
    padding: 0.5rem 0;
    border-bottom: 1px solid rgba(128, 128, 128, 0.14);
    font-size: 0.86rem;
    line-height: 1.45;
  }
  .source-item:last-child {
    border-bottom: none;
  }
  .source-meta {
    font-size: 0.78rem;
    opacity: 0.68;
    margin-top: 0.15rem;
  }

  /* Status pill di sidebar */
  .status-box {
    font-size: 0.8rem;
    padding: 0.5rem 0.7rem;
    border-radius: 8px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    margin-top: 0.5rem;
    line-height: 1.45;
  }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


EXAMPLE_PROMPTS = [
    "Berapa tarif PKB kepemilikan pertama dan opsen PKB di Jawa Timur?",
    "Bagaimana cara dan syarat bayar pajak kendaraan tahunan di Samsat Jatim?",
    "Apakah balik nama kendaraan bekas (BBNKB kedua) dikenakan pajak di Jatim?",
    "Hitung estimasi PKB dan opsen untuk mobil NJKB Rp 200 juta kepemilikan ke-1.",
]


@st.cache_resource(show_spinner="Memuat indeks regulasi PKB Jawa Timur...")
def get_app_state() -> AppState:
    return AppState()


def check_ollama_status(state: AppState) -> tuple[bool, bool]:
    """Cek apakah layanan Ollama aktif dan model terpasang."""
    base = state.ollama_base_url.replace("/v1", "").rstrip("/")
    try:
        r = requests.get(f"{base}/api/tags", timeout=2.0)
        if r.status_code == 200:
            models = [m.get("name", "") for m in r.json().get("models", [])]
            installed = any(state.ollama_model in m for m in models)
            return True, installed
    except Exception:
        pass
    return False, False


def fmt_rp(val: float | int) -> str:
    return f"Rp {int(round(float(val or 0))):,}".replace(",", ".")


def friendly_status(status: str) -> str:
    s = (status or "").lower()
    if "dicabut" in s:
        return "Sudah Dicabut"
    if "diubah" in s:
        return "Diubah Sebagian"
    if "periodik" in s:
        return "Program Periodik"
    if "verifikasi" in s:
        return "Referensi Historis"
    return "Berlaku"


def render_tool_cards(tool_calls: list[dict[str, Any]]) -> None:
    for tc in tool_calls or []:
        if not tc.get("allowed") or not tc.get("output"):
            continue
        o = tc["output"]
        if tc.get("tool_name") == "estimate_pkb_opsen" and o.get("total_pkb_dan_opsen_rp") is not None:
            st.markdown(
                f"""
                <div class="tool-card">
                  <div class="tool-card-title">Estimasi Perhitungan PKB &amp; Opsen 66%</div>
                  Pokok PKB ({o.get('tarif_pkb_persen')}%): <strong>{fmt_rp(o.get('pokok_pkb_rp'))}</strong>
                  &nbsp;&middot;&nbsp;
                  Opsen 66%: <strong>{fmt_rp(o.get('opsen_pkb_rp'))}</strong><br/>
                  Total Estimasi: <strong>{fmt_rp(o.get('total_pkb_dan_opsen_rp'))}</strong>
                  <div class="source-meta">{o.get('basis_hukum', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif tc.get("tool_name") == "estimate_bbnkb_opsen" and o.get("total_bbnkb_dan_opsen_rp") is not None:
            st.markdown(
                f"""
                <div class="tool-card">
                  <div class="tool-card-title">Estimasi BBNKB &amp; Opsen 66%</div>
                  Pokok BBNKB ({o.get('tarif_bbnkb_persen')}%): <strong>{fmt_rp(o.get('pokok_bbnkb_rp'))}</strong>
                  &nbsp;&middot;&nbsp;
                  Total Estimasi: <strong>{fmt_rp(o.get('total_bbnkb_dan_opsen_rp'))}</strong>
                  <div class="source-meta">{o.get('basis_hukum', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_sources(citations: list[dict[str, Any]], dev_mode: bool) -> None:
    if not citations:
        return
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    for c in citations:
        key = (str(c.get("title") or c.get("doc_id") or ""), str(c.get("pasal_or_section") or ""))
        if key not in seen:
            seen.add(key)
            unique.append(c)

    with st.expander(f"Sumber Regulasi ({len(unique)})", expanded=False):
        for c in unique:
            title = c.get("title") or c.get("doc_id") or "Dokumen Resmi"
            pasal = (c.get("pasal_or_section") or "").strip()
            status_txt = friendly_status(c.get("validity_status", ""))
            meta_parts = [f"Status: {status_txt}"]
            if pasal and pasal.lower() != title.lower():
                meta_parts.insert(0, f"Bagian: {pasal}")
            if dev_mode and c.get("chunk_id"):
                meta_parts.append(f"Chunk: {c['chunk_id']}")
            st.markdown(
                f"""
                <div class="source-item">
                  <div><strong>{title}</strong></div>
                  <div class="source-meta">{' &middot; '.join(meta_parts)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_assistant_message(msg: dict[str, Any], dev_mode: bool) -> None:
    with st.chat_message("assistant"):
        elapsed_sec = msg.get("elapsed_sec")
        if isinstance(elapsed_sec, (int, float)):
            time_label = f"{elapsed_sec:.2f} detik" if elapsed_sec < 1.0 else f"{elapsed_sec:.1f} detik"
            header_txt = f"Asisten &middot; {time_label}"
        else:
            header_txt = "Asisten"
        st.markdown(f'<div class="role-label">{header_txt}</div>', unsafe_allow_html=True)
        if msg.get("abstain"):
            st.caption("Permintaan dibatasi atau berada di luar cakupan regulasi PKB Jawa Timur.")
        st.markdown(msg.get("answer") or "Maaf, tidak ada jawaban yang dapat ditampilkan.")
        render_tool_cards(msg.get("tool_calls") or [])
        render_sources(msg.get("citations") or [], dev_mode=dev_mode)

        if dev_mode:
            trace = msg.get("trace") or {}
            lat = trace.get("total_duration_ms")
            lat_txt = f"{lat:.0f} ms" if isinstance(lat, (int, float)) else "-"
            fallback_txt = "Ya" if msg.get("fallback_used") else "Tidak"
            with st.expander(f"Detail Teknis & Trace ({lat_txt})", expanded=False):
                st.caption(
                    f"Trace ID: {trace.get('trace_id', '-')} | "
                    f"Fallback ekstraktif: {fallback_txt} | "
                    f"Sufficiency: {msg.get('sufficiency', '-')}"
                )
                st.code(json.dumps(trace, indent=2, ensure_ascii=False), language="json")


def run_query(state: AppState, query: str, fast_mode: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    pipeline = state.get_pipeline()
    resp, trace, fallback_used = run_with_graceful_fallback(
        pipeline=pipeline,
        query=query,
        fast_mode=fast_mode,
        fast_method=state.fast_retrieval_method,
        allow_extractive_fallback=state.allow_fallback,
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)
    resp_dict = resp.model_dump()
    verifier = resp_dict.get("verifier") or {}
    suff = verifier.get("evidence_sufficiency_score")
    suff_str = f"{suff * 100:.0f}%" if isinstance(suff, (int, float)) else "-"

    state.trace_store.record(
        {
            "trace_id": trace.get("trace_id"),
            "query": query,
            "system_id": resp.system_id,
            "fallback_used": fallback_used,
            "abstain": resp.abstain,
            "total_duration_ms": trace.get("total_duration_ms"),
            "spans": trace.get("spans", []),
        }
    )

    return {
        "role": "assistant",
        "answer": resp_dict.get("answer", ""),
        "abstain": bool(resp_dict.get("abstain", False)),
        "citations": resp_dict.get("citations") or [],
        "tool_calls": resp_dict.get("tool_calls") or [],
        "trace": trace,
        "elapsed_sec": elapsed_sec,
        "fallback_used": fallback_used,
        "sufficiency": suff_str,
    }


def render_calculator_page(state: AppState) -> None:
    st.subheader("Kalkulator Estimasi PKB, BBNKB, & Opsen Jawa Timur")
    st.caption("Perhitungan deterministik berdasarkan Perda Provinsi Jawa Timur No. 8 Tahun 2023 jo. No. 3 Tahun 2026.")

    tab_pkb, tab_bbnkb = st.tabs(["Estimasi PKB & Opsen", "Estimasi BBNKB & Opsen"])

    with tab_pkb:
        with st.form("form_pkb"):
            col1, col2 = st.columns(2)
            with col1:
                njkb = st.number_input("NJKB (Rupiah)", min_value=1_000_000, value=200_000_000, step=5_000_000)
                ownership = st.selectbox("Urutan Kepemilikan", [1, 2, 3, 4, 5], index=0)
                wheels = st.selectbox("Jumlah Roda", [2, 3, 4, 6], index=2)
            with col2:
                bobot = st.number_input("Koefisien Bobot", min_value=0.5, max_value=3.0, value=1.0, step=0.05)
                cc = st.number_input("Kapasitas Mesin (cc)", min_value=50, value=1500, step=50)
                is_public = st.checkbox("Angkutan umum / ambulans / sosial (tarif 0,5%)", value=False)
            submitted = st.form_submit_button("Hitung PKB", use_container_width=True)

        if submitted:
            out = state.tools.estimate_pkb_opsen(
                njkb=float(njkb),
                ownership_order=int(ownership),
                bobot=float(bobot),
                wheels=int(wheels),
                cylinder_cc=int(cc),
                vehicle_category="angkutan_umum" if is_public else "pribadi",
            )
            st.markdown(
                f"""
                <div class="tool-card">
                  <div class="tool-card-title">Hasil Estimasi PKB &amp; Opsen 66%</div>
                  Dasar Pengenaan (DP PKB): <strong>{fmt_rp(out.get('dasar_pengenaan_rp'))}</strong><br/>
                  Pokok PKB ({out.get('tarif_pkb_persen')}%): <strong>{fmt_rp(out.get('pokok_pkb_rp'))}</strong><br/>
                  Opsen PKB (66% dari Pokok PKB): <strong>{fmt_rp(out.get('opsen_pkb_rp'))}</strong><br/>
                  Total Estimasi: <strong>{fmt_rp(out.get('total_pkb_dan_opsen_rp'))}</strong>
                  <div class="source-meta">{out.get('basis_hukum', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_bbnkb:
        with st.form("form_bbnkb"):
            njkb_b = st.number_input("NJKB Kendaraan (Rupiah)", min_value=1_000_000, value=250_000_000, step=5_000_000)
            penyerahan = st.radio(
                "Jenis Penyerahan",
                ["Kendaraan Baru (Penyerahan Pertama — 12%)", "Balik Nama Kendaraan Bekas (0%)"],
                index=0,
            )
            submitted_b = st.form_submit_button("Hitung BBNKB", use_container_width=True)

        if submitted_b:
            out = state.tools.estimate_bbnkb_opsen(
                njkb=float(njkb_b),
                penyerahan_ke=1 if penyerahan.startswith("Kendaraan Baru") else 2,
            )
            st.markdown(
                f"""
                <div class="tool-card">
                  <div class="tool-card-title">Hasil Estimasi BBNKB &amp; Opsen 66%</div>
                  Pokok BBNKB ({out.get('tarif_bbnkb_persen')}%): <strong>{fmt_rp(out.get('pokok_bbnkb_rp'))}</strong><br/>
                  Opsen BBNKB (66%): <strong>{fmt_rp(out.get('opsen_bbnkb_rp'))}</strong><br/>
                  Total Estimasi: <strong>{fmt_rp(out.get('total_bbnkb_dan_opsen_rp'))}</strong>
                  <div class="source-meta">{out.get('basis_hukum', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    state = get_app_state()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    # === SIDEBAR ===
    with st.sidebar:
        st.markdown("### Asisten PKB Jawa Timur")
        st.caption("Regulasi & Layanan Pajak Kendaraan Bermotor")

        if st.button("+ Percakapan Baru", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

        st.divider()
        page = st.radio("Menu", ["Tanya Jawab", "Kalkulator PKB & BBNKB"], label_visibility="collapsed")

        st.divider()
        fast_mode = st.toggle(
            "Mode Cepat (Tanpa Reranker)",
            value=False,
            help="Nonaktif = Hybrid + Cross-Encoder Reranker (lebih presisi). Aktif = Hybrid RRF saja (lebih cepat).",
        )
        dev_mode = st.toggle(
            "Mode Pengembang",
            value=False,
            help="Menampilkan latensi, trace span, dan ID chunk untuk audit.",
        )

        # Status layanan ringkas
        if state.backend == "ollama":
            online, installed = check_ollama_status(state)
            if online and installed:
                status_label = f"Status: Aktif ({state.ollama_model})"
            elif online:
                status_label = f"Status: Menunggu model {state.ollama_model}"
            else:
                status_label = "Status: Mode Ringkas (LLM Offline)"
        else:
            status_label = f"Status: Backend {state.backend}"

        st.markdown(
            f'<div class="status-box">{status_label}<br/>Sistem: {state.prod_cfg.get("selected_system", "b6_agentic_guarded")}</div>',
            unsafe_allow_html=True,
        )

    # === HALAMAN KALKULATOR ===
    if page == "Kalkulator PKB & BBNKB":
        render_calculator_page(state)
        return

    # === HALAMAN TANYA JAWAB (BERGAYA CHATGPT) ===
    if not st.session_state.messages and not st.session_state.pending_prompt:
        st.markdown(
            """
            <div class="welcome-wrap">
              <div class="welcome-title">Apa yang ingin Anda tanyakan tentang PKB Jawa Timur?</div>
              <div class="welcome-sub">
                Tanyakan seputar tarif PKB progresif, Opsen 66%, BBNKB, syarat pembayaran Samsat, atau estimasi pajak berdasarkan regulasi resmi Pemerintah Provinsi Jawa Timur.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        cols = st.columns(2)
        for idx, prompt_text in enumerate(EXAMPLE_PROMPTS):
            with cols[idx % 2]:
                if st.button(prompt_text, key=f"ex_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = prompt_text
                    st.rerun()

    # Render riwayat percakapan
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown('<div class="role-label">Anda</div>', unsafe_allow_html=True)
                st.markdown(msg["content"])
        else:
            render_assistant_message(msg, dev_mode=dev_mode)

    # Input chat di bagian bawah
    user_input = st.chat_input("Tanyakan tentang PKB, BBNKB, atau Opsen Jawa Timur...")
    active_query = user_input or st.session_state.pending_prompt

    if active_query:
        st.session_state.pending_prompt = None
        st.session_state.messages.append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown('<div class="role-label">Anda</div>', unsafe_allow_html=True)
            st.markdown(active_query)

        with st.spinner("Mencari rujukan regulasi dan menyusun jawaban..."):
            assistant_msg = run_query(state, active_query, fast_mode=fast_mode)

        st.session_state.messages.append(assistant_msg)
        render_assistant_message(assistant_msg, dev_mode=dev_mode)


if __name__ == "__main__":
    main()
