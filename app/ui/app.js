const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtRp(val) {
  return "Rp " + Number(val || 0).toLocaleString("id-ID");
}

// === TABS ===
$$(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".tab-btn").forEach((b) => b.classList.remove("active"));
    $$(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`#tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "traces") loadTraces();
  });
});

// === HEALTH CHECK ===
async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    $("#pillSystem").textContent = `Sistem: ${data.selected_system}`;
    $("#pillIndex").textContent = data.faiss_index_ready ? "FAISS: 8.605 Chunks" : "FAISS: Belum Ada";
    $("#pillIndex").className = `pill ${data.faiss_index_ready ? "pill-ok" : "pill-warn"}`;

    const ol = data.ollama || {};
    if (ol.online && ol.model_installed) {
      $("#pillOllama").textContent = `LLM: ${ol.model} (Online)`;
      $("#pillOllama").className = "pill pill-ok";
    } else if (ol.online && !ol.model_installed) {
      $("#pillOllama").textContent = `Ollama Online (pull ${ol.model})`;
      $("#pillOllama").className = "pill pill-warn";
    } else {
      $("#pillOllama").textContent = "LLM Offline (Mode Fallback Aktif)";
      $("#pillOllama").className = "pill pill-warn";
    }
  } catch (err) {
    $("#pillOllama").textContent = "API Tidak Terhubung";
    $("#pillOllama").className = "pill pill-warn";
  }
}

// === CHAT ===
function appendUserMessage(text) {
  const wrap = document.createElement("div");
  wrap.className = "msg msg-user";
  wrap.textContent = text;
  $("#chatMessages").appendChild(wrap);
  $("#chatMessages").scrollTop = $("#chatMessages").scrollHeight;
}

function appendLoadingMessage() {
  const wrap = document.createElement("div");
  wrap.className = "msg msg-assistant";
  wrap.id = "loadingMsg";
  wrap.innerHTML = `<div class="msg-header"><span class="badge badge-info">Memproses...</span></div><div class="msg-body">Menjalankan Guardrail → Query Planner → Retrieval FAISS+BM25 → Tools → LLM → Verifier...</div>`;
  $("#chatMessages").appendChild(wrap);
  $("#chatMessages").scrollTop = $("#chatMessages").scrollHeight;
}

function statusBadgeClass(status) {
  const s = (status || "").toLowerCase();
  if (s.includes("dicabut")) return "badge-danger";
  if (s.includes("diubah") || s.includes("verifikasi")) return "badge-warn";
  return "badge-ok";
}

function appendAssistantMessage(payload) {
  const loading = $("#loadingMsg");
  if (loading) loading.remove();

  const resp = payload.response || {};
  const trace = payload.trace || {};
  const fallback = Boolean(payload.fallback_used);

  const badges = [];
  if (resp.abstain) {
    badges.push(`<span class="badge badge-danger">ABSTAIN / GUARDRAIL</span>`);
  } else if (fallback) {
    badges.push(`<span class="badge badge-warn">FALLBACK EKSTRAKTIF</span>`);
  } else {
    badges.push(`<span class="badge badge-ok">TERVERIFIKASI</span>`);
  }
  if (resp.verifier && typeof resp.verifier.evidence_sufficiency_score === "number") {
    badges.push(`<span class="badge badge-info">Sufficiency: ${(resp.verifier.evidence_sufficiency_score * 100).toFixed(0)}%</span>`);
  }
  if (resp.valid_time) {
    badges.push(`<span class="badge ${statusBadgeClass(resp.valid_time)}">Berlaku: ${escHtml(resp.valid_time)}</span>`);
  }

  let toolsHtml = "";
  if (resp.tool_calls && resp.tool_calls.length > 0) {
    const items = resp.tool_calls
      .map(
        (tc) =>
          `<div class="cit-item"><strong>Tool: <code>${escHtml(tc.tool_name)}</code></strong> (${tc.allowed ? "diizinkan" : "diblokir"})<br/><pre class="trace-pre">${escHtml(JSON.stringify(tc.output, null, 2))}</pre></div>`
      )
      .join("");
    toolsHtml = `<div class="section-box"><div class="section-box-title">🛠️ Hasil Tool Terverifikasi (${resp.tool_calls.length})</div>${items}</div>`;
  }

  let citsHtml = "";
  if (resp.citations && resp.citations.length > 0) {
    const items = resp.citations
      .map(
        (c) => `
        <div class="cit-item">
          <div><strong>${escHtml(c.title || c.doc_id)}</strong>
          <span class="badge ${statusBadgeClass(c.validity_status)}">${escHtml(c.validity_status || "berlaku")}</span></div>
          <div class="muted">Pasal/Bagian: ${escHtml(c.pasal_or_section || "-")} · Chunk: <code>${escHtml(c.chunk_id || "-")}</code></div>
        </div>`
      )
      .join("");
    citsHtml = `<div class="section-box"><div class="section-box-title">📚 Sitasi Dokumen Resmi (${resp.citations.length})</div>${items}</div>`;
  }

  const latencyMs = trace.total_duration_ms ? `${Number(trace.total_duration_ms).toFixed(0)} ms` : "-";
  const traceHtml = `
    <details class="trace-details">
      <summary>Lihat Trace &amp; Latensi (${latencyMs} · ${escHtml(resp.trace_id || "-")})</summary>
      <pre class="trace-pre">${escHtml(JSON.stringify(trace, null, 2))}</pre>
    </details>`;

  const wrap = document.createElement("div");
  wrap.className = "msg msg-assistant";
  wrap.innerHTML = `
    <div class="msg-header">${badges.join(" ")}</div>
    <div class="msg-body">${escHtml(resp.answer || "(tidak ada jawaban)")}</div>
    ${toolsHtml}
    ${citsHtml}
    ${traceHtml}
  `;
  $("#chatMessages").appendChild(wrap);
  $("#chatMessages").scrollTop = $("#chatMessages").scrollHeight;
}

async function submitQuery(queryText) {
  const q = queryText.trim();
  if (!q) return;
  appendUserMessage(q);
  appendLoadingMessage();
  $("#sendBtn").disabled = true;

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, fast_mode: $("#fastModeToggle").checked }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal memproses permintaan.");
    appendAssistantMessage(data);
  } catch (err) {
    const loading = $("#loadingMsg");
    if (loading) loading.remove();
    appendAssistantMessage({
      response: { answer: `Terjadi kesalahan koneksi API: ${err.message}`, abstain: true, valid_time: "Error" },
      trace: {},
    });
  } finally {
    $("#sendBtn").disabled = false;
  }
}

$("#chatForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#queryInput").value;
  $("#queryInput").value = "";
  submitQuery(q);
});

$("#queryInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("#chatForm").requestSubmit();
  }
});

$$(".prompt-chip").forEach((btn) => {
  btn.addEventListener("click", () => submitQuery(btn.dataset.q));
});

// === CALCULATOR PKB & BBNKB ===
$("#pkbCalcForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const box = $("#pkbResult");
  const [wheelsStr, ccStr] = ($("#pkbVehicleType").value || "4:1500").split(":");
  try {
    const res = await fetch("/api/calculator/pkb", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        njkb: Number($("#pkbNjkb").value),
        ownership_order: Number($("#pkbOwnership").value),
        bobot: Number($("#pkbBobot").value),
        wheels: Number(wheelsStr),
        cylinder_cc: Number(ccStr),
        is_public_transport: $("#pkbPublic").checked,
      }),
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.detail);
    box.classList.remove("hidden");
    box.innerHTML = `
      <div><strong>Estimasi Total PKB + Opsen 66%</strong></div>
      <div class="calc-total">${fmtRp(d.total_pkb_dan_opsen_rp)}</div>
      <div>• Dasar Pengenaan (NJKB × Bobot): <strong>${fmtRp(d.dasar_pengenaan_rp)}</strong></div>
      <div>• Pokok PKB (${d.tarif_pkb_persen}%): <strong>${fmtRp(d.pokok_pkb_rp)}</strong></div>
      <div>• Opsen PKB (${d.opsen_pkb_persen ?? 66}% dari Pokok PKB): <strong>${fmtRp(d.opsen_pkb_rp)}</strong></div>
      <div>• Dasar Hukum: <strong>${escHtml(d.basis_hukum || "-")}</strong></div>
      <div class="muted" style="margin-top:6px;">${escHtml(d.catatan || "")}</div>
    `;
  } catch (err) {
    box.classList.remove("hidden");
    box.innerHTML = `<span class="badge badge-danger">Error</span> ${escHtml(err.message)}`;
  }
});

$("#bbnkbCalcForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const box = $("#bbnkbResult");
  try {
    const res = await fetch("/api/calculator/bbnkb", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        njkb: Number($("#bbnkbNjkb").value),
        is_first_hand: $("#bbnkbFirstHand").value === "true",
      }),
    });
    const d = await res.json();
    if (!res.ok) throw new Error(d.detail);
    box.classList.remove("hidden");
    box.innerHTML = `
      <div><strong>Estimasi Total BBNKB + Opsen 66%</strong></div>
      <div class="calc-total">${fmtRp(d.total_bbnkb_dan_opsen_rp)}</div>
      <div>• Pokok BBNKB (${d.tarif_bbnkb_persen}%): <strong>${fmtRp(d.pokok_bbnkb_rp)}</strong></div>
      <div>• Opsen BBNKB (${d.opsen_bbnkb_persen ?? 0}% dari Pokok): <strong>${fmtRp(d.opsen_bbnkb_rp)}</strong></div>
      <div>• Dasar Hukum: <strong>${escHtml(d.basis_hukum || "-")}</strong></div>
    `;
  } catch (err) {
    box.classList.remove("hidden");
    box.innerHTML = `<span class="badge badge-danger">Error</span> ${escHtml(err.message)}`;
  }
});

$("#regStatusForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const box = $("#regStatusResult");
  const q = $("#regQueryInput").value.trim();
  try {
    const res = await fetch(`/api/regulations/status?q=${encodeURIComponent(q)}`);
    const d = await res.json();
    if (!res.ok) throw new Error(d.detail);
    box.classList.remove("hidden");
    if (!d.found || !d.matched_regulations.length) {
      box.innerHTML = `Tidak ditemukan kecocokan langsung untuk <strong>${escHtml(q)}</strong> di register korpus.`;
      return;
    }
    box.innerHTML = d.matched_regulations
      .map(
        (m) => `
        <div class="cit-item">
          <strong>${escHtml(m.title)}</strong>
          <span class="badge ${statusBadgeClass(m.validity_status)}">${escHtml(m.validity_status)}</span>
          <div class="muted">${escHtml(m.notes || "")}</div>
        </div>`
      )
      .join("");
  } catch (err) {
    box.classList.remove("hidden");
    box.innerHTML = `<span class="badge badge-danger">Error</span> ${escHtml(err.message)}`;
  }
});

// === TRACES ===
async function loadTraces() {
  const tbody = $("#tracesTbody");
  try {
    const res = await fetch("/api/traces?limit=30");
    const data = await res.json();
    const rows = data.traces || [];
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted center">Belum ada permintaan tercatat.</td></tr>`;
      return;
    }
    tbody.innerHTML = rows
      .map((t) => {
        const statusBadge = t.abstain
          ? `<span class="badge badge-danger">Abstain</span>`
          : t.fallback_used
          ? `<span class="badge badge-warn">Fallback</span>`
          : `<span class="badge badge-ok">OK</span>`;
        const suf = typeof t.sufficiency === "number" ? `${(t.sufficiency * 100).toFixed(0)}%` : "-";
        return `<tr>
          <td>${escHtml((t.timestamp || "").replace("T", " ").replace("+00:00", ""))}</td>
          <td><code>${escHtml(t.trace_id || "-")}</code></td>
          <td>${escHtml((t.query || "").slice(0, 75))}</td>
          <td>${t.fast_mode ? "Fast Hybrid" : "Hybrid+Rerank"}</td>
          <td>${statusBadge}</td>
          <td>${t.num_citations || 0} cit · ${t.num_tools || 0} tool</td>
          <td>${suf}</td>
          <td>${Number(t.total_duration_ms || 0).toFixed(0)} ms</td>
        </tr>`;
      })
      .join("");
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="8" class="muted center">Gagal memuat trace: ${escHtml(err.message)}</td></tr>`;
  }
}

$("#refreshTracesBtn").addEventListener("click", loadTraces);

// Init
refreshHealth();
