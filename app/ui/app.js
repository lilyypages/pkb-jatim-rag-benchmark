const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

let devMode = false;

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

function friendlyStatus(status) {
  const s = (status || "").toLowerCase();
  if (s.includes("dicabut")) return { label: "Sudah Dicabut", cls: "badge-danger" };
  if (s.includes("diubah")) return { label: "Diubah Sebagian", cls: "badge-warn" };
  if (s.includes("periodik")) return { label: "Program Periodik", cls: "badge-info" };
  if (s.includes("verifikasi")) return { label: "Referensi Historis", cls: "badge-warn" };
  return { label: "Berlaku", cls: "badge-ok" };
}

function applyDevModeVisibility() {
  $$(".dev-only").forEach((el) => {
    if (devMode) el.classList.remove("hidden");
    else el.classList.add("hidden");
  });
  if (!devMode && $("#tab-traces").classList.contains("active")) {
    $$(".tab-btn")[0].click();
  }
}

$("#devModeToggle").addEventListener("change", (e) => {
  devMode = Boolean(e.target.checked);
  applyDevModeVisibility();
});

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
    $("#pillSystem").textContent = data.selected_system;
    $("#pillIndex").textContent = data.faiss_index_ready ? "FAISS 8.605" : "Index Belum Ada";

    const ol = data.ollama || {};
    if (ol.online && ol.model_installed) {
      $("#pillStatus").textContent = "● Layanan Aktif";
      $("#pillStatus").className = "pill pill-ok";
    } else if (ol.online && !ol.model_installed) {
      $("#pillStatus").textContent = "● Model Belum Diunduh";
      $("#pillStatus").className = "pill pill-warn";
    } else {
      $("#pillStatus").textContent = "● Mode Ringkas (Offline)";
      $("#pillStatus").className = "pill pill-warn";
    }
  } catch (err) {
    $("#pillStatus").textContent = "● Layanan Offline";
    $("#pillStatus").className = "pill pill-warn";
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
  wrap.innerHTML = `<div class="msg-body muted">Sedang mencari rujukan regulasi resmi &amp; menyusun jawaban...</div>`;
  $("#chatMessages").appendChild(wrap);
  $("#chatMessages").scrollTop = $("#chatMessages").scrollHeight;
}

function renderToolSummary(toolCalls) {
  if (!toolCalls || !toolCalls.length) return "";
  const cards = [];
  for (const tc of toolCalls) {
    if (!tc.allowed || !tc.output) continue;
    const o = tc.output;
    if (tc.tool_name === "estimate_pkb_opsen" && o.total_pkb_dan_opsen_rp != null) {
      cards.push(`
        <div class="tool-summary-card">
          <strong>Estimasi Perhitungan PKB &amp; Opsen 66%</strong><br/>
          Pokok PKB (${o.tarif_pkb_persen}%): <strong>${fmtRp(o.pokok_pkb_rp)}</strong> ·
          Opsen 66%: <strong>${fmtRp(o.opsen_pkb_rp)}</strong><br/>
          Total Estimasi: <strong>${fmtRp(o.total_pkb_dan_opsen_rp)}</strong>
          <div class="muted">${escHtml(o.basis_hukum || "")}</div>
        </div>
      `);
    } else if (tc.tool_name === "estimate_bbnkb_opsen" && o.total_bbnkb_dan_opsen_rp != null) {
      cards.push(`
        <div class="tool-summary-card">
          <strong>Estimasi BBNKB &amp; Opsen 66%</strong><br/>
          Pokok BBNKB (${o.tarif_bbnkb_persen}%): <strong>${fmtRp(o.pokok_bbnkb_rp)}</strong> ·
          Total: <strong>${fmtRp(o.total_bbnkb_dan_opsen_rp)}</strong>
          <div class="muted">${escHtml(o.basis_hukum || "")}</div>
        </div>
      `);
    }
  }
  return cards.join("");
}

function renderSources(citations) {
  if (!citations || !citations.length) return "";
  // Deduplikasi sumber berdasarkan judul + pasal
  const seen = new Set();
  const unique = [];
  for (const c of citations) {
    const key = `${c.title || c.doc_id}||${c.pasal_or_section || ""}`;
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(c);
    }
  }

  const items = unique
    .map((c) => {
      const title = c.title || c.doc_id || "Dokumen Resmi";
      const pasal = (c.pasal_or_section || "").trim();
      const showPasal = pasal && pasal.toLowerCase() !== title.toLowerCase();
      const st = friendlyStatus(c.validity_status);
      return `
        <div class="source-chip">
          <div>
            <div class="source-title">${escHtml(title)}</div>
            ${showPasal ? `<div class="source-sub">Bagian: ${escHtml(pasal)}</div>` : ""}
            <div class="source-sub dev-only ${devMode ? "" : "hidden"}">Chunk: <code>${escHtml(c.chunk_id || "-")}</code></div>
          </div>
          <span class="badge ${st.cls}">${st.label}</span>
        </div>`;
    })
    .join("");

  return `<div class="sources-box"><div class="sources-title">📚 Sumber Resmi</div>${items}</div>`;
}

function appendAssistantMessage(payload) {
  const loading = $("#loadingMsg");
  if (loading) loading.remove();

  const resp = payload.response || {};
  const trace = payload.trace || {};
  const fallback = Boolean(payload.fallback_used);

  // Header ringkas: tampilkan peringatan hanya jika Abstain; badge teknis hanya di Mode Riset
  let headerHtml = "";
  if (resp.abstain) {
    headerHtml = `<div class="msg-header"><span class="badge badge-danger">Permintaan Dibatasi / Di Luar Cakupan</span></div>`;
  } else {
    const devBadges = [];
    if (fallback) devBadges.push(`<span class="badge badge-warn">Fallback Ekstraktif</span>`);
    if (resp.verifier && typeof resp.verifier.evidence_sufficiency_score === "number") {
      devBadges.push(`<span class="badge badge-info">Sufficiency: ${(resp.verifier.evidence_sufficiency_score * 100).toFixed(0)}%</span>`);
    }
    if (resp.valid_time && !resp.valid_time.toLowerCase().includes("fallback")) {
      const st = friendlyStatus(resp.valid_time);
      devBadges.push(`<span class="badge ${st.cls}">${escHtml(resp.valid_time)}</span>`);
    }
    if (devBadges.length) {
      headerHtml = `<div class="msg-header dev-only ${devMode ? "" : "hidden"}">${devBadges.join(" ")}</div>`;
    }
  }

  const toolsHtml = renderToolSummary(resp.tool_calls);
  const citsHtml = renderSources(resp.citations);

  const latencyMs = trace.total_duration_ms ? `${Number(trace.total_duration_ms).toFixed(0)} ms` : "-";
  const traceHtml = `
    <details class="trace-details dev-only ${devMode ? "" : "hidden"}">
      <summary>Lihat Trace &amp; Latensi (${latencyMs} · ${escHtml(resp.trace_id || "-")})</summary>
      <pre class="trace-pre">${escHtml(JSON.stringify(trace, null, 2))}</pre>
    </details>`;

  const wrap = document.createElement("div");
  wrap.className = "msg msg-assistant";
  wrap.innerHTML = `
    ${headerHtml}
    <div class="msg-body">${escHtml(resp.answer || "Maaf, tidak ada jawaban yang dapat ditampilkan.")}</div>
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
      response: { answer: `Terjadi kesalahan koneksi ke layanan: ${err.message}`, abstain: true },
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
      .map((m) => {
        const st = friendlyStatus(m.validity_status);
        return `
          <div class="source-chip">
            <div>
              <div class="source-title">${escHtml(m.title)}</div>
              <div class="source-sub">${escHtml(m.notes || "")}</div>
            </div>
            <span class="badge ${st.cls}">${st.label}</span>
          </div>`;
      })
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
applyDevModeVisibility();
refreshHealth();
