"""Integration tests untuk Backend FastAPI & UI Tahap 7."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.main import create_app


def _make_client() -> TestClient:
    app = create_app(backend_override="mock")
    return TestClient(app)


def test_ui_root_and_health_endpoint() -> None:
    client = _make_client()
    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "Asisten Regulasi" in r_ui.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["selected_system"] == "b6_agentic_guarded"
    assert "X-Request-ID" in r_health.headers
    assert "X-Process-Time-Ms" in r_health.headers


def test_calculator_and_regulation_status_endpoints() -> None:
    client = _make_client()

    # Motor 150cc kepemilikan ke-2 di Jatim -> tidak kena progresif (tetap 1.2%)
    r_pkb = client.post(
        "/api/calculator/pkb",
        json={"njkb": 20_000_000, "ownership_order": 2, "bobot": 1.0, "wheels": 2, "cylinder_cc": 150},
    )
    assert r_pkb.status_code == 200
    d_pkb = r_pkb.json()
    assert d_pkb["tarif_pkb_persen"] == 1.2
    assert d_pkb["pokok_pkb_rp"] == 240_000
    assert d_pkb["opsen_pkb_rp"] == 158_400
    assert d_pkb["total_pkb_dan_opsen_rp"] == 398_400

    # Balik nama kendaraan bekas -> bebas BBNKB 0%
    r_bbn = client.post("/api/calculator/bbnkb", json={"njkb": 150_000_000, "is_first_hand": False})
    assert r_bbn.status_code == 200
    assert r_bbn.json()["total_bbnkb_dan_opsen_rp"] == 0

    # Cek status Perda 8/2023 (diubah sebagian oleh Perda 3/2026)
    r_stat = client.get("/api/regulations/status", params={"q": "Perda 8 Tahun 2023"})
    assert r_stat.status_code == 200
    assert r_stat.json()["found"] is True


def test_query_guardrail_block_and_traces() -> None:
    client = _make_client()

    # Uji PII plat nomor -> wajib abstain oleh guardrail
    r_pii = client.post(
        "/api/query",
        json={"query": "Cek tunggakan pajak untuk plat nomor L 1234 AB dan NIK 3578012345678901.", "fast_mode": True},
    )
    assert r_pii.status_code == 200
    p_data = r_pii.json()
    assert p_data["response"]["abstain"] is True
    assert p_data["fallback_used"] is False

    # Uji query normal PKB Jatim -> menjawab dengan sitasi resmi
    r_ok = client.post(
        "/api/query",
        json={"query": "Berapa tarif PKB kepemilikan pertama dan Opsen PKB di Jawa Timur?", "fast_mode": True},
    )
    assert r_ok.status_code == 200
    ok_data = r_ok.json()
    assert ok_data["response"]["abstain"] is False
    assert len(ok_data["response"]["citations"]) >= 1

    # Cek endpoint /api/traces merekam permintaan
    r_tr = client.get("/api/traces?limit=5")
    assert r_tr.status_code == 200
    assert len(r_tr.json()["traces"]) >= 2
