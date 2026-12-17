"""DecisionGate (TypeSafe Jev Truth Table + MarketIntelStore + /api/intel) 테스트."""
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.decision_gate import DecisionGate, MarketIntelStore, evaluate_truth_table


def test_truth_table_shadow_vs_live_blocking():
    # Shadow mode: PAUSE여도 allow_trade=True
    v_shadow = evaluate_truth_table(0.85, "LOW", "BEARISH", shadow_mode=True)
    assert v_shadow.verdict == "PAUSE"
    assert v_shadow.allow_trade is True

    # Live mode: PAUSE면 allow_trade=False
    v_live_block = evaluate_truth_table(0.75, "LOW", "BEARISH", shadow_mode=False)
    assert v_live_block.verdict == "PAUSE"
    assert v_live_block.allow_trade is False

    # Macro EXTREME도 PAUSE
    v_extreme = evaluate_truth_table(0.10, "EXTREME", "NEUTRAL", shadow_mode=False)
    assert v_extreme.verdict == "PAUSE"
    assert v_extreme.allow_trade is False

    # CAUTION 구간 (0.30 <= noul < 0.70)은 allow_trade=True
    v_caution = evaluate_truth_table(0.45, "ELEVATED", "NEUTRAL", shadow_mode=False)
    assert v_caution.verdict == "CAUTION"
    assert v_caution.allow_trade is True

    # 정상 구간 → ALLOW
    v_ok = evaluate_truth_table(0.05, "LOW", "BULLISH", shadow_mode=False)
    assert v_ok.verdict == "ALLOW"
    assert v_ok.allow_trade is True


@pytest.mark.asyncio
async def test_decision_gate_calls_typesafe_jev_and_updates_intel(tmp_path, monkeypatch):
    intel_file = tmp_path / "market_intel.json"
    store = MarketIntelStore(path=intel_file)
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test-key")
    monkeypatch.setenv("DECISION_GATE_SHADOW", "true")

    gate = DecisionGate(store=store)
    store.update_global("LONG_ALLOWED", "FOMC 동결 예상.")
    store.update_symbol("LINKUSDT", {"news_summary": "체인링크 대형 해킹 루머.", "funding_rate": 0.0001, "atr_pct": 0.72})

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "model": "jev-latest",
        "answers": {
            "adverse_coin_event": {"type": "noul", "noul": 0.88},
            "macro_shock_risk": {"type": "choice", "choice": "LOW", "confidence": 0.9},
            "sentiment_bias": {"type": "choice", "choice": "BEARISH", "confidence": 0.85},
        },
    }

    with patch("src.decision_gate.httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.post = AsyncMock(return_value=mock_resp)
        mock_client_cls.return_value = mock_client

        verdict = await gate.evaluate_entry(
            symbol="LINK/USDT:USDT", side="LONG", price=15.2,
            atr_pct=0.72, funding_rate=0.0001, btc_4h_trend="LONG_ALLOWED",
        )

    assert verdict.verdict == "PAUSE"
    assert verdict.allow_trade is True  # shadow_mode=True
    assert verdict.adverse_prob == pytest.approx(0.88)

    # dashboard_api /api/intel 연동 확인
    import dashboard.api.dashboard_api as api_mod
    monkeypatch.setattr(api_mod, "MARKET_INTEL_PATH", str(intel_file))
    client = TestClient(api_mod.app)
    resp = client.get("/api/intel?symbol=LINKUSDT")
    assert resp.status_code == 200
    body = resp.json()
    assert body["btc_4h_trend"] == "LONG_ALLOWED"
    assert body["symbols"]["LINKUSDT"]["jev"]["verdict"] == "PAUSE"
    assert body["symbols"]["LINKUSDT"]["funding_rate"] == pytest.approx(0.0001)


def test_detect_urgent_binance_cms(tmp_path):
    from datetime import datetime, timezone
    from src.decision_gate import detect_urgent_binance_cms

    now = datetime(2026, 12, 6, 9, 0, 0, tzinfo=timezone.utc)
    cms_dir = tmp_path / "raw" / "binance_cms" / "2026-12-06"
    cms_dir.mkdir(parents=True)
    ws_file = cms_dir / "ws.ndjson"
    ws_file.write_text(
        json.dumps({"first_seen_at": "2026-12-06T08:50:00Z", "fields": {"title": "Earn 5% APR on Simple Earn Promo"}}) + "\n"
        + json.dumps({"first_seen_at": "2026-12-06T08:55:00Z", "fields": {"title": "Binance Will Delist XYZ and Update XRP Margin Tiers"}}) + "\n",
        encoding="utf-8",
    )

    since_before = datetime(2026, 12, 6, 8, 45, 0, tzinfo=timezone.utc).timestamp()
    hit, newest, title = detect_urgent_binance_cms(["XRP/USDT:USDT"], since_ts=since_before, collector_root=tmp_path, now_utc=now)
    assert hit is True
    assert "Delist" in title or "XRP" in title
    assert newest > since_before

    # 같은 timestamp 이후로는 재트리거되지 않음
    hit2, _, _ = detect_urgent_binance_cms(["XRP/USDT:USDT"], since_ts=newest, collector_root=tmp_path, now_utc=now)
    assert hit2 is False
