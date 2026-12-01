"""
Market Intel & Pre-Trade Decision Gate
──────────────────────────────────────
1. GPT API (4시간 주기): 암호화폐 매크로·심볼별 뉴스 요약 캐시
2. TypeSafe AI Jev (System One, 70~500ms): 비정형 뉴스/시장 상태에 대한 원자적 판단
   - 원칙: Judgments from Jev, decisions in code (Truth Table)
   - 기본 shadow_mode=True (로그·대시보드 기록만, 주문 차단 안 함)
3. data/market_intel.json atomic write → 대시보드 GET /api/intel에서 직접 조회
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
from loguru import logger

INTEL_PATH = Path(os.getenv("MARKET_INTEL_PATH", "data/market_intel.json"))
TYPESAFE_API_URL = "https://api.typesafe.ai/v1/systemone"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"

# ── TypeSafe Jev 질문 정의 & Truth Table 임계값 (한 곳에서 관리) ──────────
ADVERSE_BLOCK_THRESHOLD = 0.70    # Noul >= 0.70 → PAUSE
ADVERSE_CAUTION_THRESHOLD = 0.30  # 0.30 <= Noul < 0.70 → CAUTION

TYPESAFE_QUESTIONS = {
    "adverse_coin_event": {
        "type": "noul",
        "instructions": (
            "Does the state report a concrete, acute negative event specific to the target "
            "cryptocurrency (such as a protocol hack, exploit, exchange delisting, major regulatory "
            "enforcement action, network halt, or sudden large token unlock)?"
        ),
    },
    "macro_shock_risk": {
        "type": "choice",
        "instructions": (
            "What is the immediate macroeconomic or crypto-wide event shock risk described in the state?"
        ),
        "criteria": {
            "LOW": "Routine market conditions with no major imminent macro release or systemic shock.",
            "ELEVATED": "Notable scheduled macro event (e.g. FOMC, CPI) or moderate volatility warning.",
            "EXTREME": "Active systemic crisis, exchange insolvency, flash crash, or major shock underway.",
        },
    },
    "sentiment_bias": {
        "type": "choice",
        "instructions": "What is the overall news sentiment toward the target cryptocurrency in the state?",
        "criteria": {
            "BULLISH": "Predominantly positive catalysts, adoption, or upward momentum news.",
            "NEUTRAL": "Mixed, routine, or no significant news catalysts.",
            "BEARISH": "Predominantly negative headlines, sell pressure, or risk-off sentiment.",
        },
    },
}


@dataclass
class GateVerdict:
    verdict: str                  # "ALLOW" | "CAUTION" | "PAUSE"
    allow_trade: bool             # 실제 주문 허용 여부 (shadow_mode=True면 항상 True)
    shadow_mode: bool
    adverse_prob: Optional[float] = None
    macro_risk: str = "UNKNOWN"
    sentiment: str = "NEUTRAL"
    reason: str = ""
    evaluated_at: str = ""


def evaluate_truth_table(
    adverse_prob: Optional[float],
    macro_risk: str,
    sentiment: str,
    shadow_mode: bool = True,
) -> GateVerdict:
    """Jev의 원자적 판단을 순수 Python Truth Table로 최종 결정한다."""
    now_iso = datetime.now(timezone.utc).isoformat()
    if adverse_prob is None:
        return GateVerdict(
            verdict="ALLOW", allow_trade=True, shadow_mode=shadow_mode,
            adverse_prob=None, macro_risk=macro_risk, sentiment=sentiment,
            reason="jev_disabled_or_unavailable", evaluated_at=now_iso,
        )

    if adverse_prob >= ADVERSE_BLOCK_THRESHOLD or macro_risk == "EXTREME":
        verdict = "PAUSE"
        reason = f"adverse={adverse_prob:.2f}, macro={macro_risk}"
    elif adverse_prob >= ADVERSE_CAUTION_THRESHOLD or macro_risk == "ELEVATED":
        verdict = "CAUTION"
        reason = f"adverse={adverse_prob:.2f}, macro={macro_risk}"
    else:
        verdict = "ALLOW"
        reason = f"adverse={adverse_prob:.2f}, macro={macro_risk}"

    allow_trade = True if shadow_mode else (verdict != "PAUSE")
    return GateVerdict(
        verdict=verdict,
        allow_trade=allow_trade,
        shadow_mode=shadow_mode,
        adverse_prob=round(adverse_prob, 4),
        macro_risk=macro_risk,
        sentiment=sentiment,
        reason=reason,
        evaluated_at=now_iso,
    )


class MarketIntelStore:
    """data/market_intel.json을 atomic write로 저장/로드한다."""

    def __init__(self, path: Path = INTEL_PATH):
        self.path = path
        self._data: dict = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "updated_at": None,
            "btc_4h_trend": "WAIT",
            "global_macro_summary": "",
            "symbols": {},
        }

    def update_global(self, btc_4h_trend: str, global_macro_summary: Optional[str] = None) -> None:
        self._data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._data["btc_4h_trend"] = btc_4h_trend
        if global_macro_summary is not None:
            self._data["global_macro_summary"] = global_macro_summary
        self._save()

    def update_symbol(self, symbol: str, fields: dict) -> None:
        key = symbol.replace("/", "").replace(":USDT", "").upper()
        cur = self._data.setdefault("symbols", {}).get(key, {})
        cur.update(fields)
        cur["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._data["symbols"][key] = cur
        self._data["updated_at"] = cur["updated_at"]
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def snapshot(self) -> dict:
        return self._data


class DecisionGate:
    """GPT(4h 뉴스 요약) + TypeSafe Jev(Pre-trade System One 판단) 통합 게이트."""

    NEWS_TTL_SEC = 4 * 3600  # 4시간 캐시

    def __init__(self, store: Optional[MarketIntelStore] = None):
        self.store = store or MarketIntelStore()
        self.openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_model = os.getenv("OPENAI_INTEL_MODEL", "gpt-4.1-mini")
        self.typesafe_key = os.getenv("TYPESAFE_API_KEY", "").strip()
        self.typesafe_model = os.getenv("TYPESAFE_MODEL", "jev-latest")
        self.shadow_mode = os.getenv("DECISION_GATE_SHADOW", "true").lower() in ("true", "1", "yes")
        self._last_news_ts: float = 0.0
        self._news_cache: dict[str, str] = {}
        self._macro_summary: str = ""

    async def refresh_news_if_due(self, symbols: list[str]) -> None:
        """4시간 주기로 GPT API에서 매크로·심볼별 최신 뉴스 요약을 갱신한다."""
        if not self.openai_key:
            return
        now = time.monotonic()
        if self._last_news_ts > 0 and (now - self._last_news_ts) < self.NEWS_TTL_SEC:
            return

        clean_syms = [s.split(":")[0].replace("/", "").upper() for s in symbols]
        prompt = (
            f"Summarize the latest 24h crypto macro news (FOMC, CPI, ETF flows, exchange incidents) "
            f"and any acute coin-specific catalysts or negative events for: {', '.join(clean_syms)}. "
            f"Return ONLY valid JSON with keys 'macro' (string, max 2 sentences) and "
            f"'symbols' (object mapping each symbol to a 1-2 sentence Korean summary)."
        )
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(
                    OPENAI_RESPONSES_URL,
                    headers={
                        "Authorization": f"Bearer {self.openai_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.openai_model,
                        "tools": [{"type": "web_search_preview"}],
                        "input": prompt,
                    },
                )
                resp.raise_for_status()
                body = resp.json()
            text = self._extract_openai_text(body)
            parsed = self._parse_json_block(text)
            if parsed:
                self._macro_summary = str(parsed.get("macro", ""))
                sym_map = parsed.get("symbols", {})
                if isinstance(sym_map, dict):
                    for k, v in sym_map.items():
                        self._news_cache[k.upper()] = str(v)
                        self.store.update_symbol(k, {"news_summary": str(v)})
                self.store.update_global(
                    btc_4h_trend=self.store.snapshot().get("btc_4h_trend", "WAIT"),
                    global_macro_summary=self._macro_summary,
                )
                self._last_news_ts = now
                logger.info(f"[DecisionGate] GPT 뉴스 요약 갱신 완료 ({len(self._news_cache)}개 심볼)")
        except Exception as e:
            logger.warning(f"[DecisionGate] GPT 뉴스 갱신 실패 (기존 캐시 유지): {e}")

    @staticmethod
    def _extract_openai_text(body: dict) -> str:
        if isinstance(body.get("output_text"), str):
            return body["output_text"]
        parts = []
        for item in body.get("output", []):
            for content in item.get("content", []):
                if content.get("type") in ("output_text", "text") and content.get("text"):
                    parts.append(content["text"])
        return "\n".join(parts)

    @staticmethod
    def _parse_json_block(text: str) -> Optional[dict]:
        text = text.strip()
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None

    async def evaluate_entry(
        self,
        symbol: str,
        side: str,
        price: float,
        atr_pct: float,
        funding_rate: Optional[float],
        btc_4h_trend: str,
    ) -> GateVerdict:
        """진입 직전 TypeSafe Jev(System One)에 원자적 판단을 요청하고 Truth Table로 결정한다."""
        clean_sym = symbol.split(":")[0].replace("/", "").upper()
        news = self._news_cache.get(clean_sym, "No recent coin-specific news fetched.")
        macro = self._macro_summary or "No recent macro summary fetched."

        if not self.typesafe_key:
            verdict = evaluate_truth_table(None, "UNKNOWN", "NEUTRAL", shadow_mode=self.shadow_mode)
            self.store.update_symbol(clean_sym, {
                "jev": asdict(verdict),
            })
            return verdict

        state_text = (
            f"Target Symbol: {clean_sym}\n"
            f"Proposed Side: {side} | Current Price: {price:.6f}\n"
            f"1h Volatility (ATR%): {atr_pct:.3f}%\n"
            f"Funding Rate: {f'{funding_rate:.6f}' if funding_rate is not None else 'N/A'}\n"
            f"BTC 4h Trend: {btc_4h_trend}\n"
            f"Macro Context: {macro}\n"
            f"Coin News ({clean_sym}): {news}\n"
        )

        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(
                    TYPESAFE_API_URL,
                    headers={
                        "Authorization": f"Bearer {self.typesafe_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.typesafe_model,
                        "state": state_text,
                        "questions": TYPESAFE_QUESTIONS,
                    },
                )
                resp.raise_for_status()
                answers = resp.json().get("answers", {})

            adverse_prob = float(answers.get("adverse_coin_event", {}).get("noul", 0.0))
            macro_risk = str(answers.get("macro_shock_risk", {}).get("choice", "LOW"))
            sentiment = str(answers.get("sentiment_bias", {}).get("choice", "NEUTRAL"))

            verdict = evaluate_truth_table(
                adverse_prob=adverse_prob,
                macro_risk=macro_risk,
                sentiment=sentiment,
                shadow_mode=self.shadow_mode,
            )
            logger.info(
                f"[DecisionGate][Jev] {clean_sym} {side}: verdict={verdict.verdict} "
                f"(allow={verdict.allow_trade}, shadow={verdict.shadow_mode}) | {verdict.reason}"
            )
        except Exception as e:
            logger.warning(f"[DecisionGate][Jev] 호출 실패 — fail-open ALLOW: {e}")
            verdict = evaluate_truth_table(None, "UNKNOWN", "NEUTRAL", shadow_mode=self.shadow_mode)

        self.store.update_symbol(clean_sym, {"jev": asdict(verdict)})
        return verdict
