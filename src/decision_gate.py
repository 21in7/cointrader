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

import gzip
import json
import os
import re
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import httpx
from loguru import logger

INTEL_PATH = Path(os.getenv("MARKET_INTEL_PATH", "data/market_intel.json"))
LAB_COLLECTOR_ROOT = Path(os.getenv("LAB_COLLECTOR_ROOT", str(Path.home() / "lab-forward" / "collector")))
TYPESAFE_API_URL = "https://api.typesafe.ai/v1/systemone"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"

# ── TypeSafe Jev 질문 정의 & Truth Table 임계값 (한 곳에서 관리) ──────────
ADVERSE_BLOCK_THRESHOLD = 0.70    # Noul >= 0.70 → PAUSE
ADVERSE_CAUTION_THRESHOLD = 0.35  # 0.35 <= Noul < 0.70 → CAUTION
CAUTION_SIZE_MULT = 0.60          # CAUTION 시 동적 사이징 리스크 배수

TYPESAFE_QUESTIONS = {
    "adverse_coin_event": {
        "type": "noul",
        "instructions": (
            "Does the state report a concrete, acute catalyst specific to the target cryptocurrency "
            "that DIRECTLY OPPOSES the Proposed Side? "
            "If Proposed Side is LONG: acute negative catalysts (hack, exploit, delisting, network halt, "
            "major regulatory enforcement, or imminent large token unlock). "
            "If Proposed Side is SHORT: acute bullish short-squeeze catalysts (major tier-1 exchange listing, "
            "spot ETF approval, surprise mega-partnership, or token burn/buyback shock). "
            "IMPORTANT: Negative coin news does NOT oppose a SHORT trade, and routine price moves do NOT count."
        ),
    },
    "macro_shock_risk": {
        "type": "choice",
        "instructions": (
            "Is there an ACTIVE systemic crypto/financial crisis underway in the state? "
            "NOTE: Routine scheduled macro releases (FOMC, CPI, JOLTS, NFP) and Fear & Greed index readings "
            "(even Extreme Fear like 10-20) are NOT systemic crises and must be classified as LOW."
        ),
        "criteria": {
            "LOW": "Normal market, routine FOMC/CPI/JOLTS releases, or Fear & Greed sentiment readings without a systemic breakdown.",
            "ELEVATED": "Unscheduled emergency central bank intervention, major regulatory ban announcement, or localized exchange outage.",
            "EXTREME": "Active systemic crisis underway: major exchange insolvency/withdrawal halt, USDT/USDC depeg (>1%), or market-wide flash crash.",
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
    size_multiplier: float = 1.0  # 동적 사이징 리스크 배수 (ALLOW=1.0, CAUTION=0.6, PAUSE=0.0; shadow시 1.0)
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
            size_multiplier=1.0,
            reason="jev_disabled_or_unavailable", evaluated_at=now_iso,
        )

    if adverse_prob >= ADVERSE_BLOCK_THRESHOLD or macro_risk == "EXTREME":
        verdict = "PAUSE"
        raw_mult = 0.0
        reason = f"opposing={adverse_prob:.2f}, crisis={macro_risk}"
    elif adverse_prob >= ADVERSE_CAUTION_THRESHOLD or macro_risk == "ELEVATED":
        verdict = "CAUTION"
        raw_mult = CAUTION_SIZE_MULT
        reason = f"opposing={adverse_prob:.2f}, crisis={macro_risk}"
    else:
        verdict = "ALLOW"
        raw_mult = 1.0
        reason = f"opposing={adverse_prob:.2f}, crisis={macro_risk}"

    allow_trade = True if shadow_mode else (verdict != "PAUSE")
    size_mult = 1.0 if shadow_mode else raw_mult
    return GateVerdict(
        verdict=verdict,
        allow_trade=allow_trade,
        shadow_mode=shadow_mode,
        adverse_prob=round(adverse_prob, 4),
        macro_risk=macro_risk,
        sentiment=sentiment,
        size_multiplier=size_mult,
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


def _iter_ndjson_files(directory: Path) -> list[Path]:
    """디렉토리 내 .ndjson 및 .ndjson.gz 파일을 반환한다 (macOS ._* 메타파일 제외)."""
    if not directory.exists():
        return []
    files = [
        p for p in sorted(directory.iterdir())
        if p.is_file()
        and not p.name.startswith("._")
        and (p.name.endswith(".ndjson") or p.name.endswith(".ndjson.gz"))
    ]
    return files


def _read_ndjson_lines(path: Path) -> list[str]:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            return [ln for ln in f.read().splitlines() if ln.strip()]
    return [ln for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]


def load_lab_collector_context(
    symbols: list[str],
    collector_root: Optional[Path] = None,
    now_utc: Optional[datetime] = None,
) -> str:
    """~/lab-forward/collector/의 최근 48시간 1차 소스(FNG, Binance CMS, Fed/SEC RSS, FOMC/BLS, GDELT)를 요약 텍스트로 읽는다."""
    root = collector_root or LAB_COLLECTOR_ROOT
    if not root.exists():
        return ""

    now = now_utc or datetime.now(timezone.utc)
    cutoff_past = now - timedelta(hours=48)
    cutoff_future = now + timedelta(hours=48)
    dates = [(now - timedelta(days=d)).strftime("%Y-%m-%d") for d in (0, 1)]
    tickers = {s.split(":")[0].replace("/USDT", "").replace("USDT", "").upper() for s in symbols}
    tickers.add("BTC")

    sections: list[str] = []

    def _parse_iso(val: object) -> Optional[datetime]:
        if not val or not isinstance(val, str):
            return None
        try:
            dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    # 1. Crypto Fear & Greed Index
    raw_dir = root / "raw"
    for d in dates:
        files = _iter_ndjson_files(raw_dir / "fng" / d)
        if files:
            try:
                lines = _read_ndjson_lines(files[-1])
                if lines:
                    obj = json.loads(lines[-1])
                    series = (obj.get("series") or {}).get("fng") or []
                    if series:
                        ts, val = series[-1]
                        sections.append(f"- Fear & Greed Index (alternative.me): {val} ({ts[:10]})")
                        break
            except Exception:
                pass

    # 2. Binance CMS official announcements
    cms_titles: list[str] = []
    seen_cms: set[str] = set()
    for d in dates:
        for f in _iter_ndjson_files(raw_dir / "binance_cms" / d):
            try:
                for ln in _read_ndjson_lines(f):
                    obj = json.loads(ln)
                    fields = obj.get("fields") or {}
                    title = str(fields.get("title") or "").strip()
                    if title and title not in seen_cms:
                        seen_cms.add(title)
                        cat = fields.get("catalogName") or "Notice"
                        cms_titles.append(f"[{cat}] {title}")
            except Exception:
                continue
    if cms_titles:
        sections.append("- Binance Official CMS (last 48h):\n  " + "\n  ".join(cms_titles[-8:]))

    # 3. Fed RSS & SEC RSS
    for src_name, label in (("fed_rss", "Federal Reserve RSS"), ("sec_rss", "SEC RSS")):
        items_out: list[str] = []
        seen_t: set[str] = set()
        for d in dates:
            for f in _iter_ndjson_files(raw_dir / src_name / d):
                try:
                    lines = _read_ndjson_lines(f)
                    if not lines:
                        continue
                    obj = json.loads(lines[-1])
                    for it in obj.get("items") or []:
                        title = str(it.get("title") or "").strip()
                        pub = _parse_iso(it.get("published_at_src"))
                        if not title or title in seen_t:
                            continue
                        if pub and pub < cutoff_past:
                            continue
                        seen_t.add(title)
                        dt_s = pub.strftime("%Y-%m-%d") if pub else d
                        items_out.append(f"[{dt_s}] {title}")
                except Exception:
                    continue
        if items_out:
            sections.append(f"- {label} (last 48h):\n  " + "\n  ".join(items_out[:5]))

    # 4. clean/events.parquet (FOMC/BLS schedule + symbol-matched GDELT GKG)
    events_pq = root / "clean" / "events.parquet"
    if events_pq.exists():
        try:
            import pandas as pd
            df = pd.read_parquet(
                events_pq,
                columns=["source", "title", "published_at_src", "scheduled_at", "symbols"],
            )
            sched_lines: list[str] = []
            for _, row in df[df["source"].isin(["fomc_calendar", "bls_ics"])].iterrows():
                dt = _parse_iso(row.get("scheduled_at")) or _parse_iso(row.get("published_at_src"))
                if dt and cutoff_past <= dt <= cutoff_future:
                    sched_lines.append(f"[{row['source']} {dt.strftime('%Y-%m-%d %H:%M UTC')}] {row['title']}")
            if sched_lines:
                sections.append("- Official FOMC/BLS Schedule (±48h):\n  " + "\n  ".join(dict.fromkeys(sched_lines[:6])))

            gdelt_lines: list[str] = []
            gdelt_df = df[df["source"] == "gdelt_gkg"]
            for _, row in gdelt_df.tail(2500).iterrows():
                sym_str = str(row.get("symbols") or "")
                row_syms = {x.strip().upper() for x in sym_str.split(",") if x.strip()}
                if not (row_syms & tickers):
                    continue
                pub = _parse_iso(row.get("published_at_src"))
                if pub and pub < cutoff_past:
                    continue
                title = str(row.get("title") or "").strip()
                if title:
                    gdelt_lines.append(f"[{','.join(sorted(row_syms & tickers))}] {title}")
            if gdelt_lines:
                uniq = list(dict.fromkeys(reversed(gdelt_lines)))[:10]
                sections.append("- GDELT GKG Crypto Headlines (last 48h):\n  " + "\n  ".join(uniq))
        except Exception as e:
            logger.debug(f"[DecisionGate] events.parquet 읽기 스킵: {e}")

    return "\n".join(sections)


_URGENT_CMS_KEYWORDS = (
    "delist", "removal", "suspend", "halt", "hack", "exploit",
    "will list", "new listing", "maintenance", "leverage", "margin",
    "emergency", "depeg", "insolvency",
)


def detect_urgent_binance_cms(
    symbols: list[str],
    since_ts: float,
    collector_root: Optional[Path] = None,
    now_utc: Optional[datetime] = None,
) -> tuple[bool, float, str]:
    """
    ~/lab-forward/collector/raw/binance_cms/{today}/ws.ndjson에서
    since_ts 이후 도착한 긴급 공지(상폐·상장·중단·점검 또는 대상 심볼 언급)를 감지한다.
    Returns: (is_urgent, latest_seen_ts, matched_title)
    """
    root = collector_root or LAB_COLLECTOR_ROOT
    now = now_utc or datetime.now(timezone.utc)
    today_dir = root / "raw" / "binance_cms" / now.strftime("%Y-%m-%d")
    if not today_dir.exists():
        return False, since_ts, ""

    files = _iter_ndjson_files(today_dir)
    if not files:
        return False, since_ts, ""

    # 빠른 mtime 체크: 파일 자체가 변경되지 않았으면 즉시 반환
    try:
        latest_mtime = max(f.stat().st_mtime for f in files)
    except OSError:
        return False, since_ts, ""
    if since_ts > 0 and latest_mtime <= since_ts:
        return False, since_ts, ""

    tickers = {s.split(":")[0].replace("/USDT", "").replace("USDT", "").upper() for s in symbols}
    tickers.add("BTC")

    newest_ts = since_ts
    urgent_title = ""
    for f in files:
        try:
            for ln in _read_ndjson_lines(f):
                obj = json.loads(ln)
                seen_iso = obj.get("first_seen_at")
                if not seen_iso:
                    continue
                try:
                    dt = datetime.fromisoformat(str(seen_iso).replace("Z", "+00:00"))
                    ts = dt.timestamp()
                except ValueError:
                    continue
                if ts <= since_ts:
                    continue
                if ts > newest_ts:
                    newest_ts = ts
                title = str((obj.get("fields") or {}).get("title") or "").strip()
                low = title.lower()
                hit_kw = any(k in low for k in _URGENT_CMS_KEYWORDS)
                hit_sym = any(re.search(rf"\b{re.escape(t)}\b", title.upper()) for t in tickers)
                if title and (hit_kw or hit_sym):
                    urgent_title = title
        except Exception:
            continue

    return bool(urgent_title), max(newest_ts, latest_mtime), urgent_title


class DecisionGate:
    """GPT(2h + CMS 즉시 트리거 뉴스 요약) + TypeSafe Jev(Pre-trade System One 판단) 통합 게이트."""

    NEWS_TTL_SEC = int(os.getenv("NEWS_REFRESH_TTL_SEC", str(2 * 3600)))  # 기본 2시간 캐시
    URGENT_COOLDOWN_SEC = 300  # 긴급 CMS 트리거 최소 간격 5분

    def __init__(self, store: Optional[MarketIntelStore] = None):
        self.store = store or MarketIntelStore()
        self.openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_model = os.getenv("OPENAI_INTEL_MODEL", "gpt-6.1-terra")
        self.typesafe_key = os.getenv("TYPESAFE_API_KEY", "").strip()
        self.typesafe_model = os.getenv("TYPESAFE_MODEL", "jev-latest")
        self.shadow_mode = os.getenv("DECISION_GATE_SHADOW", "true").lower() in ("true", "1", "yes")
        self._last_news_ts: float = 0.0
        self._last_cms_seen_ts: float = time.time()
        self._news_cache: dict[str, str] = {}
        self._macro_summary: str = ""

    async def refresh_news_if_due(self, symbols: list[str], force: bool = False) -> None:
        """2시간 주기 또는 Binance CMS 긴급 공지 감지 시 GPT API에서 최신 뉴스 요약을 갱신한다."""
        if not self.openai_key:
            return
        now = time.monotonic()
        urgent_hit = False
        urgent_title = ""
        if not force and self._last_news_ts > 0 and (now - self._last_news_ts) < self.NEWS_TTL_SEC:
            urgent_hit, new_cms_ts, urgent_title = detect_urgent_binance_cms(
                symbols, self._last_cms_seen_ts
            )
            self._last_cms_seen_ts = new_cms_ts
            if not urgent_hit or (now - self._last_news_ts) < self.URGENT_COOLDOWN_SEC:
                return
            logger.info(f"[DecisionGate] Binance CMS 긴급 공지 감지 → 즉시 뉴스 갱신: {urgent_title[:100]}")

        clean_syms = [s.split(":")[0].replace("/", "").upper() for s in symbols]
        if "BTCUSDT" not in clean_syms:
            clean_syms = ["BTCUSDT"] + clean_syms
        now_kst = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M KST")
        local_ctx = load_lab_collector_context(clean_syms)
        if local_ctx:
            source_instruction = (
                "Use BOTH the verified local collector feed below AND web search to verify actual news "
                "published within the last 48 hours. "
            )
            collector_block = (
                f"\n\nVERIFIED LOCAL COLLECTOR FEED (primary sources collected in real time — prioritize these):\n"
                f"{local_ctx}\n"
            )
        else:
            source_instruction = (
                "Use web search to verify actual news published within the last 48 hours. "
                "Do NOT mention missing local feeds. "
            )
            collector_block = ""
        prompt = (
            f"Current time is {now_kst} (Korea Standard Time, UTC+9). "
            f"{source_instruction}"
            f"STRICT ANTI-HALLUCINATION RULES: "
            f"(1) Report ONLY facts directly observed in the search results"
            f"{' or local collector feed' if local_ctx else ''}. "
            f"(2) NEVER invent, extrapolate, or guess FOMC rate decisions, CPI numbers, ETF flows, hacks, or dates. "
            f"(3) Every reported event MUST include the source name in parentheses, e.g., (Binance CMS), (Fed RSS), (SEC), (GDELT), (Reuters), (CoinDesk). "
            f"(4) Ignore routine price or percentage moves and older historical incidents. "
            f"Focus strictly on concrete catalysts or acute risks: FOMC/CPI/macro releases, Fear & Greed extremes, "
            f"BTC ETF flows, exchange incidents/announcements, hacks, regulatory actions, delistings, major token unlocks, "
            f"or protocol upgrades for: {', '.join(clean_syms)}. "
            f"If no verified macro event exists in the last 48h, summarize only the verified Fear & Greed index if present, "
            f"otherwise write '최근 48시간 주요 거시 이벤트 없음' for 'macro'. "
            f"If no verified coin-specific event exists in the last 48h, write '특이 이슈/악재 없음'. "
            f"Write all dates and times in KST (한국 시간). "
            f"Return ONLY valid JSON with keys 'macro' (Korean, max 2 sentences) and "
            f"'symbols' (object mapping each symbol to a 1-2 sentence Korean summary)."
            f"{collector_block}"
        )
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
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
                self._macro_summary = self._clean_summary(str(parsed.get("macro", "")))
                sym_map = parsed.get("symbols", {})
                if isinstance(sym_map, dict):
                    for k, v in sym_map.items():
                        cleaned = self._clean_summary(str(v))
                        self._news_cache[k.upper()] = cleaned
                        self.store.update_symbol(k, {"news_summary": cleaned})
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
    def _clean_summary(text: str) -> str:
        """OpenAI web_search가 덧붙이는 ([domain](https://...)) 마크다운 링크를 제거한다."""
        text = re.sub(r"\s*\(\[[^\]]+\]\(https?://[^)]+\)\)", "", text)
        text = re.sub(r"\s*\[[^\]]+\]\(https?://[^)]+\)", "", text)
        return text.strip()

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
