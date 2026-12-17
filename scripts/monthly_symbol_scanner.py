"""
월간 심볼 후보 스캐너 (Python 정량 OOS + gpt-6.1-terra + TypeSafe Jev + claude-sonnet-5-5)
──────────────────────────────────────────────────────────────────────────────────────────
1차 (Python): 바이낸스 선물 거래대금 상위 N종(상장 6개월+) 6개월 OOS MTF Pullback 백테스트
2차 (GPT + Jev): 1차 통과 신규 후보의 최근 30일 구조적 리스크(상폐·해킹·언락·규제) 정성+원자적 평가
3차 (Claude): 기존 10종 대비 상관관계·포트폴리오 FeePF/MDD 변화를 근거로 편입/보류 리포트 작성
※ 안전 원칙: .env를 자동 수정하지 않으며, reports/monthly_scanner_YYYY-MM.md 추천안만 생성한다.

Usage:
    python scripts/monthly_symbol_scanner.py --top 25
    python scripts/monthly_symbol_scanner.py --top 25 --discord
    python scripts/monthly_symbol_scanner.py --top 25 --no-llm
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
import pandas as pd
import pandas_ta as ta
from dotenv import load_dotenv

load_dotenv(override=True)

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from scripts.mtf_btc_filter_backtest import build_xrp_1h, merge_higher_tf, run_backtest  # noqa: E402

KST = timezone(timedelta(hours=9))
REPORT_DIR = REPO / "reports"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
TYPESAFE_API_URL = "https://api.typesafe.ai/v1/systemone"
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"

OPENAI_MODEL = os.getenv("OPENAI_INTEL_MODEL", "gpt-6.1-terra")
TYPESAFE_MODEL = os.getenv("TYPESAFE_MODEL", "jev-latest")
CLAUDE_MODEL = os.getenv("CLAUDE_AUDIT_MODEL", "claude-sonnet-5-5")

EXISTING_POOL = [
    "LINKUSDT", "AVAXUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT",
    "ETHUSDT", "SUIUSDT", "ARBUSDT", "OPUSDT", "APTUSDT",
]
EXCLUDED_SYMBOLS = {
    "BTCUSDT", "USDCUSDT", "FDUSDUSDT", "USDEUSDT", "TUSDUSDT", "BUSDUSDT", "PAXGUSDT",
}

JEV_STRUCTURAL_QUESTIONS = {
    "structural_risk": {
        "type": "noul",
        "instructions": (
            "Does the state report a severe structural or fundamental risk for this cryptocurrency "
            "that makes it unsafe to include in a monthly futures trading pool (such as Binance delisting/monitoring tag, "
            "recent protocol hack/exploit, SEC/regulatory ban, severe liquidity collapse, or massive imminent token unlock >10% supply)?"
        ),
    },
    "risk_category": {
        "type": "choice",
        "instructions": "Classify the 30-day structural investment risk of this cryptocurrency.",
        "criteria": {
            "CLEAN": "No material structural risk, active healthy ecosystem, routine market activity.",
            "MODERATE": "Minor upcoming unlock, mild regulatory noise, or elevated volatility without existential threat.",
            "HIGH_RISK": "Delisting risk, Binance Monitoring Tag, active exploit/hack, insolvency, or severe regulatory action.",
        },
    },
}


async def fetch_top_candidates(client: httpx.AsyncClient, top_n: int, min_age_days: int = 180) -> list[str]:
    """바이낸스 선물 거래대금 상위 N종 중 상장 6개월 이상 USDT 무기한 선물 심볼 반환."""
    ex_resp, tk_resp = await asyncio.gather(
        client.get("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=15.0),
        client.get("https://fapi.binance.com/fapi/v1/ticker/24hr", timeout=15.0),
    )
    ex_resp.raise_for_status()
    tk_resp.raise_for_status()

    cutoff_ms = int((datetime.now(timezone.utc) - timedelta(days=min_age_days)).timestamp() * 1000)
    eligible = set()
    for s in ex_resp.json().get("symbols", []):
        sym = s.get("symbol", "")
        if (
            s.get("status") == "TRADING"
            and s.get("contractType") == "PERPETUAL"
            and s.get("quoteAsset") == "USDT"
            and int(s.get("onboardDate") or 0) <= cutoff_ms
            and sym not in EXCLUDED_SYMBOLS
            and not sym.startswith("1000")
        ):
            eligible.add(sym)

    ranked = sorted(
        [t for t in tk_resp.json() if t.get("symbol") in eligible],
        key=lambda x: float(x.get("quoteVolume") or 0.0),
        reverse=True,
    )
    return [t["symbol"] for t in ranked[:top_n]]


async def fetch_15m(client: httpx.AsyncClient, symbol: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    rows = []
    cur = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    while cur < end_ms:
        data = None
        for attempt in range(4):
            try:
                r = await client.get(
                    "https://fapi.binance.com/fapi/v1/klines",
                    params={"symbol": symbol, "interval": "15m", "startTime": cur, "endTime": end_ms, "limit": 1500},
                    timeout=20.0,
                )
                if r.status_code in (418, 429):
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
                break
            except Exception:
                await asyncio.sleep(0.8 * (attempt + 1))
        if not data:
            break
        rows.extend(data)
        nxt = data[-1][0] + 15 * 60 * 1000
        if nxt <= cur:
            break
        cur = nxt
        await asyncio.sleep(0.12)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qv", "trades", "tbv", "tqv", "ig",
    ])
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    return df.drop_duplicates("timestamp").set_index("timestamp").sort_index()[["open", "high", "low", "close", "volume"]]


def build_btc_4h(df_btc_15m: pd.DataFrame) -> pd.DataFrame:
    df_4h = df_btc_15m.resample("4h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    df_4h["btc_ema_fast"] = ta.ema(df_4h["close"], length=20)
    df_4h["btc_ema_slow"] = ta.ema(df_4h["close"], length=200)
    df_4h["btc_adx"] = ta.adx(df_4h["high"], df_4h["low"], df_4h["close"], length=14)["ADX_14"]
    return df_4h[["btc_ema_fast", "btc_ema_slow", "btc_adx"]]


def eval_trades(trades: list) -> dict:
    if not trades:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net_bps": 0.0, "mdd_bps": 0.0}
    arr = np.array([t.pnl_bps - (6.0 if t.reason == "TP" else 8.0) for t in trades])
    gw = arr[arr > 0].sum()
    gl = abs(arr[arr <= 0].sum())
    pf = float(gw / gl) if gl > 0 else float("inf")
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    mdd = float(np.max(peak - eq)) if len(eq) else 0.0
    return {
        "n": int(len(arr)),
        "wr": round(float((arr > 0).mean() * 100.0), 1),
        "pf": round(pf, 2),
        "net_bps": round(float(arr.sum()), 1),
        "mdd_bps": round(mdd, 1),
    }


def simulate_portfolio(trades_by_sym: dict[str, list], pool: list[str], max_pos: int = 4) -> dict:
    events = [(t.entry_time, s, t) for s in pool for t in trades_by_sym.get(s, [])]
    events.sort(key=lambda x: x[0])
    active: list[tuple] = []
    taken = []
    for entry_t, sym, tr in events:
        active = [(ex, sy) for ex, sy in active if ex > entry_t]
        if len(active) < max_pos and all(sy != sym for _, sy in active):
            active.append((tr.exit_time, sym))
            taken.append(tr)
    return eval_trades(taken)


def _strip_md_links(text: str) -> str:
    text = re.sub(r"\s*\(\[[^\]]+\]\(https?://[^)]+\)\)", "", text)
    text = re.sub(r"\s*\[[^\]]+\]\(https?://[^)]+\)", "", text)
    return text.strip()


async def screen_with_gpt_and_jev(candidates: list[str]) -> dict[str, dict]:
    """2차: gpt-6.1-terra 30일 구조적 리스크 조사 + TypeSafe Jev structural_risk 판정."""
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    typesafe_key = os.getenv("TYPESAFE_API_KEY", "").strip()
    if not candidates or not openai_key:
        return {}

    now_kst = datetime.now(KST).strftime("%Y-%m-%d KST")
    prompt = (
        f"Current date is {now_kst}. Use web search to check the LAST 30 DAYS of structural risks "
        f"for each of these Binance USDT-M futures coins: {', '.join(candidates)}. "
        f"Focus ONLY on concrete structural risks: Binance delisting/Monitoring Tag, protocol hacks/exploits, "
        f"major regulatory enforcement, or large token unlocks (>5% circulating supply in next 30 days). "
        f"STRICT ANTI-HALLUCINATION: Report ONLY facts verified in search results with source name in parentheses. "
        f"If no structural risk is found, write '구조적 리스크 없음'. "
        f"Return ONLY valid JSON mapping each symbol (e.g. 'AAVEUSDT') to a 1-2 sentence Korean summary."
    )
    summaries: dict[str, str] = {}
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            r = await client.post(
                OPENAI_RESPONSES_URL,
                headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
                json={"model": OPENAI_MODEL, "tools": [{"type": "web_search_preview"}], "input": prompt},
            )
            r.raise_for_status()
            body = r.json()
            text = body.get("output_text") or "\n".join(
                c.get("text", "")
                for item in body.get("output", [])
                for c in item.get("content", [])
                if c.get("type") in ("output_text", "text")
            )
            s_idx, e_idx = text.find("{"), text.rfind("}")
            if s_idx != -1 and e_idx > s_idx:
                parsed = json.loads(text[s_idx : e_idx + 1])
                for k, v in parsed.items():
                    summaries[k.upper()] = _strip_md_links(str(v))
    except Exception as e:
        print(f"[Stage2][GPT] 실패(스킵): {e}")

    results: dict[str, dict] = {}
    async with httpx.AsyncClient(timeout=10.0) as client:
        for sym in candidates:
            summary = summaries.get(sym, "구조적 리스크 없음")
            risk_prob = None
            risk_cat = "UNKNOWN"
            passed = True
            if typesafe_key:
                try:
                    jr = await client.post(
                        TYPESAFE_API_URL,
                        headers={"Authorization": f"Bearer {typesafe_key}", "Content-Type": "application/json"},
                        json={
                            "model": TYPESAFE_MODEL,
                            "state": f"Target Coin: {sym}\n30-Day Structural Risk Research: {summary}\n",
                            "questions": JEV_STRUCTURAL_QUESTIONS,
                        },
                    )
                    jr.raise_for_status()
                    ans = jr.json().get("answers", {})
                    risk_prob = round(float(ans.get("structural_risk", {}).get("noul", 0.0)), 4)
                    risk_cat = str(ans.get("risk_category", {}).get("choice", "CLEAN"))
                    passed = (risk_prob < 0.50) and (risk_cat != "HIGH_RISK")
                except Exception as e:
                    print(f"[Stage2][Jev] {sym} 실패: {e}")
            results[sym] = {
                "summary": summary,
                "structural_risk": risk_prob,
                "risk_category": risk_cat,
                "jev_pass": passed,
            }
    return results


def call_claude_review(payload: dict) -> Optional[str]:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return None
    prompt = (
        "당신은 암호화폐 선물 멀티심볼 포트폴리오 매니저입니다.\n"
        "아래는 바이낸스 선물 거래대금 상위 종목들의 최근 6개월 MTF Pullback + BTC 4h True OOS 백테스트와 "
        "gpt-6.1-terra + TypeSafe Jev 구조적 리스크 스크리닝 결과입니다.\n"
        "숫자는 Python으로 정확히 산출됐으니 재계산하지 말고, 간결한 한국어로 다음 3가지만 작성하세요:\n"
        "1. 이번 달 신규 편입 추천 종목 (최대 2~3종, 상관관계·PF·MDD·Jev 리스크 근거)\n"
        "2. 기존 10종 중 부진/관찰 대상 종목 여부\n"
        "3. 최종 권장 액션 (지금 교체할지, 현행 10종 유지할지 명확히 결론)\n\n"
        f"```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```"
    )
    try:
        r = httpx.post(
            ANTHROPIC_API_URL,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={"model": CLAUDE_MODEL, "max_tokens": 6000, "messages": [{"role": "user", "content": prompt}]},
            timeout=45.0,
        )
        r.raise_for_status()
        blocks = r.json().get("content", [])
        return "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip() or None
    except Exception as e:
        return f"(Claude 리뷰 실패: {e})"


async def run_scan(top_n: int, oos_days: int, no_llm: bool, discord: bool) -> None:
    now_utc = datetime.now(timezone.utc)
    oos_start = (now_utc - timedelta(days=oos_days)).replace(tzinfo=None)
    warmup_start = now_utc - timedelta(days=oos_days + 45)

    sem = asyncio.Semaphore(2)
    async with httpx.AsyncClient() as client:
        top_syms = await fetch_top_candidates(client, top_n=top_n)
        scan_syms = list(dict.fromkeys(EXISTING_POOL + top_syms))
        print(f"[Stage1] 스캔 대상: {len(scan_syms)}종 (기존 {len(EXISTING_POOL)} + 신규 {len(scan_syms)-len(EXISTING_POOL)})")

        async def _get(s: str):
            async with sem:
                try:
                    return s, await fetch_15m(client, s, warmup_start, now_utc)
                except Exception:
                    return s, pd.DataFrame()

        fetched = dict(await asyncio.gather(*[_get(s) for s in ["BTCUSDT"] + scan_syms]))

    btc_4h = build_btc_4h(fetched["BTCUSDT"])
    trades_by_sym: dict[str, list] = {}
    metrics_by_sym: dict[str, dict] = {}
    daily_rets: dict[str, pd.Series] = {}

    for sym in scan_syms:
        df = fetched.get(sym)
        if df is None or len(df) < 1000:
            continue
        df = df.copy()
        df["ema20"] = ta.ema(df["close"], length=20)
        df["vol_ma20"] = df["volume"].rolling(20).mean()
        df_1h = build_xrp_1h(df)
        merged = merge_higher_tf(df, df_1h, "1h")
        merged = merge_higher_tf(merged, btc_4h, "4h")
        oos = merged.loc[oos_start:]
        tr = run_backtest(oos, use_btc_filter=True)
        trades_by_sym[sym] = tr
        metrics_by_sym[sym] = eval_trades(tr)
        daily_rets[sym] = oos["close"].resample("1D").last().pct_change().dropna()

    # 기존 풀 평균 일간 수익률과 상관관계 계산
    ret_df = pd.DataFrame(daily_rets).dropna(how="all")
    exist_cols = [s for s in EXISTING_POOL if s in ret_df.columns]
    exist_basket = ret_df[exist_cols].mean(axis=1)
    for sym, m in metrics_by_sym.items():
        if sym in ret_df.columns and len(exist_basket) > 20:
            m["corr_vs_pool"] = round(float(ret_df[sym].corr(exist_basket)), 2)
        else:
            m["corr_vs_pool"] = None

    new_passing = sorted(
        [
            s for s in scan_syms
            if s not in EXISTING_POOL and s in metrics_by_sym
            and metrics_by_sym[s]["n"] >= 40
            and metrics_by_sym[s]["pf"] >= 1.20
            and metrics_by_sym[s]["mdd_bps"] <= 3000.0
        ],
        key=lambda s: metrics_by_sym[s]["pf"],
        reverse=True,
    )[:6]

    print(f"[Stage1] 1차 정량 통과 신규 후보 ({len(new_passing)}종): {new_passing}")

    # Stage 2: GPT + Jev
    jev_screen = {} if no_llm else await screen_with_gpt_and_jev(new_passing)
    jev_passed = [s for s in new_passing if jev_screen.get(s, {}).get("jev_pass", True)]

    # 포트폴리오 비교 (max_positions=4)
    port_curr = simulate_portfolio(trades_by_sym, EXISTING_POOL, max_pos=4)
    port_expanded = simulate_portfolio(trades_by_sym, EXISTING_POOL + jev_passed[:3], max_pos=4)

    review_payload = {
        "oos_days": oos_days,
        "existing_10": {s: metrics_by_sym[s] for s in EXISTING_POOL if s in metrics_by_sym},
        "new_candidates_stage1_passed": {
            s: {**metrics_by_sym[s], **jev_screen.get(s, {})} for s in new_passing
        },
        "portfolio_max4_current_10": port_curr,
        "portfolio_max4_with_top3_new": port_expanded,
    }
    claude_review = None if no_llm else call_claude_review(review_payload)

    # Markdown 리포트 렌더링
    now_kst = datetime.now(KST)
    lines = [
        f"# 월간 심볼 후보 스캐너 리포트 ({now_kst.strftime('%Y-%m-%d %H:%M KST')})",
        f"- OOS 검증 기간: 최근 **{oos_days}일** | 스캔 대상: **{len(metrics_by_sym)}종** | 비용: Maker TP 6bps / SL 8bps",
        "",
        "## 1. 포트폴리오 시뮬레이션 (`max_positions=4`)",
        f"- 기존 10종: N={port_curr['n']}, WR={port_curr['wr']}%, FeePF=**{port_curr['pf']}**, Net=**{port_curr['net_bps']:+.1f} bps**, MDD={port_curr['mdd_bps']:.1f}",
        f"- 기존 10종 + 신규 상위 {min(3, len(jev_passed))}종(`{', '.join(jev_passed[:3]) or '없음'}`): "
        f"N={port_expanded['n']}, WR={port_expanded['wr']}%, FeePF=**{port_expanded['pf']}**, Net=**{port_expanded['net_bps']:+.1f} bps**, MDD={port_expanded['mdd_bps']:.1f}",
        "",
        "## 2. 1차 정량 통과 신규 후보 + 2차 GPT/Jev 리스크 스크리닝",
        "| 종목 | N | WR% | FeePF | Net(bps) | MDD | 상관관계 | Jev 위험도 | 판정 | 30일 리스크 요약 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
    ]
    for s in new_passing:
        m = metrics_by_sym[s]
        js = jev_screen.get(s, {})
        rp = f"{js['structural_risk']*100:.0f}%" if js.get("structural_risk") is not None else "—"
        cat = js.get("risk_category", "—")
        lines.append(
            f"| `{s}` | {m['n']} | {m['wr']}% | **{m['pf']}** | {m['net_bps']:+.1f} | {m['mdd_bps']:.1f} | "
            f"{m.get('corr_vs_pool', '—')} | {rp} | `{cat}` | {js.get('summary', '—')} |"
        )
    if not new_passing:
        lines.append("| (통과 신규 후보 없음) | - | - | - | - | - | - | - | - | - |")

    lines += [
        "",
        "## 3. 기존 10종 최근 6개월 성과",
        "| 종목 | N | WR% | FeePF | Net(bps) | MDD |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in EXISTING_POOL:
        if s in metrics_by_sym:
            m = metrics_by_sym[s]
            lines.append(f"| `{s}` | {m['n']} | {m['wr']}% | {m['pf']} | {m['net_bps']:+.1f} | {m['mdd_bps']:.1f} |")

    lines += ["", "## 4. Claude Sonnet 5.5 포트폴리오 리뷰", claude_review or "- (--no-llm 또는 API 키 미설정)", ""]
    md = "\n".join(lines)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / f"monthly_scanner_{now_kst.strftime('%Y-%m')}.md"
    out_path.write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"[saved] {out_path}")

    if discord and os.getenv("DISCORD_WEBHOOK_URL", "").strip():
        try:
            httpx.post(os.getenv("DISCORD_WEBHOOK_URL").strip(), json={"content": md[:1900]}, timeout=10.0)
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--discord", action="store_true")
    args = ap.parse_args()
    asyncio.run(run_scan(top_n=args.top, oos_days=args.days, no_llm=args.no_llm, discord=args.discord))


if __name__ == "__main__":
    main()
