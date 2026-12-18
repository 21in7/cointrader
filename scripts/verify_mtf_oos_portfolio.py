"""
MTF Pullback + BTC 4h EMA20/200 멀티심볼 True OOS 재현 검증 스크립트
────────────────────────────────────────────────────────────────────
목적:
  - 2026-10-26 구 감사(XRP 단일 + BTC 1h EMA50/200, FAIL 0.887)와
    현행 프로덕션(멀티심볼 + BTC 4h EMA20/200 + MAX_PULLBACK_AGE=4)의
    성과 차이를 누구나 단일 명령으로 재현할 수 있도록 저장소에 고정한다.
  - Lookahead bias 방지: 1h(+1h shift), 4h(+4h shift) backward merge_asof.
  - 수수료: 왕복 8 bps (Taker+Taker) 및 Maker TP (TP 6 bps / SL 8 bps) 병기.

Usage:
    python scripts/verify_mtf_oos_portfolio.py
    python scripts/verify_mtf_oos_portfolio.py --start 2026-05-04 --end 2026-12-03
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pandas_ta as ta

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from scripts.mtf_btc_filter_backtest import (  # noqa: E402
    build_xrp_1h,
    merge_higher_tf,
    run_backtest,
)

LEGACY_5 = ["LINKUSDT", "AVAXUSDT", "SOLUSDT", "DOGEUSDT", "XRPUSDT"]
CANDIDATES_8 = ["ETHUSDT", "BNBUSDT", "SUIUSDT", "ADAUSDT", "NEARUSDT", "ARBUSDT", "APTUSDT", "OPUSDT"]
LIVE_10 = [
    "LINKUSDT", "AVAXUSDT", "DOGEUSDT", "XRPUSDT", "ETHUSDT",
    "SUIUSDT", "ARBUSDT", "OPUSDT", "UNIUSDT", "LTCUSDT",
]


async def fetch_15m(client: httpx.AsyncClient, symbol: str, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    rows = []
    cur = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    while cur < end_ms:
        data = None
        for attempt in range(6):
            try:
                r = await client.get(
                    "https://fapi.binance.com/fapi/v1/klines",
                    params={"symbol": symbol, "interval": "15m", "startTime": cur, "endTime": end_ms, "limit": 1500},
                    timeout=20.0,
                )
                if r.status_code in (418, 429):
                    await asyncio.sleep(2.5 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
                break
            except Exception:
                await asyncio.sleep(1.2 * (attempt + 1))
        if not data:
            break
        rows.extend(data)
        nxt = data[-1][0] + 15 * 60 * 1000
        if nxt <= cur:
            break
        cur = nxt
        await asyncio.sleep(0.20)
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qv", "trades", "tbv", "tqv", "ig",
    ])
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    return df.drop_duplicates("timestamp").set_index("timestamp").sort_index()[["open", "high", "low", "close", "volume"]]


def build_btc_htf(df_btc_15m: pd.DataFrame, tf: str, ema_fast: int, ema_slow: int) -> pd.DataFrame:
    df_rs = df_btc_15m.resample(tf).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    df_rs["btc_ema_fast"] = ta.ema(df_rs["close"], length=ema_fast)
    df_rs["btc_ema_slow"] = ta.ema(df_rs["close"], length=ema_slow)
    df_rs["btc_adx"] = ta.adx(df_rs["high"], df_rs["low"], df_rs["close"], length=14)["ADX_14"]
    return df_rs[["btc_ema_fast", "btc_ema_slow", "btc_adx"]]


def eval_trades(trades: list, maker_tp: bool = False) -> dict:
    if not trades:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net_bps": 0.0, "mdd_bps": 0.0}
    arr = np.array([t.pnl_bps - (6.0 if (maker_tp and t.reason == "TP") else 8.0) for t in trades])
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


def simulate_portfolio(trades_by_sym: dict[str, list], pool: list[str], max_pos: int, maker_tp: bool = False) -> dict:
    events = [(t.entry_time, s, t) for s in pool for t in trades_by_sym.get(s, [])]
    events.sort(key=lambda x: x[0])
    active: list[tuple] = []
    taken = []
    for entry_t, sym, tr in events:
        active = [(ex, sy) for ex, sy in active if ex > entry_t]
        if len(active) < max_pos and all(sy != sym for _, sy in active):
            active.append((tr.exit_time, sym))
            taken.append(tr)
    return eval_trades(taken, maker_tp=maker_tp)


async def run_verification(start_str: str, end_str: str) -> None:
    oos_start = pd.Timestamp(start_str)
    end_dt = datetime.strptime(end_str, "%Y-%m-%d").replace(hour=23, minute=45, tzinfo=timezone.utc)
    warmup_start = datetime.strptime(start_str, "%Y-%m-%d").replace(tzinfo=timezone.utc) - timedelta(days=50)

    all_syms = list(dict.fromkeys(["BTCUSDT"] + LEGACY_5 + CANDIDATES_8 + LIVE_10))
    sem = asyncio.Semaphore(2)
    async with httpx.AsyncClient() as client:
        async def _get(s: str):
            async with sem:
                return s, await fetch_15m(client, s, warmup_start, end_dt)
        data = dict(await asyncio.gather(*[_get(s) for s in all_syms]))

    btc_4h = build_btc_htf(data["BTCUSDT"], "4h", 20, 200)
    btc_1h_legacy = build_btc_htf(data["BTCUSDT"], "1h", 50, 200)

    # 1. Legacy BTC 1h EMA50/200 vs Production BTC 4h EMA20/200 on XRPUSDT
    df_xrp = data["XRPUSDT"].copy()
    df_xrp["ema20"] = ta.ema(df_xrp["close"], length=20)
    df_xrp["vol_ma20"] = df_xrp["volume"].rolling(20).mean()
    df_xrp_1h = build_xrp_1h(df_xrp)
    m_1h = merge_higher_tf(merge_higher_tf(df_xrp, df_xrp_1h, "1h"), btc_1h_legacy, "1h").loc[oos_start:]
    m_4h = merge_higher_tf(merge_higher_tf(df_xrp, df_xrp_1h, "1h"), btc_4h, "4h").loc[oos_start:]
    r_1h = eval_trades(run_backtest(m_1h, use_btc_filter=True))
    r_4h = eval_trades(run_backtest(m_4h, use_btc_filter=True))

    print(f"=== True OOS Window: {start_str} ~ {end_str} ===")
    print(f"[XRPUSDT Filter Comparison]")
    print(f"  Legacy  BTC 1h EMA50/200 : N={r_1h['n']:>3} WR={r_1h['wr']:>4.1f}% FeePF={r_1h['pf']:.2f} Net={r_1h['net_bps']:>+8.1f} bps")
    print(f"  Current BTC 4h EMA20/200 : N={r_4h['n']:>3} WR={r_4h['wr']:>4.1f}% FeePF={r_4h['pf']:.2f} Net={r_4h['net_bps']:>+8.1f} bps")

    # 2. All 15 symbols under Production BTC 4h EMA20/200
    eval_syms = [s for s in all_syms if s != "BTCUSDT"]
    trades_by_sym: dict[str, list] = {}
    print(f"\n{'SYMBOL':<10} {'N':>4} {'WR%':>6} {'FeePF(8)':>9} {'Net(8bps)':>10} {'Net(MkrTP)':>11} {'MDD':>8}")
    print("-" * 64)
    pos_cnt = 0
    for sym in eval_syms:
        df = data[sym].copy()
        df["ema20"] = ta.ema(df["close"], length=20)
        df["vol_ma20"] = df["volume"].rolling(20).mean()
        df_1h = build_xrp_1h(df)
        merged = merge_higher_tf(merge_higher_tf(df, df_1h, "1h"), btc_4h, "4h").loc[oos_start:]
        tr = run_backtest(merged, use_btc_filter=True)
        trades_by_sym[sym] = tr
        m8 = eval_trades(tr, maker_tp=False)
        m6 = eval_trades(tr, maker_tp=True)
        if m8["net_bps"] > 0:
            pos_cnt += 1
        print(f"{sym:<10} {m8['n']:>4} {m8['wr']:>5.1f}% {m8['pf']:>9.2f} {m8['net_bps']:>+10.1f} {m6['net_bps']:>+11.1f} {m8['mdd_bps']:>8.1f}")
    print(f"Profitable symbols: {pos_cnt}/{len(eval_syms)}")

    # 3. Portfolio comparisons
    print("\n=== PORTFOLIO SIMULATIONS ===")
    for label, pool, mp in [
        ("Legacy 5 (max3)", LEGACY_5, 3),
        ("All 13 Original+Cand (max4)", LEGACY_5 + CANDIDATES_8, 4),
        ("LIVE 10 Pool (max3)", LIVE_10, 3),
        ("LIVE 10 Pool (max4)", LIVE_10, 4),
    ]:
        p8 = simulate_portfolio(trades_by_sym, pool, mp, maker_tp=False)
        p6 = simulate_portfolio(trades_by_sym, pool, mp, maker_tp=True)
        print(
            f"{label:<28} | N={p8['n']:>3} WR={p8['wr']:>4.1f}% | "
            f"8bps: PF={p8['pf']:.2f} Net={p8['net_bps']:>+8.1f} MDD={p8['mdd_bps']:>7.1f} | "
            f"MakerTP: PF={p6['pf']:.2f} Net={p6['net_bps']:>+8.1f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-05-04")
    ap.add_argument("--end", default="2026-12-17")
    args = ap.parse_args()
    asyncio.run(run_verification(args.start, args.end))


if __name__ == "__main__":
    main()
