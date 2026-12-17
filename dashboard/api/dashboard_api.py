"""
dashboard_api.py — 멀티심볼 대시보드 API
"""

import sqlite3
import json
import os
import signal
from pathlib import Path
from fastapi import FastAPI, Query, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import contextmanager
from typing import Optional

_DEFAULT_DB = "/app/data/dashboard.db" if Path("/app/data").exists() else "data/dashboard.db"
DB_PATH = os.environ.get("DB_PATH", _DEFAULT_DB)
MARKET_INTEL_PATH = os.environ.get("MARKET_INTEL_PATH", "/app/data/market_intel.json")
MTF_TRADE_DIR = os.environ.get("MTF_TRADE_DIR", "data/trade_history")
PARSER_PID_FILE = os.environ.get("PARSER_PID_FILE", "/tmp/parser.pid")
DASHBOARD_RESET_KEY = os.environ.get("DASHBOARD_RESET_KEY", "")
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "").split(",") if os.environ.get("CORS_ORIGINS") else ["*"]

app = FastAPI(title="Trading Dashboard API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    try:
        yield conn
    finally:
        conn.close()


def _load_intel_raw() -> dict:
    empty = {
        "updated_at": None,
        "btc_4h_trend": "WAIT",
        "global_macro_summary": "",
        "symbols": {},
    }
    for p in (Path(MARKET_INTEL_PATH), Path("data/market_intel.json")):
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
    return empty


def _norm_sym(sym: str) -> str:
    return sym.split(":")[0].replace("/", "").upper()


def _load_mtf_trades(symbol: Optional[str] = None) -> list[dict]:
    """MTF JSONL 거래 이력을 대시보드 스키마로 로드한다 (테스트 픽스처 제외)."""
    tdir = Path(MTF_TRADE_DIR)
    if not tdir.exists():
        return []
    records: list[dict] = []
    idx = 0
    for path in sorted(tdir.glob("mtf_*.jsonl")):
        if "test" in path.name.lower():
            continue
        try:
            for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                if str(r.get("reason", "")).strip().lower() == "test":
                    continue
                sym = _norm_sym(str(r.get("symbol", "")))
                if not sym or (symbol and sym != symbol.upper()):
                    continue
                idx += 1
                pnl_bps = float(r.get("pnl_bps", 0.0) or 0.0)
                records.append({
                    "id": idx,
                    "symbol": sym,
                    "direction": r.get("side", "LONG"),
                    "entry_time": r.get("entry_ts", ""),
                    "exit_time": r.get("exit_ts", ""),
                    "entry_price": r.get("entry_price"),
                    "exit_price": r.get("exit_price"),
                    "quantity": None,
                    "leverage": 10,
                    "sl": r.get("sl_price"),
                    "tp": r.get("tp_price"),
                    "atr": r.get("atr"),
                    "net_pnl": round(pnl_bps, 2),
                    "commission": 0.0,
                    "status": "CLOSED",
                    "close_reason": r.get("reason", ""),
                })
        except Exception:
            continue
    records.sort(key=lambda x: x.get("exit_time") or "", reverse=True)
    return records


@app.get("/api/symbols")
def get_symbols():
    """활성 심볼 목록 반환 (SQLite 우선, 비어 있으면 MTF Market Intel 폴백)."""
    with get_db() as db:
        rows = db.execute(
            "SELECT DISTINCT key FROM bot_status WHERE key LIKE '%:%'"
        ).fetchall()
    symbols = {r["key"].split(":")[0] for r in rows}
    if not symbols:
        intel = _load_intel_raw()
        symbols = {
            k for k, v in (intel.get("symbols") or {}).items()
            if isinstance(v, dict) and v.get("price") is not None
        }
    return {"symbols": sorted(symbols)}


@app.get("/api/position")
def get_position(symbol: Optional[str] = None):
    with get_db() as db:
        if symbol:
            rows = db.execute(
                "SELECT * FROM trades WHERE status='OPEN' AND symbol=? ORDER BY id DESC",
                (symbol,),
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT * FROM trades WHERE status='OPEN' ORDER BY id DESC"
            ).fetchall()
        status_rows = db.execute("SELECT key, value FROM bot_status").fetchall()
        bot = {r["key"]: r["value"] for r in status_rows}
    positions = [dict(r) for r in rows]
    if not positions and not bot:
        intel = _load_intel_raw()
        for sym_key, info in (intel.get("symbols") or {}).items():
            if not isinstance(info, dict):
                continue
            if info.get("price") is not None:
                bot[f"{sym_key}:current_price"] = str(info["price"])
            if info.get("unrealized_pnl") is not None:
                bot[f"{sym_key}:unrealized_pnl"] = str(info["unrealized_pnl"])
            pos_side = info.get("position")
            if pos_side in ("LONG", "SHORT") and (not symbol or sym_key == symbol.upper()):
                positions.append({
                    "id": sym_key,
                    "symbol": sym_key,
                    "direction": pos_side,
                    "entry_price": info.get("entry_price") or info.get("price"),
                    "leverage": int(info.get("leverage") or os.environ.get("MTF_MAX_LEVERAGE", "5")),
                    "status": "OPEN",
                })
    return {"positions": positions, "bot": bot}


@app.get("/api/trades")
def get_trades(
    symbol: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    with get_db() as db:
        if symbol:
            rows = db.execute(
                "SELECT * FROM trades WHERE status='CLOSED' AND symbol=? ORDER BY id DESC LIMIT ? OFFSET ?",
                (symbol, limit, offset),
            ).fetchall()
            total = db.execute(
                "SELECT COUNT(*) as cnt FROM trades WHERE status='CLOSED' AND symbol=?",
                (symbol,),
            ).fetchone()["cnt"]
        else:
            rows = db.execute(
                "SELECT * FROM trades WHERE status='CLOSED' ORDER BY id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            total = db.execute("SELECT COUNT(*) as cnt FROM trades WHERE status='CLOSED'").fetchone()["cnt"]
    if total == 0:
        mtf = _load_mtf_trades(symbol)
        if mtf:
            return {"trades": mtf[offset : offset + limit], "total": len(mtf)}
    return {"trades": [dict(r) for r in rows], "total": total}


@app.get("/api/daily")
def get_daily(symbol: Optional[str] = None, days: int = Query(30, ge=1, le=365)):
    with get_db() as db:
        if symbol:
            rows = db.execute("""
                SELECT date,
                    SUM(trade_count) as total_trades,
                    SUM(wins) as wins,
                    SUM(losses) as losses,
                    ROUND(SUM(cumulative_pnl), 4) as net_pnl
                FROM daily_pnl
                WHERE symbol=?
                GROUP BY date ORDER BY date DESC LIMIT ?
            """, (symbol, days)).fetchall()
        else:
            rows = db.execute("""
                SELECT date,
                    SUM(trade_count) as total_trades,
                    SUM(wins) as wins,
                    SUM(losses) as losses,
                    ROUND(SUM(cumulative_pnl), 4) as net_pnl
                FROM daily_pnl
                GROUP BY date ORDER BY date DESC LIMIT ?
            """, (days,)).fetchall()
    if rows:
        return {"daily": [dict(r) for r in rows]}
    mtf = _load_mtf_trades(symbol)
    if not mtf:
        return {"daily": []}
    by_day: dict[str, dict] = {}
    for t in mtf:
        day = str(t.get("exit_time") or t.get("entry_time") or "")[:10]
        if not day:
            continue
        cur = by_day.setdefault(day, {"date": day, "total_trades": 0, "wins": 0, "losses": 0, "net_pnl": 0.0})
        cur["total_trades"] += 1
        pnl = float(t.get("net_pnl") or 0.0)
        cur["net_pnl"] = round(cur["net_pnl"] + pnl, 2)
        if pnl > 0:
            cur["wins"] += 1
        else:
            cur["losses"] += 1
    daily_list = sorted(by_day.values(), key=lambda x: x["date"], reverse=True)[:days]
    return {"daily": daily_list}


@app.get("/api/stats")
def get_stats(symbol: Optional[str] = None):
    with get_db() as db:
        if symbol:
            row = db.execute("""
                SELECT
                    COUNT(*) as total_trades,
                    COALESCE(SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END), 0) as wins,
                    COALESCE(SUM(CASE WHEN net_pnl <= 0 THEN 1 ELSE 0 END), 0) as losses,
                    COALESCE(SUM(net_pnl), 0) as total_pnl,
                    COALESCE(SUM(commission), 0) as total_fees,
                    COALESCE(AVG(net_pnl), 0) as avg_pnl,
                    COALESCE(MAX(net_pnl), 0) as best_trade,
                    COALESCE(MIN(net_pnl), 0) as worst_trade
                FROM trades WHERE status='CLOSED' AND symbol=?
            """, (symbol,)).fetchone()
        else:
            row = db.execute("""
                SELECT
                    COUNT(*) as total_trades,
                    COALESCE(SUM(CASE WHEN net_pnl > 0 THEN 1 ELSE 0 END), 0) as wins,
                    COALESCE(SUM(CASE WHEN net_pnl <= 0 THEN 1 ELSE 0 END), 0) as losses,
                    COALESCE(SUM(net_pnl), 0) as total_pnl,
                    COALESCE(SUM(commission), 0) as total_fees,
                    COALESCE(AVG(net_pnl), 0) as avg_pnl,
                    COALESCE(MAX(net_pnl), 0) as best_trade,
                    COALESCE(MIN(net_pnl), 0) as worst_trade
                FROM trades WHERE status='CLOSED'
            """).fetchone()
        status_rows = db.execute("SELECT key, value FROM bot_status").fetchall()
        bot = {r["key"]: r["value"] for r in status_rows}
    result = dict(row)
    result["pnl_unit"] = "USDT"
    if result["total_trades"] == 0:
        mtf = _load_mtf_trades(symbol)
        if mtf:
            pnls = [float(t["net_pnl"]) for t in mtf]
            wins = sum(1 for p in pnls if p > 0)
            result.update({
                "total_trades": len(pnls),
                "wins": wins,
                "losses": len(pnls) - wins,
                "total_pnl": round(sum(pnls), 2),
                "total_fees": 0.0,
                "avg_pnl": round(sum(pnls) / len(pnls), 2),
                "best_trade": round(max(pnls), 2),
                "worst_trade": round(min(pnls), 2),
                "pnl_unit": "bps",
            })
    if symbol:
        result["current_price"] = bot.get(f"{symbol}:current_price")
        if result["current_price"] is None:
            info = (_load_intel_raw().get("symbols") or {}).get(symbol.upper()) or {}
            if info.get("price") is not None:
                result["current_price"] = str(info["price"])
    result["balance"] = bot.get("balance")
    return result


@app.get("/api/candles")
def get_candles(symbol: str = Query(...), limit: int = Query(96, ge=1, le=1000)):
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM candles WHERE symbol=? ORDER BY ts DESC LIMIT ?",
            (symbol, limit),
        ).fetchall()
    return {"candles": [dict(r) for r in reversed(rows)]}


@app.get("/api/intel")
def get_intel(symbol: Optional[str] = None):
    """Market Intel (GPT 뉴스 요약, 펀딩비, 변동성 ATR%, BTC 4h 추세, TypeSafe Jev 판정) 반환."""
    empty = {
        "updated_at": None,
        "btc_4h_trend": "WAIT",
        "global_macro_summary": "",
        "symbols": {},
    }
    candidates = [Path(MARKET_INTEL_PATH), Path("data/market_intel.json")]
    data = empty
    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                break
            except Exception:
                continue
    if symbol:
        sym_key = symbol.upper()
        return {
            "updated_at": data.get("updated_at"),
            "btc_4h_trend": data.get("btc_4h_trend", "WAIT"),
            "global_macro_summary": data.get("global_macro_summary", ""),
            "symbols": {sym_key: data.get("symbols", {}).get(sym_key)} if sym_key in data.get("symbols", {}) else {},
        }
    return data


@app.get("/api/health")
def health():
    try:
        with get_db() as db:
            cnt = db.execute("SELECT COUNT(*) as c FROM candles").fetchone()["c"]
        return {"status": "ok", "candles_count": cnt}
    except Exception:
        return {"status": "error", "detail": "database unavailable"}


@app.post("/api/reset")
def reset_db(x_api_key: Optional[str] = Header(None)):
    """DB 초기화 + 파서에 SIGHUP으로 재파싱 요청."""
    # Fail-closed 인증: DASHBOARD_RESET_KEY가 비어 있으면 리셋 비활성화
    if not DASHBOARD_RESET_KEY:
        raise HTTPException(status_code=503, detail="reset disabled: DASHBOARD_RESET_KEY not configured")
    if x_api_key != DASHBOARD_RESET_KEY:
        raise HTTPException(status_code=403, detail="invalid api key")

    with get_db() as db:
        for table in ["trades", "daily_pnl", "parse_state", "bot_status", "candles"]:
            db.execute(f"DELETE FROM {table}")
        db.commit()

    # C2: PID file + SIGHUP으로 파서에 재파싱 요청 (프로세스 재시작 불필요)
    try:
        with open(PARSER_PID_FILE) as f:
            pid = int(f.read().strip())
        os.kill(pid, signal.SIGHUP)
    except (FileNotFoundError, ValueError, ProcessLookupError, OSError):
        pass

    return {"status": "ok", "message": "DB 초기화 완료, 파서 재파싱 시작"}
