"""
경량 바이낸스 선물 마이크로스트럭처 수집기 (Force Liquidation + 1분 집계 CVD/고래체결)
───────────────────────────────────────────────────────────────────────────────────────
1. !forceOrder@arr 웹소켓: 대상 심볼 강제청산 이벤트 실시간 JSONL 저장
2. {sym}@aggTrade 통합 웹소켓: 틱을 메모리에서 1분 버킷으로 집계해 CVD(Taker 매수-매도),
   거래대금, VWAP, 최대 단일 시장가 체결액(고래 스윕 탐지)을 저장 (~2MB/일)
- API 키 불필요 (100% 공개 스트림), REST weight 소모 0
- SIGTERM/SIGINT 시 미플러시 1분 버킷 안전 저장

Usage:
    python scripts/collect_microstructure.py
    python scripts/collect_microstructure.py --duration 10   # 10초 스모크 테스트
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import aiohttp
from loguru import logger

DEFAULT_SYMBOLS = (
    "BTCUSDT,ETHUSDT,LINKUSDT,AVAXUSDT,DOGEUSDT,XRPUSDT,"
    "SUIUSDT,ARBUSDT,OPUSDT,UNIUSDT,LTCUSDT"
)
FSTREAM_COMBINED_URL = "wss://fstream.binance.com/market/stream?streams="


@dataclass
class MinuteBucket:
    minute_ms: int
    symbol: str
    buy_usd: float = 0.0
    sell_usd: float = 0.0
    qty_sum: float = 0.0
    notional_sum: float = 0.0
    trade_cnt: int = 0
    max_trade_usd: float = 0.0
    max_trade_side: str = ""

    def to_record(self) -> dict:
        vwap = (self.notional_sum / self.qty_sum) if self.qty_sum > 0 else 0.0
        return {
            "ts_ms": self.minute_ms,
            "ts": datetime.fromtimestamp(self.minute_ms / 1000.0, tz=timezone.utc).isoformat(),
            "sym": self.symbol,
            "buy_usd": round(self.buy_usd, 2),
            "sell_usd": round(self.sell_usd, 2),
            "cvd_usd": round(self.buy_usd - self.sell_usd, 2),
            "trades": self.trade_cnt,
            "vwap": round(vwap, 6),
            "max_trade_usd": round(self.max_trade_usd, 2),
            "max_trade_side": self.max_trade_side,
        }


def parse_force_order(payload: dict, allowed_symbols: set[str]) -> Optional[dict]:
    """Binance !forceOrder@arr 이벤트 파싱."""
    o = payload.get("o")
    if not isinstance(o, dict):
        return None
    sym = str(o.get("s") or "").upper()
    if allowed_symbols and sym not in allowed_symbols:
        return None
    try:
        qty = float(o.get("z") or o.get("q") or 0.0)
        price = float(o.get("ap") or o.get("p") or 0.0)
        ts_ms = int(o.get("T") or payload.get("E") or 0)
    except (TypeError, ValueError):
        return None
    if qty <= 0 or price <= 0:
        return None
    # Binance forceOrder: S == "SELL" → 롱 포지션 강제청산(매도), S == "BUY" → 숏 포지션 강제청산(매수)
    order_side = str(o.get("S") or "").upper()
    liq_pos = "LONG_LIQ" if order_side == "SELL" else ("SHORT_LIQ" if order_side == "BUY" else order_side)
    return {
        "ts_ms": ts_ms,
        "ts": datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat(),
        "sym": sym,
        "order_side": order_side,
        "liq_type": liq_pos,
        "qty": qty,
        "price": price,
        "notional_usd": round(qty * price, 2),
    }


class CVDAggregator:
    """aggTrade 틱을 심볼별 1분 버킷으로 집계한다."""

    def __init__(self) -> None:
        self._buckets: dict[str, MinuteBucket] = {}

    def ingest_agg_trade(self, payload: dict) -> Optional[dict]:
        """
        aggTrade 1건 반영. 분 경계가 넘어가면 완성된 이전 분 레코드를 반환한다.
        Binance 규약: m=True → buyer is maker → Taker SELL; m=False → Taker BUY.
        """
        sym = str(payload.get("s") or "").upper()
        if not sym:
            return None
        try:
            price = float(payload["p"])
            qty = float(payload["q"])
            ts_ms = int(payload["T"])
            is_buyer_maker = bool(payload["m"])
        except (KeyError, TypeError, ValueError):
            return None
        if price <= 0 or qty <= 0:
            return None

        minute_ms = (ts_ms // 60_000) * 60_000
        flushed: Optional[dict] = None
        cur = self._buckets.get(sym)
        if cur is not None and cur.minute_ms < minute_ms:
            flushed = cur.to_record()
            cur = None
        elif cur is not None and minute_ms < cur.minute_ms:
            # 늦게 도착한 과거 분 틱은 무시
            return None

        if cur is None:
            cur = MinuteBucket(minute_ms=minute_ms, symbol=sym)
            self._buckets[sym] = cur

        notional = price * qty
        side = "SELL" if is_buyer_maker else "BUY"
        if side == "BUY":
            cur.buy_usd += notional
        else:
            cur.sell_usd += notional
        cur.qty_sum += qty
        cur.notional_sum += notional
        cur.trade_cnt += 1
        if notional > cur.max_trade_usd:
            cur.max_trade_usd = notional
            cur.max_trade_side = side
        return flushed

    def flush_all(self) -> list[dict]:
        out = [b.to_record() for b in self._buckets.values() if b.trade_cnt > 0]
        self._buckets.clear()
        return out


class JsonlDailyWriter:
    """UTC 일자별 JSONL append writer."""

    def __init__(self, out_dir: Path, prefix: str) -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        day = str(record.get("ts") or "")[:10] or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        path = self.out_dir / f"{self.prefix}_{day}.jsonl"
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def run_collector(
    symbols: list[str],
    out_dir: Path,
    duration_sec: Optional[int] = None,
) -> dict[str, int]:
    allowed = {s.upper() for s in symbols}
    streams = ["!forceOrder@arr"] + [f"{s.lower()}@aggTrade" for s in symbols]
    url = FSTREAM_COMBINED_URL + "/".join(streams)

    agg = CVDAggregator()
    liq_writer = JsonlDailyWriter(out_dir, "liquidations")
    cvd_writer = JsonlDailyWriter(out_dir, "cvd_1m")
    counts = {"agg_trades": 0, "cvd_rows": 0, "liquidations": 0}

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    if duration_sec and duration_sec > 0:
        loop.call_later(duration_sec, stop_event.set)

    backoff = 1.0
    logger.info(
        f"[MicroCollector] 시작: {len(symbols)}종 | 저장={out_dir} | "
        f"스트림=!forceOrder@arr + aggTrade(1m CVD)"
    )

    try:
        async with aiohttp.ClientSession() as session:
            while not stop_event.is_set():
                try:
                    async with session.ws_connect(url, heartbeat=20.0, timeout=15.0) as ws:
                        logger.info("[MicroCollector] Binance Futures WS 연결 완료")
                        backoff = 1.0
                        while not stop_event.is_set():
                            try:
                                msg = await asyncio.wait_for(ws.receive(), timeout=2.0)
                            except asyncio.TimeoutError:
                                continue
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                envelope = json.loads(msg.data)
                                stream = str(envelope.get("stream") or "")
                                data = envelope.get("data") or {}
                                if stream == "!forceOrder@arr":
                                    rec = parse_force_order(data, allowed)
                                    if rec:
                                        liq_writer.write(rec)
                                        counts["liquidations"] += 1
                                elif stream.endswith("@aggTrade"):
                                    counts["agg_trades"] += 1
                                    flushed = agg.ingest_agg_trade(data)
                                    if flushed:
                                        cvd_writer.write(flushed)
                                        counts["cvd_rows"] += 1
                            elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                logger.warning(f"[MicroCollector] WS 종료/에러: {msg.type}")
                                break
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    if stop_event.is_set():
                        break
                    logger.warning(f"[MicroCollector] 재연결 대기 ({backoff:.0f}s): {e}")
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                    except asyncio.TimeoutError:
                        pass
                    backoff = min(backoff * 2.0, 30.0)
    finally:
        for rec in agg.flush_all():
            cvd_writer.write(rec)
            counts["cvd_rows"] += 1
        logger.info(
            f"[MicroCollector] 종료 및 플러시 완료: "
            f"ticks={counts['agg_trades']}, cvd_1m={counts['cvd_rows']}, liqs={counts['liquidations']}"
        )
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", type=str, default=os.getenv("MICROSTRUCTURE_SYMBOLS", DEFAULT_SYMBOLS))
    ap.add_argument("--out-dir", type=str, default=os.getenv("MICROSTRUCTURE_DIR", "data/microstructure"))
    ap.add_argument("--duration", type=int, default=0, help="테스트용 실행 시간(초), 0=무한")
    args = ap.parse_args()

    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    asyncio.run(run_collector(syms, Path(args.out_dir), duration_sec=args.duration or None))


if __name__ == "__main__":
    main()
