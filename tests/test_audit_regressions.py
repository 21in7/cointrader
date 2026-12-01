"""전수 감사에서 적발·수정한 P0~P2 핵심 결함의 회귀 방지 테스트."""
from collections import deque
from unittest.mock import AsyncMock, MagicMock

import pytest

from main import _graceful_shutdown
from src.backtest_validator import validate
from src.backtester import BacktestConfig, BacktestRiskManager
from src.mtf_bot import MTFPullbackBot
from src.user_data_stream import UserDataStream
from scripts.weekly_report import _calc_combined_summary, format_report


@pytest.mark.asyncio
async def test_graceful_shutdown_preserves_open_position_sl_tp():
    open_bot = MagicMock()
    open_bot.symbol = "XRPUSDT"
    open_bot.current_trade_side = "LONG"
    open_bot.exchange.cancel_all_orders = AsyncMock()

    flat_bot = MagicMock()
    flat_bot.symbol = "DOGEUSDT"
    flat_bot.current_trade_side = None
    flat_bot.exchange.cancel_all_orders = AsyncMock()

    await _graceful_shutdown([open_bot, flat_bot], [])

    open_bot.exchange.cancel_all_orders.assert_not_called()
    flat_bot.exchange.cancel_all_orders.assert_called_once()


@pytest.mark.asyncio
async def test_user_data_stream_deducts_entry_and_exit_commission():
    captured = {}

    async def on_filled(net_pnl, close_reason, exit_price):
        captured["net_pnl"] = net_pnl
        captured["close_reason"] = close_reason
        captured["exit_price"] = exit_price

    uds = UserDataStream(symbol="XRPUSDT", on_order_filled=on_filled)

    # 1) 진입 주문 체결 (수수료 0.40 USDT)
    await uds._handle_message({
        "e": "ORDER_TRADE_UPDATE",
        "o": {
            "s": "XRPUSDT", "x": "TRADE", "X": "FILLED",
            "ot": "MARKET", "R": False, "i": 1001,
            "rp": "0", "n": "0.40", "N": "USDT", "ap": "1.50",
        },
    })

    # 2) TP 청산 체결 (실현손익 +5.00, 청산 수수료 0.42 USDT)
    await uds._handle_message({
        "e": "ORDER_TRADE_UPDATE",
        "o": {
            "s": "XRPUSDT", "x": "TRADE", "X": "FILLED",
            "ot": "TAKE_PROFIT_MARKET", "R": True, "i": 1002,
            "rp": "5.00", "n": "0.42", "N": "USDT", "ap": "1.55",
        },
    })

    assert captured["close_reason"] == "TP"
    assert captured["net_pnl"] == pytest.approx(5.00 - 0.40 - 0.42)


def test_mtf_upsert_kline_updates_existing_candle_ohlcv():
    buf = deque(maxlen=10)
    # 12:00 캔들 시작 30초 시점의 미완성 스냅샷
    initial = [1700000000000, 1.30, 1.301, 1.299, 1.3005, 100.0]
    last_ts = MTFPullbackBot._upsert_kline(buf, initial, 0)
    assert last_ts == 1700000000000
    assert len(buf) == 1

    # 12:00 캔들 완성 시점의 실제 OHLCV (동일 timestamp)
    completed = [1700000000000, 1.30, 1.320, 1.285, 1.3150, 5000.0]
    last_ts = MTFPullbackBot._upsert_kline(buf, completed, last_ts)
    assert last_ts == 1700000000000
    assert len(buf) == 1
    assert buf[0] == completed


def test_backtest_risk_manager_kill_switch_disabled_by_default():
    cfg = BacktestConfig(symbols=["XRPUSDT"])
    assert cfg.enable_kill_switch is False
    rm = BacktestRiskManager(cfg)
    for _ in range(20):
        rm.record_trade(-10.0)
    assert rm._killed is False


def test_weekly_report_mdd_includes_initial_balance_and_no_pf_shadowing():
    trades = [
        {"exit_time": "2026-04-01", "net_pnl": -100.0},
        {"exit_time": "2026-04-02", "net_pnl": 50.0},
    ]
    summary = _calc_combined_summary(trades, initial_balance=1000.0)
    assert summary["max_drawdown_pct"] == pytest.approx(10.0)

    report = {
        "date": "2026-05-03",
        "backtest": {"summary": {"profit_factor": 1.35, "win_rate": 55.0, "max_drawdown_pct": 12.0}, "per_symbol": {}},
        "live_trades": {"count": 0, "net_pnl": 0.0, "win_rate": 0.0},
        "trend": {"pf": [], "win_rate": [], "mdd": [], "pf_declining_3w": False},
        "kill_switch": {
            "XRPUSDT": {"consec_loss": 0, "recent_pf": None, "total_trades": 0, "killed": False}
        },
        "ml_trigger": {
            "threshold": 150, "cumulative_trades": 0, "met_count": 0, "recommend": False,
            "conditions": {"cumulative_trades_enough": False, "pf_below_1": False, "pf_declining_3w": False},
        },
        "sweep": None,
    }
    text = format_report(report)
    assert "(현재 1.35)" in text


def test_backtest_validator_warning_not_fail_and_catches_nan():
    trades_ok = [{
        "symbol": "XRPUSDT", "side": "LONG",
        "entry_time": "2026-04-01 00:00:00", "exit_time": "2026-04-01 01:00:00",
        "entry_price": 1.0, "sl": 0.9, "tp": 1.1,
        "entry_fee": 0.1, "exit_fee": 0.1, "net_pnl": 5.0,
    }]
    res = validate(trades_ok, {"win_rate": 100.0, "max_drawdown_pct": 0.0, "profit_factor": 1.5}, None)
    assert res["overall"] == "WARNING"

    trades_nan = [{**trades_ok[0], "net_pnl": float("nan")}]
    res_nan = validate(trades_nan, {"win_rate": 50.0, "max_drawdown_pct": 5.0, "profit_factor": 1.2}, None)
    assert res_nan["overall"] == "FAIL"
