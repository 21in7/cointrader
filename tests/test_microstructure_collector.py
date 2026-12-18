"""경량 마이크로스트럭처 수집기 (CVDAggregator, parse_force_order) 단위 테스트."""
import pytest
from scripts.collect_microstructure import CVDAggregator, parse_force_order


def test_cvd_aggregator_buy_sell_and_rollover():
    agg = CVDAggregator()
    # Minute 1: 1 Taker BUY ($200) + 1 Taker SELL ($500)
    assert agg.ingest_agg_trade({"s": "BTCUSDT", "p": "50000", "q": "0.004", "T": 1700000040000, "m": False}) is None
    assert agg.ingest_agg_trade({"s": "BTCUSDT", "p": "50000", "q": "0.010", "T": 1700000050000, "m": True}) is None

    # Minute 2: triggers flush of Minute 1
    flushed = agg.ingest_agg_trade({"s": "BTCUSDT", "p": "50100", "q": "0.002", "T": 1700000105000, "m": False})
    assert flushed is not None
    assert flushed["sym"] == "BTCUSDT"
    assert flushed["buy_usd"] == pytest.approx(200.0)
    assert flushed["sell_usd"] == pytest.approx(500.0)
    assert flushed["cvd_usd"] == pytest.approx(-300.0)
    assert flushed["trades"] == 2
    assert flushed["max_trade_usd"] == pytest.approx(500.0)
    assert flushed["max_trade_side"] == "SELL"

    # Flush remaining Minute 2
    rem = agg.flush_all()
    assert len(rem) == 1
    assert rem[0]["buy_usd"] == pytest.approx(100.2)
    assert rem[0]["cvd_usd"] == pytest.approx(100.2)


def test_parse_force_order_long_and_short_liq():
    allowed = {"BTCUSDT", "ETHUSDT"}
    # S == SELL → LONG position liquidated
    long_liq = parse_force_order(
        {"E": 1700000000000, "o": {"s": "BTCUSDT", "S": "SELL", "q": "0.5", "z": "0.5", "ap": "50000", "T": 1700000000100}},
        allowed,
    )
    assert long_liq is not None
    assert long_liq["liq_type"] == "LONG_LIQ"
    assert long_liq["notional_usd"] == pytest.approx(25000.0)

    # S == BUY → SHORT position liquidated
    short_liq = parse_force_order(
        {"E": 1700000000000, "o": {"s": "ETHUSDT", "S": "BUY", "q": "10", "z": "10", "ap": "2000", "T": 1700000000200}},
        allowed,
    )
    assert short_liq is not None
    assert short_liq["liq_type"] == "SHORT_LIQ"

    # Unlisted symbol filtered out
    assert parse_force_order(
        {"E": 1700000000000, "o": {"s": "PEPEUSDT", "S": "SELL", "q": "100", "ap": "0.01", "T": 1700000000300}},
        allowed,
    ) is None
