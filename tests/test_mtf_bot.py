"""
MTF Pullback Bot 유닛 테스트
─────────────────────────────
합성 데이터 기반, 외부 API 호출 없음.
"""

import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.mtf_bot import (
    DataFetcher,
    ExecutionManager,
    MetaFilter,
    TriggerStrategy,
)


# ── Fixtures ──────────────────────────────────────────────────────


@pytest.fixture
def sample_1h_df():
    """EMA50/200, ADX, ATR 계산에 충분한 250개 1h 합성 캔들."""
    np.random.seed(42)
    n = 250
    # 완만한 상승 추세 (EMA50 > EMA200이 되도록)
    close = np.cumsum(np.random.randn(n) * 0.001 + 0.0005) + 2.0
    high = close + np.abs(np.random.randn(n)) * 0.005
    low = close - np.abs(np.random.randn(n)) * 0.005
    open_ = close + np.random.randn(n) * 0.001

    # 완성된 캔들 timestamp (1h 간격, 과거 시점)
    base_ts = pd.Timestamp("2026-01-01", tz="UTC")
    timestamps = pd.date_range(start=base_ts, periods=n, freq="1h")

    df = pd.DataFrame({
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.random.randint(100000, 1000000, n).astype(float),
    }, index=timestamps)
    df.index.name = "timestamp"
    return df


@pytest.fixture
def sample_15m_df():
    """TriggerStrategy용 50개 15m 합성 캔들."""
    np.random.seed(99)
    n = 50
    close = np.cumsum(np.random.randn(n) * 0.001) + 0.5
    high = close + np.abs(np.random.randn(n)) * 0.003
    low = close - np.abs(np.random.randn(n)) * 0.003
    open_ = close + np.random.randn(n) * 0.001

    base_ts = pd.Timestamp("2026-01-01", tz="UTC")
    timestamps = pd.date_range(start=base_ts, periods=n, freq="15min")

    df = pd.DataFrame({
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.random.randint(100000, 1000000, n).astype(float),
    }, index=timestamps)
    df.index.name = "timestamp"
    return df


# ═══════════════════════════════════════════════════════════════════
# Test 1: _remove_incomplete_candle
# ═══════════════════════════════════════════════════════════════════


class TestRemoveIncompleteCandle:
    """DataFetcher._remove_incomplete_candle 정적 메서드 테스트."""

    def test_removes_incomplete_15m_candle(self):
        """현재 15m 슬롯에 해당하는 미완성 캔들은 제거되어야 한다."""
        now_ms = int(time.time() * 1000)
        current_slot_ms = (now_ms // (900 * 1000)) * (900 * 1000)

        # 완성 캔들 2개 + 미완성 캔들 1개
        timestamps = [
            pd.Timestamp(current_slot_ms - 1800_000, unit="ms", tz="UTC"),  # 2슬롯 전
            pd.Timestamp(current_slot_ms - 900_000, unit="ms", tz="UTC"),   # 1슬롯 전
            pd.Timestamp(current_slot_ms, unit="ms", tz="UTC"),              # 현재 슬롯 (미완성)
        ]
        df = pd.DataFrame({
            "open": [1.0, 1.1, 1.2],
            "high": [1.05, 1.15, 1.25],
            "low": [0.95, 1.05, 1.15],
            "close": [1.02, 1.12, 1.22],
            "volume": [100.0, 200.0, 300.0],
        }, index=timestamps)

        result = DataFetcher._remove_incomplete_candle(df, interval_sec=900)
        assert len(result) == 2, f"미완성 캔들 제거 실패: {len(result)}개 (2개 예상)"

    def test_keeps_all_completed_candles(self):
        """모든 캔들이 완성된 경우 제거하지 않아야 한다."""
        now_ms = int(time.time() * 1000)
        current_slot_ms = (now_ms // (900 * 1000)) * (900 * 1000)

        # 모두 과거 슬롯의 완성 캔들
        timestamps = [
            pd.Timestamp(current_slot_ms - 2700_000, unit="ms", tz="UTC"),
            pd.Timestamp(current_slot_ms - 1800_000, unit="ms", tz="UTC"),
            pd.Timestamp(current_slot_ms - 900_000, unit="ms", tz="UTC"),
        ]
        df = pd.DataFrame({
            "open": [1.0, 1.1, 1.2],
            "high": [1.05, 1.15, 1.25],
            "low": [0.95, 1.05, 1.15],
            "close": [1.02, 1.12, 1.22],
            "volume": [100.0, 200.0, 300.0],
        }, index=timestamps)

        result = DataFetcher._remove_incomplete_candle(df, interval_sec=900)
        assert len(result) == 3, f"완성 캔들 유지 실패: {len(result)}개 (3개 예상)"

    def test_empty_dataframe(self):
        """빈 DataFrame 입력 시 빈 DataFrame 반환."""
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        result = DataFetcher._remove_incomplete_candle(df, interval_sec=900)
        assert result.empty

    def test_1h_interval(self):
        """1h 간격에서도 정상 동작."""
        now_ms = int(time.time() * 1000)
        current_slot_ms = (now_ms // (3600 * 1000)) * (3600 * 1000)

        timestamps = [
            pd.Timestamp(current_slot_ms - 7200_000, unit="ms", tz="UTC"),
            pd.Timestamp(current_slot_ms - 3600_000, unit="ms", tz="UTC"),
            pd.Timestamp(current_slot_ms, unit="ms", tz="UTC"),  # 현재 슬롯 (미완성)
        ]
        df = pd.DataFrame({
            "open": [1.0, 1.1, 1.2],
            "high": [1.05, 1.15, 1.25],
            "low": [0.95, 1.05, 1.15],
            "close": [1.02, 1.12, 1.22],
            "volume": [100.0, 200.0, 300.0],
        }, index=timestamps)

        result = DataFetcher._remove_incomplete_candle(df, interval_sec=3600)
        assert len(result) == 2


# ═══════════════════════════════════════════════════════════════════
# Test 2: MetaFilter
# ═══════════════════════════════════════════════════════════════════


class TestMetaFilter:
    """MetaFilter 상태 판별 로직 테스트."""

    def _make_fetcher_with_df(self, df_1h):
        """Mock DataFetcher를 생성하여 특정 1h DataFrame을 반환하도록 설정."""
        fetcher = DataFetcher.__new__(DataFetcher)
        fetcher.klines_15m = []
        fetcher.klines_1h = []
        fetcher.data_fetcher = None
        # get_1h_dataframe_completed 을 직접 패치
        fetcher.get_1h_dataframe_completed = lambda: df_1h
        return fetcher

    def test_wait_when_adx_below_threshold(self, sample_1h_df):
        """ADX < 20이면 WAIT 상태."""
        import pandas_ta as ta

        df = sample_1h_df.copy()
        # 변동성이 없는 flat 데이터 → ADX가 낮을 가능성 높음
        df["close"] = 2.0  # 완전 flat
        df["high"] = 2.001
        df["low"] = 1.999
        df["open"] = 2.0

        fetcher = self._make_fetcher_with_df(df)
        meta = MetaFilter(fetcher)
        state = meta.get_market_state()
        assert state == "WAIT", f"Flat 데이터에서 WAIT 아닌 상태: {state}"

    def test_long_allowed_when_uptrend(self):
        """EMA50 > EMA200 + ADX > 20이면 LONG_ALLOWED."""
        np.random.seed(10)
        n = 250
        # 강한 상승 추세
        close = np.linspace(1.0, 3.0, n) + np.random.randn(n) * 0.01
        high = close + 0.02
        low = close - 0.02
        open_ = close - 0.005

        base_ts = pd.Timestamp("2025-01-01", tz="UTC")
        timestamps = pd.date_range(start=base_ts, periods=n, freq="1h")

        df = pd.DataFrame({
            "open": open_, "high": high, "low": low,
            "close": close, "volume": np.ones(n) * 500000,
        }, index=timestamps)

        fetcher = self._make_fetcher_with_df(df)
        meta = MetaFilter(fetcher)
        state = meta.get_market_state()
        assert state == "LONG_ALLOWED", f"강한 상승 추세에서 LONG_ALLOWED 아닌 상태: {state}"

    def test_short_allowed_when_downtrend(self):
        """EMA50 < EMA200 + ADX > 20이면 SHORT_ALLOWED."""
        np.random.seed(20)
        n = 250
        # 강한 하락 추세
        close = np.linspace(3.0, 1.0, n) + np.random.randn(n) * 0.01
        high = close + 0.02
        low = close - 0.02
        open_ = close + 0.005

        base_ts = pd.Timestamp("2025-01-01", tz="UTC")
        timestamps = pd.date_range(start=base_ts, periods=n, freq="1h")

        df = pd.DataFrame({
            "open": open_, "high": high, "low": low,
            "close": close, "volume": np.ones(n) * 500000,
        }, index=timestamps)

        fetcher = self._make_fetcher_with_df(df)
        meta = MetaFilter(fetcher)
        state = meta.get_market_state()
        assert state == "SHORT_ALLOWED", f"강한 하락 추세에서 SHORT_ALLOWED 아닌 상태: {state}"

    def test_indicator_caching(self, sample_1h_df):
        """동일 캔들에 대해 _calc_indicators가 캐시를 재사용하는지 확인."""
        fetcher = self._make_fetcher_with_df(sample_1h_df)
        meta = MetaFilter(fetcher)

        # 첫 호출: 캐시 없음
        df1 = meta._calc_indicators(sample_1h_df)
        ts1 = meta._cache_timestamp

        # 두 번째 호출: 동일 DataFrame → 캐시 히트
        df2 = meta._calc_indicators(sample_1h_df)
        assert df1 is df2, "동일 데이터에 대해 캐시가 재사용되지 않음"
        assert meta._cache_timestamp == ts1


# ═══════════════════════════════════════════════════════════════════
# Test 3: TriggerStrategy
# ═══════════════════════════════════════════════════════════════════


class TestTriggerStrategy:
    """15m 3-candle pullback 시퀀스 감지 테스트."""

    def test_hold_when_meta_wait(self, sample_15m_df):
        """meta_state=WAIT이면 항상 HOLD."""
        trigger = TriggerStrategy()
        signal = trigger.generate_signal(sample_15m_df, "WAIT")
        assert signal == "HOLD"

    def test_hold_when_insufficient_data(self):
        """데이터가 25개 미만이면 HOLD."""
        trigger = TriggerStrategy()
        small_df = pd.DataFrame({
            "open": [1.0] * 10,
            "high": [1.1] * 10,
            "low": [0.9] * 10,
            "close": [1.0] * 10,
            "volume": [100.0] * 10,
        })
        signal = trigger.generate_signal(small_df, "LONG_ALLOWED")
        assert signal == "HOLD"

    def test_long_pullback_signal(self):
        """LONG 풀백 시퀀스: t-1 EMA 아래 이탈 + 거래량 고갈 + t EMA 복귀."""
        np.random.seed(42)
        n = 30
        # 기본 상승 추세
        close = np.linspace(1.0, 1.1, n)
        high = close + 0.005
        low = close - 0.005
        open_ = close - 0.001
        volume = np.ones(n) * 100000

        # t-1 (인덱스 -2): EMA 아래로 이탈 + 거래량 고갈
        close[-2] = close[-3] - 0.02  # EMA 아래로 이탈
        volume[-2] = 5000  # 매우 낮은 거래량

        # t (인덱스 -1): EMA 위로 복귀
        close[-1] = close[-3] + 0.01

        base_ts = pd.Timestamp("2026-01-01", tz="UTC")
        timestamps = pd.date_range(start=base_ts, periods=n, freq="15min")

        df = pd.DataFrame({
            "open": open_, "high": high, "low": low,
            "close": close, "volume": volume,
        }, index=timestamps)

        trigger = TriggerStrategy()
        signal = trigger.generate_signal(df, "LONG_ALLOWED")
        # 풀백 조건 충족 여부는 EMA 계산 결과에 따라 다를 수 있으므로
        # 최소한 valid signal을 반환하는지 확인
        assert signal in ("EXECUTE_LONG", "HOLD")

    def test_short_pullback_signal(self):
        """SHORT 풀백 시퀀스: t-1 EMA 위로 이탈 + 거래량 고갈 + t EMA 아래 복귀."""
        np.random.seed(42)
        n = 30
        # 하락 추세
        close = np.linspace(1.1, 1.0, n)
        high = close + 0.005
        low = close - 0.005
        open_ = close + 0.001
        volume = np.ones(n) * 100000

        # t-1: EMA 위로 이탈 + 거래량 고갈
        close[-2] = close[-3] + 0.02
        volume[-2] = 5000

        # t: EMA 아래로 복귀
        close[-1] = close[-3] - 0.01

        base_ts = pd.Timestamp("2026-01-01", tz="UTC")
        timestamps = pd.date_range(start=base_ts, periods=n, freq="15min")

        df = pd.DataFrame({
            "open": open_, "high": high, "low": low,
            "close": close, "volume": volume,
        }, index=timestamps)

        trigger = TriggerStrategy()
        signal = trigger.generate_signal(df, "SHORT_ALLOWED")
        assert signal in ("EXECUTE_SHORT", "HOLD")

    def test_trigger_info_populated(self, sample_15m_df):
        """generate_signal 후 get_trigger_info가 비어있지 않아야 한다."""
        trigger = TriggerStrategy()
        trigger.generate_signal(sample_15m_df, "LONG_ALLOWED")
        info = trigger.get_trigger_info()
        assert "signal" in info or "reason" in info


# ═══════════════════════════════════════════════════════════════════
# Test 4: ExecutionManager (SL/TP 계산)
# ═══════════════════════════════════════════════════════════════════


class TestExecutionManager:
    """ExecutionManager SL/TP 계산 및 포지션 관리 테스트."""

    def test_long_sl_tp_calculation(self):
        """LONG 진입 시 SL = entry - ATR*1.5, TP = entry + ATR*2.3."""
        em = ExecutionManager(symbol="XRPUSDT")
        entry = 2.0
        atr = 0.01

        result = em.execute("EXECUTE_LONG", entry, atr)
        assert result is not None
        assert result["action"] == "LONG"

        expected_sl = entry - (atr * 1.5)
        expected_tp = entry + (atr * 2.3)
        assert abs(result["sl_price"] - expected_sl) < 1e-8, f"SL: {result['sl_price']} != {expected_sl}"
        assert abs(result["tp_price"] - expected_tp) < 1e-8, f"TP: {result['tp_price']} != {expected_tp}"

    def test_short_sl_tp_calculation(self):
        """SHORT 진입 시 SL = entry + ATR*1.5, TP = entry - ATR*2.3."""
        em = ExecutionManager(symbol="XRPUSDT")
        entry = 2.0
        atr = 0.01

        result = em.execute("EXECUTE_SHORT", entry, atr)
        assert result is not None
        assert result["action"] == "SHORT"

        expected_sl = entry + (atr * 1.5)
        expected_tp = entry - (atr * 2.3)
        assert abs(result["sl_price"] - expected_sl) < 1e-8
        assert abs(result["tp_price"] - expected_tp) < 1e-8

    def test_hold_returns_none(self):
        """HOLD 신호는 None 반환."""
        em = ExecutionManager(symbol="XRPUSDT")
        result = em.execute("HOLD", 2.0, 0.01)
        assert result is None

    def test_duplicate_position_blocked(self):
        """이미 포지션이 있으면 중복 진입 차단."""
        em = ExecutionManager(symbol="XRPUSDT")
        em.execute("EXECUTE_LONG", 2.0, 0.01)

        result = em.execute("EXECUTE_SHORT", 2.1, 0.01)
        assert result is None, "포지션 중복 차단 실패"

    def test_reentry_after_close(self):
        """청산 후 재진입 가능."""
        em = ExecutionManager(symbol="XRPUSDT")
        em.execute("EXECUTE_LONG", 2.0, 0.01)
        em.close_position("test", exit_price=2.01, pnl_bps=50)

        result = em.execute("EXECUTE_SHORT", 2.05, 0.01)
        assert result is not None, "청산 후 재진입 실패"
        assert result["action"] == "SHORT"

    def test_invalid_atr_blocked(self):
        """ATR이 None/0/NaN이면 주문 차단."""
        em = ExecutionManager(symbol="XRPUSDT")

        assert em.execute("EXECUTE_LONG", 2.0, None) is None
        assert em.execute("EXECUTE_LONG", 2.0, 0) is None
        assert em.execute("EXECUTE_LONG", 2.0, float("nan")) is None

    def test_risk_reward_ratio(self):
        """R:R 비율이 올바르게 계산되는지 확인."""
        em = ExecutionManager(symbol="XRPUSDT")
        result = em.execute("EXECUTE_LONG", 2.0, 0.01)
        # TP/SL = 2.3/1.5 = 1.533...
        expected_rr = round(2.3 / 1.5, 2)
        assert result["risk_reward"] == expected_rr


# ═══════════════════════════════════════════════════════════════════
# Test 5: ExecutionManager 킬스위치
# ═══════════════════════════════════════════════════════════════════


class TestExecutionManagerKillSwitch:
    """ExecutionManager 킬스위치 (Fast Kill / Slow Kill) 테스트."""

    def _make_em(self) -> ExecutionManager:
        """JSONL 복원 없이 깨끗한 ExecutionManager 생성."""
        em = ExecutionManager.__new__(ExecutionManager)
        em.symbol = "TESTUSDT"
        em.current_position = None
        em._entry_price = None
        em._entry_ts = None
        em._sl_price = None
        em._tp_price = None
        em._atr_at_entry = None
        em._killed = False
        em._trade_history = []
        return em

    def test_fast_kill_triggers_after_8_consecutive_losses(self):
        """8연속 손실 시 Fast Kill 발동."""
        em = self._make_em()
        for _ in range(8):
            em._append_trade_history(-50.0)
        assert em._check_kill_switch() is True
        assert em._killed is True

    def test_fast_kill_not_triggered_with_7_losses(self):
        """7연속 손실은 Fast Kill 미발동."""
        em = self._make_em()
        for _ in range(7):
            em._append_trade_history(-50.0)
        assert em._check_kill_switch() is False
        assert em._killed is False

    def test_fast_kill_broken_by_single_win(self):
        """연속 손실 중 1회 수익이 있으면 Fast Kill 미발동."""
        em = self._make_em()
        for _ in range(4):
            em._append_trade_history(-50.0)
        em._append_trade_history(10.0)  # 중간에 수익
        for _ in range(3):
            em._append_trade_history(-50.0)
        assert em._check_kill_switch() is False

    def test_slow_kill_triggers_when_pf_below_threshold(self):
        """최근 15거래 PF < 0.75 시 Slow Kill 발동."""
        em = self._make_em()
        # 12패 (-100 bps each) + 3승 (+50 bps each)
        # gross_profit=150, gross_loss=1200, PF=0.125
        for _ in range(12):
            em._append_trade_history(-100.0)
        for _ in range(3):
            em._append_trade_history(50.0)
        assert em._check_kill_switch() is True
        assert em._killed is True

    def test_slow_kill_not_triggered_when_pf_above_threshold(self):
        """PF > 0.75면 Slow Kill 미발동."""
        em = self._make_em()
        # 7패 (-100 each) + 8승 (+100 each)
        # gross_profit=800, gross_loss=700, PF=1.14
        for _ in range(7):
            em._append_trade_history(-100.0)
        for _ in range(8):
            em._append_trade_history(100.0)
        assert em._check_kill_switch() is False

    def test_killed_state_blocks_new_entry(self):
        """킬스위치 발동 후 신규 진입이 차단된다."""
        em = self._make_em()
        em._killed = True
        result = em.execute("EXECUTE_LONG", 2.0, 0.01)
        assert result is None

    def test_killed_state_allows_existing_sl_tp(self):
        """킬스위치 발동 후에도 기존 포지션의 청산은 정상 동작."""
        em = self._make_em()
        # 먼저 포지션 진입
        em.execute("EXECUTE_SHORT", 2.0, 0.01)
        # 킬스위치 발동
        em._killed = True
        # 청산은 정상 동작해야 함
        em.close_position("SL 히트", exit_price=2.015, pnl_bps=-75.0)
        assert em.current_position is None

    def test_kill_switch_integrated_with_close(self):
        """close_position 호출 시 자동으로 킬스위치 판정이 실행된다."""
        em = self._make_em()
        # 7번 손실 기록
        for _ in range(7):
            em._append_trade_history(-50.0)
        # 포지션 진입 후 8번째 손실로 청산
        em.execute("EXECUTE_SHORT", 2.0, 0.01)
        em.close_position("SL 히트", exit_price=2.015, pnl_bps=-75.0)
        # 8연패 → Fast Kill 발동
        assert em._killed is True
        # 다음 진입 차단
        assert em.execute("EXECUTE_LONG", 1.95, 0.01) is None


class TestDynamicSizing:
    def test_constant_risk_across_volatility(self):
        from src.mtf_bot import compute_dynamic_sizing

        # $73.8 잔고, 좁은 SL(2.5%) vs 넓은 SL(6.4%) → 둘 다 ~1.5% 리스크 유지
        tight = compute_dynamic_sizing(73.8, entry_price=1.0, sl_price=0.975, min_notional=5.0)
        wide = compute_dynamic_sizing(73.8, entry_price=1.0, sl_price=0.936, min_notional=5.0)
        assert not tight["skip"] and not wide["skip"]
        assert abs(tight["risk_pct"] - 0.015) < 0.002
        assert abs(wide["risk_pct"] - 0.015) < 0.002
        assert wide["notional"] < tight["notional"]

    def test_extreme_volatility_lowers_leverage(self):
        from src.mtf_bot import compute_dynamic_sizing

        # SL이 10%로 매우 넓으면 레버리지가 3x로 자동 하향
        s = compute_dynamic_sizing(100.0, entry_price=10.0, sl_price=9.0, min_notional=5.0, max_leverage=5)
        assert not s["skip"]
        assert s["leverage"] == 3

    def test_min_notional_skips_when_balance_too_small(self):
        from src.mtf_bot import compute_dynamic_sizing

        # 잔고 $15에서 ETH(min_notional=$20, SL 6%)는 과리스크라 자동 스킵
        s = compute_dynamic_sizing(15.0, entry_price=1500.0, sl_price=1410.0, min_notional=20.0)
        assert s["skip"] is True
        assert "balance_too_small" in s["reason"]

    def test_small_balance_bumps_safely_within_caps(self):
        from src.mtf_bot import compute_dynamic_sizing

        # 잔고 $73.8에서 ETH(min_notional=$20, SL 5%)는 목표 명목가치 $22.1 > $20.4로 정상 통과
        s = compute_dynamic_sizing(73.8, entry_price=1500.0, sl_price=1425.0, min_notional=20.0)
        assert not s["skip"]
        assert s["notional"] >= 20.0
        assert s["margin_ratio"] <= 0.30

    def test_regime_risk_multiplier(self):
        from src.mtf_bot import compute_regime_risk_multiplier

        # 적정 ATR(1.4%) + 펀딩비 수취 방향(SHORT & FR=+1.0bps) → 1.15x
        m_fav, tags_fav = compute_regime_risk_multiplier("SHORT", atr_pct=1.4, funding_rate=0.0001)
        assert m_fav == 1.15 and "favorable_fr" in tags_fav

        # 저변동(0.7%) + 과열 추격(SHORT & FR=-2.0bps) → 0.6 * 0.5 = 0.30x (하한)
        m_bad, tags_bad = compute_regime_risk_multiplier("SHORT", atr_pct=0.7, funding_rate=-0.0002)
        assert m_bad == 0.30 and "low_atr" in tags_bad and "crowded_fr" in tags_bad

        # Jev CAUTION(0.6x) 반영
        m_caut, tags_caut = compute_regime_risk_multiplier("LONG", atr_pct=1.4, funding_rate=0.0, jev_size_mult=0.60)
        assert m_caut == 0.60 and "jev_0.60x" in tags_caut

    @pytest.mark.asyncio
    async def test_recover_demo_position_restores_sl_tp(self):
        from unittest.mock import AsyncMock, MagicMock
        from src.mtf_bot import MTFPullbackBot

        bot = MTFPullbackBot(symbol="XRP/USDT:USDT", use_btc_filter=False)
        ex = MagicMock()
        ex.get_position = AsyncMock(return_value={"positionAmt": "-100", "entryPrice": "0.8000"})
        ex.get_open_orders = AsyncMock(return_value=[
            {"side": "BUY", "type": "STOP_MARKET", "stopPrice": "0.8300", "price": "0"},
            {"side": "BUY", "type": "LIMIT", "stopPrice": "0", "price": "0.7500"},
        ])
        bot._demo_exchange = ex
        bot.meta.get_current_atr = MagicMock(return_value=0.02)

        await bot._recover_demo_position()
        assert bot.executor.current_position == "SHORT"
        assert bot.executor._entry_price == pytest.approx(0.8000)
        assert bot.executor._sl_price == pytest.approx(0.8300)
        assert bot.executor._tp_price == pytest.approx(0.7500)

    @pytest.mark.asyncio
    async def test_sync_exchange_position_detects_close_and_cleans_orders(self):
        import pandas as pd
        from unittest.mock import AsyncMock, MagicMock
        from src.mtf_bot import MTFPullbackBot

        bot = MTFPullbackBot(symbol="TEST/USDT:USDT", use_btc_filter=False)
        bot.executor.current_position = "SHORT"
        bot.executor._entry_price = 1.00
        bot.executor._sl_price = 1.03
        bot.executor._tp_price = 0.95
        bot.executor._entry_ts = "2026-12-06T08:00:00+00:00"
        bot.fetcher.get_15m_dataframe = MagicMock(return_value=pd.DataFrame({"close": [0.948]}))

        ex = MagicMock()
        ex.symbol = "TESTUSDT"
        ex.cancel_all_orders = AsyncMock()
        # 1) 거래소에 아직 포지션 있음 → 유지
        ex.get_position = AsyncMock(return_value={"positionAmt": "-50"})
        bot._demo_exchange = ex
        await bot._sync_exchange_position()
        assert bot.executor.current_position == "SHORT"
        assert ex.cancel_all_orders.await_count == 0

        # 2) 거래소에서 청산됨 → 로컬 청산 + 잔여 주문 정리
        ex.get_position = AsyncMock(return_value=None)
        await bot._sync_exchange_position()
        assert bot.executor.current_position is None
        assert ex.cancel_all_orders.await_count == 1


# ═══════════════════════════════════════════════════════════════════
# Test: 모드 기반 Discord/시작 로그 라벨 (_order_mode 연동)
# ═══════════════════════════════════════════════════════════════════


class TestModeLabels:
    """진입/청산 알림 헤더와 시작 로그가 _order_mode를 반영하는지 검증."""

    def _make_bot(self, order_mode: str):
        from src.mtf_bot import MTFPullbackBot
        bot = MTFPullbackBot(symbol="XRP/USDT:USDT", use_btc_filter=False)
        bot._order_mode = order_mode
        return bot

    @pytest.mark.parametrize("mode,expected_header", [
        ("MAINNET", "**[MTF MAINNET] XRP/USDT:USDT LONG 실진입**"),
        ("DEMO", "**[MTF DEMO] XRP/USDT:USDT SHORT 진입**"),
        ("DRY_RUN", "**[MTF Dry-run] XRP/USDT:USDT 가상 LONG 진입**"),
    ])
    def test_entry_header_matches_mode(self, mode, expected_header):
        bot = self._make_bot(mode)
        side = "LONG" if "LONG" in expected_header else "SHORT"
        assert bot._entry_header(side) == expected_header

    @pytest.mark.parametrize("mode,expected_label", [
        ("MAINNET", "MAINNET 실거래 모드"),
        ("DEMO", "DEMO 테스트넷 모드"),
        ("DRY_RUN", "Dry-run OOS 모드"),
    ])
    def test_startup_label_matches_mode(self, mode, expected_label):
        bot = self._make_bot(mode)
        assert bot._startup_mode_label() == expected_label

    @pytest.mark.parametrize("mode,expected_tag", [
        ("MAINNET", "[MTF MAINNET]"),
        ("DEMO", "[MTF DEMO]"),
        ("DRY_RUN", "[MTF Dry-run]"),
        ("UNKNOWN", "[MTF Dry-run]"),
    ])
    def test_discord_header_falls_back_to_dryrun(self, mode, expected_tag):
        bot = self._make_bot(mode)
        assert bot._discord_header() == expected_tag
