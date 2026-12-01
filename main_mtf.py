"""MTF Pullback Bot — Multi-Symbol Demo/OOS Entry Point with Market Intel & Jev Gate."""

import asyncio
import os
import signal as sig
from dotenv import load_dotenv
from loguru import logger
from src.mtf_bot import MTFPullbackBot
from src.decision_gate import DecisionGate
from src.logger_setup import setup_logger

load_dotenv()

_DEFAULT_SYMBOLS = "LINK/USDT:USDT,AVAX/USDT:USDT,SOL/USDT:USDT,DOGE/USDT:USDT,XRP/USDT:USDT"


async def _news_refresh_loop(gate: DecisionGate, symbols: list[str]):
    """4시간 주기로 GPT 뉴스 요약을 갱신한다."""
    while True:
        try:
            await gate.refresh_news_if_due(symbols)
        except Exception as e:
            logger.warning(f"[NewsLoop] 갱신 실패 (무시): {e}")
        await asyncio.sleep(1800)  # 30분마다 TTL 체크 (실제 API 호출은 4시간마다)


async def main():
    setup_logger(log_level="INFO")

    if os.getenv("MTF_SYMBOL"):
        symbols = [os.getenv("MTF_SYMBOL").strip()]
    else:
        raw = os.getenv("MTF_SYMBOLS", _DEFAULT_SYMBOLS)
        symbols = [s.strip() for s in raw.split(",") if s.strip()]

    max_positions = int(os.getenv("MTF_MAX_POSITIONS", "3"))
    gate = DecisionGate()
    bots: list[MTFPullbackBot] = []

    def count_open_positions() -> int:
        return sum(1 for b in bots if b.executor.current_position is not None)

    for sym in symbols:
        bots.append(
            MTFPullbackBot(
                symbol=sym,
                use_btc_filter=True,
                decision_gate=gate,
                open_positions_counter=count_open_positions,
                max_positions=max_positions,
            )
        )

    logger.info(
        f"MTF Pullback 멀티심볼 봇 시작: {symbols} | 최대 포지션={max_positions} | "
        f"Jev Shadow={gate.shadow_mode}"
    )

    loop = asyncio.get_running_loop()
    shutdown = asyncio.Event()

    def _on_signal():
        logger.warning("종료 시그널 수신 (SIGTERM/SIGINT)")
        shutdown.set()

    for s in (sig.SIGTERM, sig.SIGINT):
        loop.add_signal_handler(s, _on_signal)

    tasks = [asyncio.create_task(b.run(), name=f"mtf-{b.symbol}") for b in bots]
    tasks.append(asyncio.create_task(_news_refresh_loop(gate, symbols), name="news-loop"))
    shutdown_task = asyncio.create_task(shutdown.wait(), name="shutdown-wait")

    await asyncio.wait(
        tasks + [shutdown_task],
        return_when=asyncio.FIRST_COMPLETED,
    )

    for t in tasks + [shutdown_task]:
        t.cancel()
    await asyncio.gather(*tasks, shutdown_task, return_exceptions=True)
    logger.info("MTF Pullback 멀티심볼 봇 종료")


if __name__ == "__main__":
    asyncio.run(main())
