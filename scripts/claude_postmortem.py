"""
MTF 거래 + TypeSafe Jev 판정 일간/주간 사후감사 (Python 정량 집계 + Claude 분석)
──────────────────────────────────────────────────────────────────────────
1. data/trade_history/mtf_*.jsonl에서 최근 N일 마감 거래 로드 (테스트 픽스처 제외)
2. logs/mtf.out에서 진입 직전 [DecisionGate][Jev] 판정을 매칭해 Precision/Recall 산출
3. ANTHROPIC_API_KEY가 있으면 Claude API로 한국어 사후감사·개선 권고 생성
4. reports/postmortem_YYYY-MM-DD.md 저장 + (--discord 시) Discord 웹훅 발송

Usage:
    python scripts/claude_postmortem.py --days 7
    python scripts/claude_postmortem.py --days 7 --discord
    python scripts/claude_postmortem.py --days 7 --no-llm
"""
from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv

load_dotenv(override=True)

KST = timezone(timedelta(hours=9))
TRADE_DIR = Path(os.getenv("MTF_TRADE_DIR", "data/trade_history"))
LOG_PATH = Path(os.getenv("MTF_LOG_PATH", "logs/mtf.out"))
REPORT_DIR = Path("reports")
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL = os.getenv("CLAUDE_AUDIT_MODEL", "claude-sonnet-5-5")
FEE_BPS = 8.0

_JEV_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*\[DecisionGate\]\[Jev\]\s+"
    r"(\w+)\s+(LONG|SHORT):\s+verdict=(\w+).*?(?:adverse|opposing)=([\d.]+),\s+(?:macro|crisis)=(\w+)"
)


def _norm_sym(sym: str) -> str:
    return sym.split(":")[0].replace("/", "").upper()


def _parse_iso(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def load_trades(days: int, trade_dir: Path = TRADE_DIR) -> list[dict]:
    if not trade_dir.exists():
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    out: list[dict] = []
    for p in sorted(trade_dir.glob("mtf_*.jsonl")):
        if "test" in p.name.lower():
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if str(r.get("reason", "")).strip().lower() == "test":
                continue
            exit_dt = _parse_iso(str(r.get("exit_ts", "")))
            if exit_dt and exit_dt < cutoff:
                continue
            out.append({
                "symbol": _norm_sym(str(r.get("symbol", ""))),
                "side": str(r.get("side", "")).upper(),
                "entry_dt": _parse_iso(str(r.get("entry_ts", ""))),
                "exit_dt": exit_dt,
                "entry_price": float(r.get("entry_price") or 0.0),
                "exit_price": float(r.get("exit_price") or 0.0),
                "gross_bps": float(r.get("pnl_bps") or 0.0),
                "net_bps": float(r.get("pnl_bps") or 0.0) - FEE_BPS,
                "reason": str(r.get("reason", "")),
            })
    out.sort(key=lambda x: x["exit_dt"] or datetime.min.replace(tzinfo=timezone.utc))
    return out


def load_jev_log(log_path: Path = LOG_PATH) -> list[dict]:
    """logs/mtf.out + 로테이트된 logs/bot*.log 전체에서 Jev 판정 로그를 수집한다."""
    candidates: list[Path] = []
    if log_path.exists():
        candidates.append(log_path)
    log_dir = log_path.parent
    if log_dir.exists():
        candidates.extend(sorted(log_dir.glob("bot*.log")))
    seen: set[tuple] = set()
    events: list[dict] = []
    for p in candidates:
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = _JEV_RE.search(ln)
            if not m:
                continue
            ts_str, sym, side, verdict, prob, crisis = m.groups()
            key = (ts_str, sym.upper(), side.upper())
            if key in seen:
                continue
            seen.add(key)
            try:
                dt_kst = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST)
                dt_utc = dt_kst.astimezone(timezone.utc)
            except ValueError:
                continue
            events.append({
                "dt": dt_utc,
                "symbol": sym.upper(),
                "side": side.upper(),
                "verdict": verdict.upper(),
                "opposing_prob": float(prob),
                "crisis": crisis.upper(),
            })
    return events


def match_trades_with_jev(trades: list[dict], jev_events: list[dict]) -> list[dict]:
    for t in trades:
        best = None
        best_diff = 120.0
        if t["entry_dt"]:
            for ev in jev_events:
                if ev["symbol"] == t["symbol"] and ev["side"] == t["side"]:
                    diff = abs((ev["dt"] - t["entry_dt"]).total_seconds())
                    if diff <= best_diff:
                        best_diff = diff
                        best = ev
        t["jev_verdict"] = best["verdict"] if best else "UNMATCHED"
        t["jev_prob"] = best["opposing_prob"] if best else None
        t["jev_crisis"] = best["crisis"] if best else None
    return trades


def _agg(subset: list[dict]) -> dict:
    n = len(subset)
    if n == 0:
        return {"n": 0, "wins": 0, "wr": 0.0, "gross_bps": 0.0, "net_bps": 0.0, "pf": 0.0, "avg_net_bps": 0.0}
    nets = [t["net_bps"] for t in subset]
    grosses = [t["gross_bps"] for t in subset]
    wins = sum(1 for x in nets if x > 0)
    gw = sum(x for x in nets if x > 0)
    gl = abs(sum(x for x in nets if x <= 0))
    pf = round(gw / gl, 2) if gl > 0 else float("inf")
    return {
        "n": n,
        "wins": wins,
        "wr": round(wins / n * 100.0, 1),
        "gross_bps": round(sum(grosses), 1),
        "net_bps": round(sum(nets), 1),
        "pf": pf,
        "avg_net_bps": round(sum(nets) / n, 1),
    }


def compute_metrics(trades: list[dict]) -> dict:
    overall = _agg(trades)
    by_sym = {}
    for sym in sorted({t["symbol"] for t in trades}):
        by_sym[sym] = _agg([t for t in trades if t["symbol"] == sym])

    by_jev = {}
    for v in ("ALLOW", "CAUTION", "PAUSE", "UNMATCHED"):
        sub = [t for t in trades if t.get("jev_verdict") == v]
        if sub:
            by_jev[v] = _agg(sub)

    # 가상 시뮬레이션: PAUSE 차단 + CAUTION 0.6x 적용 시 순수익 비교
    actual_net = sum(t["net_bps"] for t in trades)
    live_gate_net = 0.0
    for t in trades:
        v = t.get("jev_verdict")
        if v == "PAUSE":
            continue
        mult = 0.6 if v == "CAUTION" else 1.0
        live_gate_net += t["net_bps"] * mult

    worst = sorted(trades, key=lambda x: x["net_bps"])[:3]
    best = sorted(trades, key=lambda x: x["net_bps"], reverse=True)[:3]

    return {
        "overall": overall,
        "by_symbol": by_sym,
        "by_jev": by_jev,
        "shadow_vs_live_gate": {
            "actual_net_bps": round(actual_net, 1),
            "if_gate_live_net_bps": round(live_gate_net, 1),
            "delta_bps": round(live_gate_net - actual_net, 1),
        },
        "worst_trades": [
            {k: t[k] for k in ("symbol", "side", "net_bps", "reason", "jev_verdict")}
            for t in worst
        ],
        "best_trades": [
            {k: t[k] for k in ("symbol", "side", "net_bps", "reason", "jev_verdict")}
            for t in best
        ],
    }


def call_claude_audit(metrics: dict, days: int) -> Optional[str]:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return None
    prompt = (
        f"당신은 암호화폐 선물 자동매매 퀀트 리스크 감사관입니다.\n"
        f"아래는 최근 {days}일간 MTF Pullback + BTC 4h 전략의 실제 마감 거래 및 TypeSafe Jev Shadow 판정 정량 집계입니다.\n"
        f"숫자는 이미 Python으로 정확히 계산됐으니 재계산하지 말고, 간결한 한국어로 다음 3가지만 작성하세요:\n"
        f"1. 손익 및 손실 집중 패턴 진단 (2~3문장)\n"
        f"2. TypeSafe Jev 게이트 실전 차단(`DECISION_GATE_SHADOW=false`) 전환 여부 판정 (표본 수·delta_bps 근거 명시)\n"
        f"3. 다음 주 최우선 점검 항목 2가지\n\n"
        f"```json\n{json.dumps(metrics, ensure_ascii=False, indent=2)}\n```"
    )
    try:
        resp = httpx.post(
            ANTHROPIC_API_URL,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": CLAUDE_MODEL,
                "max_tokens": 6000,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        blocks = resp.json().get("content", [])
        texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
        return "\n".join(texts).strip() or None
    except Exception as e:
        return f"(Claude API 호출 실패: {e})"


def render_markdown(metrics: dict, days: int, claude_text: Optional[str]) -> str:
    now_kst = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    o = metrics["overall"]
    sv = metrics["shadow_vs_live_gate"]
    lines = [
        f"# MTF 사후감사 리포트 (최근 {days}일, {now_kst})",
        "",
        "## 1. 전체 성과 (수수료 8 bps 차감 추정 포함)",
        f"- 마감 거래: **{o['n']}건** ({o['wins']}승 {o['n'] - o['wins']}패, 승률 **{o['wr']}%**)",
        f"- Gross: **{o['gross_bps']:+.1f} bps** | Est Net: **{o['net_bps']:+.1f} bps** | FeePF: **{o['pf']}** | 건당 평균: **{o['avg_net_bps']:+.1f} bps**",
        "",
        "## 2. TypeSafe Jev 판정별 성과",
        "| 판정 | 건수 | 승률 | Net (bps) | 평균 (bps) | FeePF |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v, s in metrics["by_jev"].items():
        lines.append(f"| `{v}` | {s['n']} | {s['wr']}% | {s['net_bps']:+.1f} | {s['avg_net_bps']:+.1f} | {s['pf']} |")
    lines += [
        "",
        f"- Shadow 유지 Net: `{sv['actual_net_bps']:+.1f} bps` vs 실차단+0.6x 가정 Net: `{sv['if_gate_live_net_bps']:+.1f} bps` (차이: `{sv['delta_bps']:+.1f} bps`)",
        "",
        "## 3. 종목별 성과",
        "| 종목 | 건수 | 승률 | Net (bps) | FeePF |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for sym, s in metrics["by_symbol"].items():
        lines.append(f"| `{sym}` | {s['n']} | {s['wr']}% | {s['net_bps']:+.1f} | {s['pf']} |")
    lines.append("")
    if claude_text:
        lines += ["## 4. Claude 사후감사 진단", claude_text, ""]
    else:
        lines += [
            "## 4. Claude 사후감사 진단",
            "- `ANTHROPIC_API_KEY`가 `.env`에 설정되지 않았거나 `--no-llm`으로 실행되어 정량 집계만 출력했습니다.",
            "",
        ]
    return "\n".join(lines)


def send_discord(markdown: str) -> None:
    url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not url:
        return
    try:
        httpx.post(url, json={"content": markdown[:1900]}, timeout=10.0)
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--discord", action="store_true")
    args = ap.parse_args()

    trades = load_trades(days=args.days)
    jev_events = load_jev_log()
    matched = match_trades_with_jev(trades, jev_events)
    metrics = compute_metrics(matched)

    claude_text = None if args.no_llm else call_claude_audit(metrics, args.days)
    md = render_markdown(metrics, args.days, claude_text)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / f"postmortem_{datetime.now(KST).strftime('%Y-%m-%d')}.md"
    out_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"[saved] {out_path}")
    if args.discord:
        send_discord(md)


if __name__ == "__main__":
    main()
