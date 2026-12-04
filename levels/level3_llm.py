"""第三關：把「選誰」換成 LLM。每週請模型把 10 檔排名，買前 5 名，同一設定跑 5 次。

    python levels/level3_llm.py --synthetic          # 乾跑：沒有 API key 也能玩（隨機排名代替 LLM）
    python levels/level3_llm.py --mode live --yes    # 真的呼叫 Claude（會花你的 API 費用）

乾跑模式的「LLM」是隨機排名的猴子，圖和表都會標 STUB。它讓你先看懂流程、日誌和
5 次一致性的報表長什麼樣，再決定要不要花錢。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import string
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BENCHMARK, OUT_DIR, UNIVERSE, Costs, Result, add_common_args, edge,  # noqa: E402
                    fmt_table, get_prices, hold_benchmark, metrics, momentum_picker, plot_equity,
                    run_backtest)

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "rank_v1.txt"
PROMPT_TEMPLATE = PROMPT_PATH.read_text()
PROMPT_SHA = hashlib.sha256(PROMPT_TEMPLATE.encode()).hexdigest()[:12]
MODEL = "claude-opus-5-5"
ALIASES = {t: f"Stock_{string.ascii_uppercase[i]}" for i, t in enumerate(UNIVERSE)}


def schema(aliases: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "ranking": {"type": "array", "items": {"type": "string", "enum": aliases}},
            "reason": {"type": "string"},
        },
        "required": ["ranking", "reason"],
        "additionalProperties": False,
    }


# ─────────────────────── prompt (point-in-time, anonymised) ───────────────────────


def market_snapshot(view: pd.DataFrame) -> dict:
    """Numbers the model sees. Built only from `view` (rows <= as_of). No tickers, no dates."""
    out = {}
    for t in UNIVERSE + [BENCHMARK]:
        s = view[t].dropna()
        base = s.iloc[-21]
        r = s.pct_change()
        out["Index" if t == BENCHMARK else ALIASES[t]] = {
            "last_20_closes_rebased": [round(float(x / base * 100), 2) for x in s.iloc[-20:]],
            "ret_5d_pct": round(float(s.iloc[-1] / s.iloc[-6] - 1) * 100, 2),
            "ret_20d_pct": round(float(s.iloc[-1] / s.iloc[-21] - 1) * 100, 2),
            "ret_60d_pct": round(float(s.iloc[-1] / s.iloc[-61] - 1) * 100, 2) if len(s) > 60 else None,
            "vol_20d_annual_pct": round(float(r.iloc[-20:].std() * (252 ** 0.5)) * 100, 1),
        }
    return out


def build_prompt(view: pd.DataFrame) -> str:
    snap = market_snapshot(view)
    body = "{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in snap.items()) + "\n}"
    return PROMPT_TEMPLATE.replace("{market_data}", body)


def parse_ranking(text: str) -> list[str] | None:
    """Valid only if it is a permutation of all ten aliases. Anything else → None (keep last holdings)."""
    try:
        data = json.loads(text)
        ranking = data["ranking"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    if sorted(ranking) != sorted(ALIASES.values()):
        return None
    return ranking


# ───────────────────────────── the two "brains" ─────────────────────────────


class StubBrain:
    """Dry mode. A seeded random ranking: a monkey, not an LLM. Costs nothing."""

    label = "STUB random ranking"

    def __init__(self, run: int):
        self.run = run

    def ask(self, prompt: str, as_of: pd.Timestamp) -> dict:
        rng = random.Random(f"{self.run}|{as_of.date()}")
        ranking = list(ALIASES.values())
        rng.shuffle(ranking)
        return {"text": json.dumps({"ranking": ranking, "reason": "stub: random order"}),
                "model_served": "stub", "usage": {}, "params": {"mode": "dry"}}


class ClaudeBrain:
    """Live mode. Calls the Claude Messages API with fixed model, effort, prompt and schema.

    Temperature cannot be fixed: current Claude models reject `temperature` with HTTP 400.
    So what stays fixed is model id + effort + prompt hash + output schema, and the 5 runs
    measure the variation that remains.
    """

    label = f"Claude ({MODEL})"

    def __init__(self, run: int, effort: str):
        import anthropic
        self.client = anthropic.Anthropic()
        self.run, self.effort = run, effort

    def ask(self, prompt: str, as_of: pd.Timestamp) -> dict:
        params = {"model": MODEL, "max_tokens": 16000,
                  "output_config": {"effort": self.effort,
                                    "format": {"type": "json_schema", "schema": schema(list(ALIASES.values()))}}}
        t0 = time.monotonic()
        resp = self.client.beta.messages.create(
            **params, messages=[{"role": "user", "content": prompt}],
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        usage = resp.usage.model_dump() if hasattr(resp.usage, "model_dump") else {}
        return {"text": text, "model_served": resp.model, "stop_reason": resp.stop_reason,
                "usage": usage, "request_id": getattr(resp, "_request_id", None),
                "latency_s": round(time.monotonic() - t0, 2), "params": {**params, "fallbacks": "default"}}


def llm_picker(brain, log_path: Path, top_n: int = 5):
    """Wraps a brain as a picker. Every call is one JSONL line. Re-running resumes from the log."""
    done = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            rec = json.loads(line)
            if rec["prompt_sha"] == PROMPT_SHA and rec["mode"] == brain.label:
                done[rec["as_of"]] = rec
    reverse = {v: k for k, v in ALIASES.items()}
    stats = {"calls": 0, "reused": 0, "invalid": 0}

    def pick(view: pd.DataFrame, as_of: pd.Timestamp) -> list[str] | None:
        key = str(as_of.date())
        if key in done:
            stats["reused"] += 1
            ranking = done[key]["parsed_ranking"]
        else:
            prompt = build_prompt(view)
            try:
                out = brain.ask(prompt, as_of)
            except Exception as e:  # API error → no trade this week, logged
                out = {"text": "", "error": f"{type(e).__name__}: {e}"}
            ranking = parse_ranking(out.get("text", ""))
            stats["calls"] += 1
            rec = {"as_of": key, "mode": brain.label, "prompt_sha": PROMPT_SHA, "prompt": prompt,
                   "raw_output": out.pop("text", ""), "parsed_ranking": ranking, **out}
            with log_path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        if ranking is None:
            stats["invalid"] += 1
            return None  # keep last week's holdings
        return [reverse[a] for a in ranking[:top_n]]

    pick.stats = stats
    return pick


# ───────────────────────────── consistency ─────────────────────────────


def overlap(results: list[Result]) -> float:
    """Average pairwise Jaccard overlap of the weekly top-5 sets across runs (1 = identical picks)."""
    dates = set.intersection(*(set(r.picks) for r in results))
    vals = []
    for d in dates:
        sets = [set(r.picks[d]) for r in results]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                vals.append(len(sets[i] & sets[j]) / len(sets[i] | sets[j]))
    return sum(vals) / len(vals) if vals else float("nan")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.set_defaults(start="2026-01-01")
    p.add_argument("--mode", choices=["auto", "dry", "live"], default="auto",
                   help="auto：有 ANTHROPIC_API_KEY 就 live，否則 dry")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    p.add_argument("--fee-bps", type=float, default=10)
    p.add_argument("--slippage-bps", type=float, default=5)
    p.add_argument("--yes", action="store_true", help="live 模式下確認要花 API 費用")
    args = p.parse_args(argv)

    mode = args.mode
    if mode == "auto":
        mode = "live" if os.environ.get("ANTHROPIC_API_KEY") else "dry"
    prices = get_prices(args)
    costs = Costs(args.fee_bps, args.slippage_bps)

    if mode == "live":
        n_weeks = len([d for d in prices.dates if d >= pd.Timestamp(args.start)]) // 5
        print(f"\nLIVE：約 {n_weeks} 週 × {args.runs} 次 ≈ {n_weeks * args.runs} 次 API 呼叫，"
              f"模型 {MODEL}，effort={args.effort}。中斷後重跑會從日誌接續，不重複計費。")
        if not args.yes:
            sys.exit("確認要花費後加上 --yes 再跑一次。")
    else:
        print("\n" + "=" * 64 + "\n DRY / STUB 模式：沒有呼叫任何 LLM。\n"
              " 「LLM」是隨機排名的猴子，用來練習流程與看報表，不代表 LLM 的能力。\n" + "=" * 64)

    tag = ("synthetic" if args.synthetic else "real") + ("_stub" if mode == "dry" else "_live")
    out_dir = OUT_DIR / f"level3_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: list[Result] = []
    for k in range(1, args.runs + 1):
        brain = StubBrain(k) if mode == "dry" else ClaudeBrain(k, args.effort)
        pick = llm_picker(brain, out_dir / f"run{k}_calls.jsonl")
        name = f"{'STUB' if mode == 'dry' else 'LLM'} run {k}"
        r = run_backtest(prices, pick, start=args.start, costs=costs, name=name)
        runs.append(r)
        s = pick.stats
        print(f"  {name}: 新呼叫 {s['calls']}，沿用日誌 {s['reused']}，無效回覆 {s['invalid']}")

    mom = run_backtest(prices, momentum_picker(20, 5), start=args.start, costs=costs, name="Momentum top5")
    qqq = run_backtest(prices, hold_benchmark, start=args.start, costs=costs, one_shot=True,
                       name=f"{BENCHMARK} buy & hold")

    rows = {r.name: metrics(r) for r in runs + [mom, qqq]}
    print(f"\n資料：{prices.source}；成本：{costs.label}；prompt sha {PROMPT_SHA}\n")
    print(fmt_table(rows))

    llm_m = pd.DataFrame([rows[r.name] for r in runs])
    print(f"\n{len(runs)} 次之間的差異（平均 ± 標準差，最小 ~ 最大）")
    for c, lab, f in [("cagr", "年化", "{:+.2%}"), ("sharpe", "夏普", "{:.2f}"), ("max_drawdown", "最大回撤", "{:.1%}")]:
        s = llm_m[c]
        print(f"  {lab}: {f.format(s.mean())} ± {f.format(s.std()).lstrip('+')}  "
              f"({f.format(s.min())} ~ {f.format(s.max())})")
    print(f"  每週前 5 名的平均重疊（Jaccard，1 = 每次都選一樣）：{overlap(runs):.2f}")

    print("\n每一次 vs 動能（D = 該次 − 動能，看 t 值）")
    for r in runs:
        e = edge(r, mom)
        print(f"  {r.name}: 年化超額 {e['ann_excess']:+.1%}，t = {e['t']:+.2f}")
    wins = sum(metrics(r)["sharpe"] > rows[mom.name]["sharpe"] for r in runs)
    print(f"  夏普贏過動能的次數：{wins}/{len(runs)}")

    (out_dir / "summary.json").write_text(json.dumps(
        {"mode": mode, "model": MODEL if mode == "live" else "stub", "effort": args.effort,
         "prompt_sha": PROMPT_SHA, "costs": vars(costs), "data": prices.source, "metrics": rows,
         "overlap": overlap(runs)}, indent=1, default=str))
    styles = {r.name: {"color": "#2a6fdb", "lw": 1, "alpha": 0.55} for r in runs}
    styles[mom.name] = {"color": "#e8833a", "lw": 2.2}
    styles[qqq.name] = {"color": "#555555", "ls": "--", "lw": 2}
    title = f"Level 3 · {'STUB (random, not an LLM)' if mode == 'dry' else MODEL} × {len(runs)} runs vs momentum"
    path = plot_equity(runs + [mom, qqq], out_dir / "equity.png", title, styles=styles)
    print(f"\n圖：{path}\n日誌：{out_dir}/run*_calls.jsonl（每一行是一次完整的 prompt 與回覆）")


if __name__ == "__main__":
    main()
