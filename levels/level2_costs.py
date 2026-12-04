"""第二關：同一個動能策略，加上手續費和滑價，看曲線掉多少；再看每天調倉會怎樣。

    python levels/level2_costs.py --synthetic
    python levels/level2_costs.py --fee-bps 10 --slippage-bps 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BENCHMARK, OUT_DIR, Costs, add_common_args, edge, fmt_table,  # noqa: E402
                    get_prices, hold_benchmark, metrics, momentum_picker, plot_equity, run_backtest)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--fee-bps", type=float, default=10, help="手續費，單邊 bps（10 = 0.1%%）")
    p.add_argument("--slippage-bps", type=float, default=5, help="滑價，單邊 bps")
    args = p.parse_args(argv)

    prices = get_prices(args)
    costs = Costs(args.fee_bps, args.slippage_bps)
    pick = momentum_picker(20, 5)
    runs = {
        "Weekly, no costs": run_backtest(prices, pick, start=args.start, name="Weekly, no costs"),
        "Weekly, with costs": run_backtest(prices, pick, start=args.start, costs=costs, name="Weekly, with costs"),
        "Daily, with costs": run_backtest(prices, pick, start=args.start, costs=costs, freq="D",
                                          name="Daily, with costs"),
        f"{BENCHMARK} B&H, with costs": run_backtest(prices, hold_benchmark, start=args.start, costs=costs,
                                                     one_shot=True, name=f"{BENCHMARK} B&H, with costs"),
    }
    print(f"\n資料：{prices.source}；成本：{costs.label}（單邊）\n")
    print(fmt_table({k: metrics(v) for k, v in runs.items()}))

    a, b = runs["Weekly, no costs"], runs["Weekly, with costs"]
    gap = metrics(a)["cagr"] - metrics(b)["cagr"]
    m = metrics(b)
    one_way = (args.fee_bps + args.slippage_bps) / 1e4
    print(f"\n成本讓週動能年化少了 {gap:.2%}。粗估：年換手 {m['turnover_per_year']:.1f}x × 單邊成本 "
          f"{one_way:.2%} ≈ {m['turnover_per_year'] * one_way:.2%}（第 05 課的公式）")
    q = runs[f"{BENCHMARK} B&H, with costs"]
    for k in ("Weekly, with costs", "Daily, with costs"):
        e = edge(runs[k], q)
        print(f"{k} − QQQ：年化超額 {e['ann_excess']:+.1%}，t = {e['t']:.2f}")

    # 成本敏感度：總單邊成本從 0 到 50 bps
    print("\n成本敏感度（週調倉，單邊總成本 → 年化報酬）")
    for bps in (0, 5, 15, 30, 50):
        r = run_backtest(prices, pick, start=args.start, costs=Costs(bps, 0))
        print(f"  {bps:>3} bps → {metrics(r)['cagr']:+.2%}")

    tag = "synthetic" if args.synthetic else "real"
    path = plot_equity(list(runs.values()), OUT_DIR / f"level2_{tag}.png",
                       f"Level 2 · what costs and turnover do ({costs.label}, {tag} data)",
                       styles={"Weekly, no costs": {"ls": ":"},
                               f"{BENCHMARK} B&H, with costs": {"color": "#555555", "ls": "--"}})
    print(f"\n圖：{path}")


if __name__ == "__main__":
    main()
