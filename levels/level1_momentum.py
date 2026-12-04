"""第一關：每週買動能前 5 名，和 QQQ 買進持有比一比。沒有成本、沒有 LLM。

    python levels/level1_momentum.py              # 真實資料（Yahoo Finance）
    python levels/level1_momentum.py --synthetic  # 離線合成資料
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BENCHMARK, OUT_DIR, add_common_args, edge, fmt_table, get_prices,  # noqa: E402
                    hold_benchmark, metrics, momentum_picker, plot_equity, run_backtest)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--lookback", type=int, default=20, help="動能回看天數")
    p.add_argument("--top", type=int, default=5, help="每週買前幾名")
    args = p.parse_args(argv)

    prices = get_prices(args)
    mom = run_backtest(prices, momentum_picker(args.lookback, args.top), start=args.start,
                       name=f"Momentum top{args.top} ({args.lookback}d)")
    qqq = run_backtest(prices, hold_benchmark, start=args.start, one_shot=True, name=f"{BENCHMARK} buy & hold")

    print(f"\n資料：{prices.source}，{mom.equity.index[0].date()} → {mom.equity.index[-1].date()}，"
          f"{len(mom.picks)} 次週調倉\n")
    print(fmt_table({mom.name: metrics(mom), qqq.name: metrics(qqq)}))
    e = edge(mom, qqq)
    print(f"\n動能 − QQQ：年化超額 {e['ann_excess']:+.1%}，資訊比率 {e['info_ratio']:.2f}，"
          f"t = {e['t']:.2f}（{e['days']} 天）")
    last = max(mom.picks)
    print(f"最近一次（{last.date()} 收盤決定）持有：{', '.join(mom.picks[last])}")

    tag = "synthetic" if args.synthetic else "real"
    path = plot_equity([mom, qqq], OUT_DIR / f"level1_{tag}.png",
                       f"Level 1 · weekly momentum vs {BENCHMARK} · no costs ({tag} data)",
                       styles={qqq.name: {"color": "#555555", "ls": "--"}})
    print(f"\n圖：{path}")


if __name__ == "__main__":
    main()
