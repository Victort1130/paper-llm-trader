"""Shared pieces for the three levels: data, a weekly-rebalance backtester, metrics, charts.

Paper money only. Nothing here talks to a broker. "Trades" are arithmetic on a
Python dict.

Timing rule (the look-ahead guard):
    decide on the CLOSE of day t, using only rows with date <= t,
    fill at the OPEN of the next trading day t+1.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

UNIVERSE = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "COST", "NFLX"]
BENCHMARK = "QQQ"
TRADING_DAYS = 252

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "levels"
OUT_DIR = ROOT / "runs" / "levels"


# ───────────────────────────── data ─────────────────────────────


@dataclass
class Prices:
    """Adjusted daily open and close. Rows are trading days, columns are tickers."""

    open: pd.DataFrame
    close: pd.DataFrame
    source: str

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index


def load_prices(start: str, end: str | None, synthetic: bool = False, seed: int = 0,
                tickers: list[str] | None = None) -> Prices:
    """Real data from Yahoo Finance (cached to data/levels/), or synthetic data offline."""
    tickers = tickers or UNIVERSE + [BENCHMARK]
    if synthetic:
        return synthetic_prices(tickers, start, end or "2025-12-31", seed)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{sorted(tickers)}|{start}|{end}".encode()).hexdigest()[:10]
    cache = DATA_DIR / f"prices_{key}.csv"
    if cache.exists():
        df = pd.read_csv(cache, header=[0, 1], index_col=0, parse_dates=True)
    else:
        try:
            import yfinance as yf
        except ImportError as e:  # pragma: no cover
            raise SystemExit("需要 yfinance：pip install yfinance（或改用 --synthetic 離線練習）") from e
        print(f"下載 {len(tickers)} 檔日線（Yahoo Finance，還原權值）…")
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        if raw.empty:
            raise SystemExit("下載失敗或沒有資料。檢查網路，或先用 --synthetic 玩。")
        df = raw[["Open", "Close"]]
        df.to_csv(cache)
        print(f"已快取到 {cache.relative_to(ROOT)}")
    opens, closes = df["Open"][tickers], df["Close"][tickers]
    ok = closes.notna().all(axis=1) & opens.notna().all(axis=1)
    return Prices(open=opens[ok], close=closes[ok], source=f"yahoo:{cache.name}")


def synthetic_prices(tickers: list[str], start: str, end: str, seed: int = 0) -> Prices:
    """Correlated random walks with a common market factor. For offline play and tests.

    Each stock: r_i = beta_i * m + e_i, with a little persistent drift per stock,
    so momentum is neither guaranteed to win nor guaranteed to lose.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n, k = len(dates), len(tickers)
    m = rng.normal(0.0005, 0.011, n)                       # market factor
    beta = rng.uniform(0.8, 1.5, k)
    drift = rng.normal(0.0003, 0.0004, k)
    vol = rng.uniform(0.012, 0.025, k)
    rets = m[:, None] * beta + drift + rng.normal(0, 1, (n, k)) * vol
    if BENCHMARK in tickers:                                # the "index" is just the factor
        j = tickers.index(BENCHMARK)
        rets[:, j] = m + rng.normal(0, 0.002, n)
    close = 100 * np.exp(np.cumsum(rets, axis=0))
    gap = np.exp(rng.normal(0, 0.004, (n, k)))              # overnight gap
    open_ = np.vstack([close[:1], close[:-1]]) * gap
    c = pd.DataFrame(close, index=dates, columns=tickers)
    o = pd.DataFrame(open_, index=dates, columns=tickers)
    return Prices(open=o, close=c, source=f"synthetic(seed={seed})")


class LookaheadError(RuntimeError):
    pass


def point_in_time(closes: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """The ONLY way a picker sees prices: a copy with rows date <= as_of. Later rows do not exist."""
    if as_of > closes.index[-1]:
        raise LookaheadError(f"as_of {as_of.date()} is after the last available date")
    return closes.loc[:as_of].copy()


# ─────────────────────────── strategies ───────────────────────────

# A picker gets a point-in-time close table and returns the tickers to hold
# (equal weight). Returning None means "no opinion, keep what you have".
Picker = Callable[[pd.DataFrame, pd.Timestamp], "list[str] | None"]


def momentum_picker(lookback: int = 20, top_n: int = 5) -> Picker:
    def pick(view: pd.DataFrame, as_of: pd.Timestamp) -> list[str] | None:
        stocks = [c for c in view.columns if c != BENCHMARK]
        if len(view) <= lookback:
            return None
        ret = view[stocks].iloc[-1] / view[stocks].iloc[-1 - lookback] - 1
        return list(ret.sort_values(ascending=False).index[:top_n])
    pick.__name__ = f"momentum_{lookback}d_top{top_n}"
    return pick


def hold_benchmark(view: pd.DataFrame, as_of: pd.Timestamp) -> list[str]:
    return [BENCHMARK]


# ─────────────────────────── backtester ───────────────────────────


@dataclass
class Costs:
    fee_bps: float = 0.0       # commission, % of traded notional (10 bps = 0.1%)
    slippage_bps: float = 0.0  # you buy a bit higher and sell a bit lower than the open

    @property
    def label(self) -> str:
        return f"fee {self.fee_bps:g}bp + slip {self.slippage_bps:g}bp"


@dataclass
class Result:
    name: str
    equity: pd.Series                       # daily close-to-close marked equity
    trades: list[dict] = field(default_factory=list)
    picks: dict = field(default_factory=dict)   # decision date -> list of tickers
    costs_paid: float = 0.0
    traded_notional: float = 0.0
    min_cash: float = float("inf")

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().dropna()


def decision_dates(dates: pd.DatetimeIndex, freq: str = "W") -> list[pd.Timestamp]:
    """Last trading day of each week (freq='W') or every day (freq='D'). Never the final day,
    because its fill would need tomorrow's open."""
    if freq == "D":
        ds = list(dates[:-1])
    else:
        s = pd.Series(dates, index=dates)
        ds = list(s.groupby(dates.to_period("W")).max())
        ds = [d for d in ds if d < dates[-1]]
    return ds


def run_backtest(prices: Prices, picker: Picker, *, name: str | None = None,
                 costs: Costs = Costs(), start: str | None = None, freq: str = "W",
                 cash: float = 100_000.0, one_shot: bool = False) -> Result:
    """Equal-weight the picker's names. Decide at close t, fill at open t+1.

    one_shot=True buys once and never rebalances (buy-and-hold benchmark).
    Fractional shares are allowed to keep the arithmetic readable.
    """
    o, c = prices.open, prices.close
    dates = c.index
    first = dates[dates >= pd.Timestamp(start)][0] if start else dates[0]
    deciders = [d for d in decision_dates(dates, freq) if d >= first]
    if one_shot:
        deciders = deciders[:1]
    next_day = {d: dates[dates.get_loc(d) + 1] for d in deciders}
    fill_on = {next_day[d]: d for d in deciders}

    shares: dict[str, float] = {}
    res = Result(name=name or getattr(picker, "__name__", "strategy"), equity=pd.Series(dtype=float))
    pending: list[str] | None = None
    eq = {}
    slip, fee = costs.slippage_bps / 1e4, costs.fee_bps / 1e4

    for day in dates[dates >= first]:
        # 1) morning: fill yesterday's decision at today's open
        if day in fill_on and pending is not None:
            px = o.loc[day]
            equity_open = cash + sum(q * px[t] for t, q in shares.items())
            target = {t: equity_open / len(pending) / px[t] for t in pending}
            # sells first (frees cash), then buys
            for t in sorted(set(shares) | set(target)):
                delta = target.get(t, 0.0) - shares.get(t, 0.0)
                if delta < -1e-12:
                    p = px[t] * (1 - slip)
                    notional = -delta * p
                    cash += notional - notional * fee
                    res.costs_paid += notional * fee + (-delta) * px[t] * slip
                    res.traded_notional += notional
                    shares[t] = shares.get(t, 0.0) + delta
                    res.trades.append(dict(decided=fill_on[day], filled=day, ticker=t, side="SELL",
                                           qty=-delta, open=px[t], price=p))
            buys = {t: target[t] - shares.get(t, 0.0) for t in target if target[t] - shares.get(t, 0.0) > 1e-12}
            need = sum(q * px[t] * (1 + slip) * (1 + fee) for t, q in buys.items())
            scale = min(1.0, cash / need) if need > 0 else 1.0   # no leverage: never spend cash you lack
            for t, q in buys.items():
                q *= scale
                p = px[t] * (1 + slip)
                notional = q * p
                cash -= notional + notional * fee
                res.costs_paid += notional * fee + q * px[t] * slip
                res.traded_notional += notional
                shares[t] = shares.get(t, 0.0) + q
                res.trades.append(dict(decided=fill_on[day], filled=day, ticker=t, side="BUY",
                                       qty=q, open=px[t], price=p))
            shares = {t: q for t, q in shares.items() if abs(q) > 1e-12}
            res.min_cash = min(res.min_cash, cash)
            pending = None
        # 2) evening: mark to close
        eq[day] = cash + sum(q * c.loc[day, t] for t, q in shares.items())
        # 3) evening: decide using data up to and including today
        if day in next_day:
            view = point_in_time(c, day)
            picks = picker(view, day)
            if picks is not None:
                res.picks[day] = list(picks)
                pending = list(picks)
    res.equity = pd.Series(eq, name=res.name)
    return res


# ───────────────────────────── metrics ─────────────────────────────


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


def sharpe(r: pd.Series) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def t_stat(r: pd.Series) -> float:
    """t of the mean daily return = daily Sharpe × √N (lesson 02)."""
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(len(r))) if sd > 0 else float("nan")


def metrics(res: Result) -> dict:
    eq, r = res.equity, res.returns
    years = len(r) / TRADING_DAYS
    avg_eq = float(eq.mean())
    return {
        "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1),
        "cagr": float((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) if years > 0 else float("nan"),
        "vol": float(r.std(ddof=1) * math.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(eq),
        "turnover_per_year": res.traded_notional / avg_eq / years if years > 0 else float("nan"),
        "costs_paid": res.costs_paid,
    }


def edge(a: Result, b: Result) -> dict:
    """Daily differential return D = a − b. Is a's edge over b distinguishable from luck?"""
    d = (a.returns - b.returns).dropna()
    return {"ann_excess": float(d.mean() * TRADING_DAYS), "info_ratio": sharpe(d), "t": t_stat(d), "days": len(d)}


def fmt_table(rows: dict[str, dict]) -> str:
    cols = [("total_return", "總報酬", "{:+.1%}"), ("cagr", "年化", "{:+.1%}"), ("vol", "波動", "{:.1%}"),
            ("sharpe", "夏普", "{:.2f}"), ("max_drawdown", "最大回撤", "{:.1%}"),
            ("turnover_per_year", "年換手", "{:.1f}x"), ("costs_paid", "成本$", "{:,.0f}")]
    w = max(len(k) for k in rows) + 2
    head = "策略".ljust(w) + "".join(f"{h:>10}" for _, h, _ in cols)
    lines = [head, "-" * len(head)]
    for k, m in rows.items():
        lines.append(k.ljust(w) + "".join(f"{f.format(m[c]):>12}" for c, _, f in cols))
    return "\n".join(lines)


# ───────────────────────────── charts ─────────────────────────────

COLORS = ["#2a6fdb", "#e8833a", "#3aa76d", "#c94f7c", "#7d5fc9", "#8c8c8c", "#b59a1b", "#1b9fb5"]


def plot_equity(results: list[Result], path: Path, title: str, styles: dict | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = styles or {}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.2]})
    for i, r in enumerate(results):
        st = {"color": COLORS[i % len(COLORS)], "lw": 1.8, **styles.get(r.name, {})}
        ax1.plot(r.equity.index, r.equity / r.equity.iloc[0], label=r.name, **st)
        ax2.plot(r.equity.index, r.equity / r.equity.cummax() - 1, **st)
    ax1.set_ylabel("Growth of $1")
    ax1.set_title(title, loc="left", fontsize=12)
    ax1.legend(frameon=False, fontsize=9)
    ax2.set_ylabel("Drawdown")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def add_common_args(p) -> None:
    p.add_argument("--start", default="2024-01-01", help="第一個決策日（之前的資料只拿來算指標）")
    p.add_argument("--end", default=None, help="最後一天，預設到最新")
    p.add_argument("--synthetic", action="store_true", help="用合成價格離線玩（不需網路）")
    p.add_argument("--seed", type=int, default=0, help="合成資料的亂數種子")


def get_prices(args) -> Prices:
    warmup = (pd.Timestamp(args.start) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    prices = load_prices(warmup, args.end, synthetic=args.synthetic, seed=args.seed)
    if args.synthetic:
        print("⚠ 合成資料：這不是真實股價，只用來練習流程。")
    return prices
