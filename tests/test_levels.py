"""Tests for the three levels. Offline: synthetic prices, no network, no LLM."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "levels"))
import common as C  # noqa: E402
import level3_llm as L3  # noqa: E402


@pytest.fixture(scope="module")
def prices():
    return C.synthetic_prices(C.UNIVERSE + [C.BENCHMARK], "2023-09-01", "2024-12-31", seed=1)


def tamper_after(prices, t, seed=99):
    rng = np.random.default_rng(seed)
    o, c = prices.open.copy(), prices.close.copy()
    later = c.index > t
    c.loc[later] = rng.uniform(1, 1000, c.loc[later].shape)
    o.loc[later] = rng.uniform(1, 1000, o.loc[later].shape)
    return C.Prices(open=o, close=c, source="tampered")


# ── look-ahead ──

def test_point_in_time_has_no_future_rows(prices):
    t = prices.dates[200]
    view = C.point_in_time(prices.close, t)
    assert view.index[-1] == t
    with pytest.raises(C.LookaheadError):
        C.point_in_time(prices.close, prices.dates[-1] + pd.Timedelta(days=1))


def test_tampering_the_future_does_not_change_todays_decision_or_prompt(prices):
    t = prices.dates[200]
    bad = tamper_after(prices, t)
    pick = C.momentum_picker()
    assert pick(C.point_in_time(prices.close, t), t) == pick(C.point_in_time(bad.close, t), t)
    assert L3.build_prompt(C.point_in_time(prices.close, t)) == L3.build_prompt(C.point_in_time(bad.close, t))


def test_backtest_equity_up_to_t_ignores_the_future(prices):
    t = prices.dates[250]
    bad = tamper_after(prices, t)
    a = C.run_backtest(prices, C.momentum_picker(), start="2024-01-01", costs=C.Costs(10, 5))
    b = C.run_backtest(bad, C.momentum_picker(), start="2024-01-01", costs=C.Costs(10, 5))
    pd.testing.assert_series_equal(a.equity.loc[:t], b.equity.loc[:t], check_names=False)


def test_decision_at_close_t_fills_at_open_t_plus_1(prices):
    r = C.run_backtest(prices, C.momentum_picker(), start="2024-01-01", costs=C.Costs(0, 5))
    dates = prices.dates
    for tr in r.trades:
        assert tr["filled"] == dates[dates.get_loc(tr["decided"]) + 1]
        o = prices.open.loc[tr["filled"], tr["ticker"]]
        assert tr["open"] == o
        assert tr["price"] == pytest.approx(o * (1.0005 if tr["side"] == "BUY" else 0.9995))


# ── costs ──

def test_costs_only_hurt_and_fee_is_exact(prices):
    free = C.run_backtest(prices, C.momentum_picker(), start="2024-01-01")
    fee = C.run_backtest(prices, C.momentum_picker(), start="2024-01-01", costs=C.Costs(10, 0))
    assert free.costs_paid == 0
    assert fee.equity.iloc[-1] < free.equity.iloc[-1]
    assert fee.costs_paid == pytest.approx(fee.traded_notional * 0.001)


def test_no_leverage(prices):
    r = C.run_backtest(prices, C.momentum_picker(), start="2024-01-01", costs=C.Costs(30, 20))
    assert r.min_cash >= -1e-6


def test_buy_and_hold_trades_once(prices):
    r = C.run_backtest(prices, C.hold_benchmark, start="2024-01-01", one_shot=True)
    assert len(r.trades) == 1 and r.trades[0]["ticker"] == C.BENCHMARK


# ── metrics ──

def test_max_drawdown_known_answer():
    eq = pd.Series([100, 120, 90, 130, 104])
    assert C.max_drawdown(eq) == pytest.approx(-0.25)


def test_t_stat_is_daily_sharpe_times_sqrt_n():
    r = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 500))
    assert C.t_stat(r) == pytest.approx(r.mean() / r.std() * np.sqrt(500))
    assert C.sharpe(r) == pytest.approx(r.mean() / r.std() * np.sqrt(252))


# ── level 3 ──

def test_prompt_is_anonymised(prices):
    text = L3.build_prompt(C.point_in_time(prices.close, prices.dates[200]))
    for t in C.UNIVERSE + [C.BENCHMARK]:
        assert t not in text
    assert "202" not in text  # no years


def test_parse_ranking_rejects_bad_output():
    good = list(L3.ALIASES.values())
    assert L3.parse_ranking(json.dumps({"ranking": good, "reason": "x"})) == good
    assert L3.parse_ranking("not json") is None
    assert L3.parse_ranking(json.dumps({"ranking": good[:9], "reason": "x"})) is None
    assert L3.parse_ranking(json.dumps({"ranking": good[:9] + good[:1], "reason": "x"})) is None


def test_stub_is_reproducible_and_logs_every_call(prices, tmp_path):
    a = C.run_backtest(prices, L3.llm_picker(L3.StubBrain(1), tmp_path / "a.jsonl"), start="2024-01-01")
    b = C.run_backtest(prices, L3.llm_picker(L3.StubBrain(1), tmp_path / "b.jsonl"), start="2024-01-01")
    assert a.picks == b.picks
    lines = (tmp_path / "a.jsonl").read_text().splitlines()
    assert len(lines) == len(a.picks)
    rec = json.loads(lines[0])
    assert {"prompt", "raw_output", "parsed_ranking", "prompt_sha"} <= rec.keys()


def test_rerun_resumes_from_log_without_new_calls(prices, tmp_path):
    log = tmp_path / "r.jsonl"
    C.run_backtest(prices, L3.llm_picker(L3.StubBrain(2), log), start="2024-01-01")
    pick = L3.llm_picker(L3.StubBrain(2), log)
    C.run_backtest(prices, pick, start="2024-01-01")
    assert pick.stats["calls"] == 0 and pick.stats["reused"] > 0


def test_invalid_llm_reply_keeps_previous_holdings(prices, tmp_path):
    class Broken:
        label = "broken"
        def ask(self, prompt, as_of):
            return {"text": "{\"ranking\": [\"Stock_A\"]}"}
    pick = L3.llm_picker(Broken(), tmp_path / "x.jsonl")
    r = C.run_backtest(prices, pick, start="2024-01-01")
    assert r.trades == [] and pick.stats["invalid"] > 0


# ── safety ──

def test_no_broker_sdk_imported():
    banned = ("alpaca", "ib_insync", "ibapi", "ccxt", "shioaji", "robin_stocks", "tda", "schwab")
    for f in (Path(__file__).resolve().parent.parent / "levels").glob("*.py"):
        src = f.read_text()
        for b in banned:
            assert f"import {b}" not in src and f"from {b}" not in src, (f.name, b)


def test_claude_brain_request_shape(monkeypatch, prices):
    """Live path with a fake SDK client: fixed model/effort/schema, no temperature, parsed reply."""
    sent = {}
    good = list(L3.ALIASES.values())

    class Block:
        type, text = "text", json.dumps({"ranking": good, "reason": "ok"})

    class Resp:
        content, model, stop_reason, usage = [Block()], L3.MODEL, "end_turn", None

    class Msgs:
        def create(self, **kw):
            sent.update(kw)
            return Resp()

    brain = L3.ClaudeBrain.__new__(L3.ClaudeBrain)
    brain.client = type("Cl", (), {"beta": type("B", (), {"messages": Msgs()})()})()
    brain.run, brain.effort = 1, "medium"
    out = brain.ask("hi", prices.dates[100])
    assert sent["model"] == "claude-opus-5-5" and "temperature" not in sent
    assert sent["output_config"]["effort"] == "medium"
    assert sent["output_config"]["format"]["schema"]["properties"]["ranking"]["items"]["enum"] == good
    assert L3.parse_ranking(out["text"]) == good
