"""The replay: no look-ahead, honest accounting, and the same decisions as the live bot."""

import numpy as np
import pandas as pd
import pytest

from paperbot import backtest as B
from paperbot.config import load_config

TICKERS = ["AAPL", "MSFT", "JPM", "GLD", "TLT"]


@pytest.fixture
def config():
    cfg = load_config()
    cfg["optimiser"]["return_window"] = 20
    cfg["risk"].update(max_drawdown=1.0, max_volatility=10.0)
    cfg["overlay"].update(n_bootstrap=50, seed=1, lookback_days=10)
    cfg["execution"]["cost_bps"] = 0.0
    return cfg


def make_bars(days=45, per_day=7, seed=5, vol=0.004):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=days)
    index = pd.DatetimeIndex(
        [d + pd.Timedelta(hours=10 + h) for d in dates for h in range(per_day)]
    )
    r = rng.normal(0.0001, vol, size=(len(index), len(TICKERS)))
    close = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=index, columns=TICKERS)
    open_ = close.shift(1).fillna(100.0)
    return B.Bars(open_, close)


def daily_from(bars):
    return bars.close.groupby(bars.close.index.normalize()).last()


def run(bars, config, name, rf=0.0, daily=None):
    daily = daily_from(bars) if daily is None else daily
    rates = pd.Series(rf, index=daily.index)
    return B.replay(bars, daily, rates, config, name)


@pytest.mark.parametrize("name", ["equal", "baseline", "kelly"])
def test_future_prices_never_change_the_past(config, name):
    bars = make_bars()
    cut = len(bars.close) - 40
    moment = bars.close.index[cut]
    changed = B.Bars(bars.open.copy(), bars.close.copy())
    changed.close.iloc[cut:] *= np.linspace(0.5, 2.0, len(TICKERS))
    changed.open.iloc[cut + 1 :] *= np.linspace(0.5, 2.0, len(TICKERS))
    before, after = run(bars, config, name), run(changed, config, name)
    # Equity at ``moment`` is marked at that bar's open, which had not changed yet.
    pd.testing.assert_series_equal(before.equity.loc[:moment], after.equity.loc[:moment])
    assert len(before.equity.loc[:moment]) > 100
    assert not np.allclose(before.equity.iloc[-39:], after.equity.iloc[-39:])


def test_equal_weight_matches_a_hand_calculation(config):
    bars = make_bars(days=25)
    result = run(bars, config, "equal")
    growth = (bars.open.shift(-1) / bars.open).mean(axis=1).dropna()
    first = result.equity.index[0]
    expected = 100_000 * growth.loc[first:].prod()
    assert result.equity.iloc[-1] == pytest.approx(expected, rel=1e-9)


def test_costs_only_make_things_worse(config):
    bars = make_bars()
    free = run(bars, config, "baseline")
    config["execution"]["cost_bps"] = 5.0
    paid = run(bars, config, "baseline")
    assert paid.equity.iloc[-1] < free.equity.iloc[-1]
    assert paid.costs > 0 and free.costs == 0


def test_idle_cash_earns_the_risk_free_rate(config):
    bars = make_bars(days=30)
    config["risk"]["max_volatility"] = 1e-9  # every trade blocked, so it stays in cash
    result = run(bars, config, "baseline", rf=0.0002)
    nights = len(set(result.equity.index.normalize())) - 1
    assert result.equity.iloc[-1] == pytest.approx(100_000 * 1.0002**nights)
    assert result.blocked == len(result.equity)


def test_breaker_goes_to_cash_until_the_next_bar(config):
    bars = make_bars(vol=0.03)
    result = run(bars, config, "kelly")
    assert result.breaker_hits > 0
    assert run(bars, config, "baseline").breaker_hits == 0
    assert run(bars, config, "kelly_no_breaker").breaker_hits == 0


def test_a_breaker_in_a_drawdown_can_lock_the_account_out(config):
    """Known flaw, kept as the bot ran: in cash, it cannot climb back above the limit."""
    config["risk"]["max_drawdown"] = 0.02
    result = run(make_bars(vol=0.03), config, "kelly")
    assert result.breaker_hits > 0
    assert result.blocked > 20
    assert result.equity.iloc[-20:].nunique() == 1


def test_stats_measure_sharpe_above_cash():
    idx = pd.bdate_range("2020-01-01", periods=400)
    rf = pd.Series(0.0001, index=idx)
    rng = np.random.default_rng(0)
    cash_plus_noise = 1 + 0.0001 + rng.normal(0, 1e-3, 400)
    equity = pd.Series(100 * np.cumprod(cash_plus_noise), index=idx)
    stats = B.stats(equity, rf)
    raw = equity.pct_change().dropna()
    assert stats["sharpe"] == pytest.approx((raw - 0.0001).mean() / raw.std() * 252**0.5)
    assert stats["max_drawdown"] < 0


def test_sharpe_gap_interval_covers_zero_for_equal_strategies():
    idx = pd.bdate_range("2020-01-01", periods=600)
    rng = np.random.default_rng(2)
    common = rng.normal(0.0004, 0.01, 600)
    a = pd.Series(100 * np.cumprod(1 + common + rng.normal(0, 0.002, 600)), index=idx)
    b = pd.Series(100 * np.cumprod(1 + common + rng.normal(0, 0.002, 600)), index=idx)
    gap = B.sharpe_gap(a, b, pd.Series(0.0, index=idx), n=300)
    assert gap["low"] < 0 < gap["high"]
    assert gap["low"] < gap["gap"] < gap["high"]
