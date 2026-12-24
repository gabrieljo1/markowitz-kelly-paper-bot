"""Unit tests for the risk layer: drawdown maths and guard verdicts."""

import numpy as np
import pandas as pd
import pytest

from paperbot.risk import RiskManager, current_drawdown, max_drawdown, portfolio_volatility

TICKERS = ["AAPL", "MSFT", "JPM", "GLD", "TLT"]


@pytest.fixture
def config():
    return {
        "risk": {
            "max_drawdown": 0.10,
            "max_volatility": 0.25,
            "vol_window": 20,
        },
        "optimiser": {"trading_days_per_year": 252},
    }


@pytest.fixture
def calm_returns():
    rng = np.random.default_rng(1)
    data = rng.normal(0.0002, 0.005, size=(60, 5))  # ~8% annualised vol
    return pd.DataFrame(data, columns=TICKERS)


@pytest.fixture
def wild_returns():
    rng = np.random.default_rng(2)
    data = rng.normal(0.0, 0.03, size=(60, 5))  # ~48% annualised vol
    return pd.DataFrame(data, columns=TICKERS)


EQUAL = np.full(5, 0.2)


# ------------------------------------------------------------------ drawdown
class TestDrawdown:
    def test_monotonic_curve_has_zero_drawdown(self):
        assert max_drawdown([100, 110, 120, 130]) == 0.0

    def test_known_drawdown(self):
        # peak 200 -> trough 150 = 25%
        assert max_drawdown([100, 200, 150, 180]) == pytest.approx(0.25)

    def test_max_vs_current(self):
        curve = [100, 200, 150, 190]
        assert max_drawdown(curve) == pytest.approx(0.25)  # at the trough
        assert current_drawdown(curve) == pytest.approx(0.05)  # at the end

    def test_empty_curve(self):
        assert max_drawdown([]) == 0.0
        assert current_drawdown([]) == 0.0

    def test_accepts_series(self):
        s = pd.Series([100.0, 90.0, 95.0])
        assert max_drawdown(s) == pytest.approx(0.10)


# ---------------------------------------------------------------- volatility
class TestVolatility:
    def test_zero_for_constant_returns(self):
        rets = pd.DataFrame(np.full((30, 5), 0.001), columns=TICKERS)
        assert portfolio_volatility(EQUAL, rets, 20) == pytest.approx(0.0)

    def test_annualisation(self):
        """Daily portfolio std of sigma should annualise to sigma*sqrt(252)."""
        rng = np.random.default_rng(3)
        rets = pd.DataFrame(rng.normal(0, 0.01, size=(500, 5)), columns=TICKERS)
        vol = portfolio_volatility(EQUAL, rets, 500)
        daily_std = (rets.to_numpy() @ EQUAL).std(ddof=1)
        assert vol == pytest.approx(daily_std * np.sqrt(252))


# -------------------------------------------------------------------- guards
class TestRiskManager:
    def test_healthy_portfolio_allowed(self, config, calm_returns):
        equity = list(np.linspace(100_000, 105_000, 30))
        verdict = RiskManager(config).check(equity, EQUAL, calm_returns)
        assert verdict.allowed
        assert verdict.reasons == []
        assert bool(verdict) is True

    def test_drawdown_breach_blocks(self, config, calm_returns):
        equity = [100_000, 110_000, 95_000]  # 13.6% below peak
        verdict = RiskManager(config).check(equity, EQUAL, calm_returns)
        assert not verdict.allowed
        assert any("drawdown" in r for r in verdict.reasons)

    def test_recovered_drawdown_allowed(self, config, calm_returns):
        """Guard keys off *current* drawdown — a past dip that recovered
        should not block."""
        equity = [100_000, 110_000, 95_000, 109_000]  # now only 0.9% off peak
        verdict = RiskManager(config).check(equity, EQUAL, calm_returns)
        assert verdict.allowed

    def test_volatility_breach_blocks(self, config, wild_returns):
        equity = list(np.linspace(100_000, 105_000, 30))
        verdict = RiskManager(config).check(equity, EQUAL, wild_returns)
        assert not verdict.allowed
        assert any("vol" in r for r in verdict.reasons)

    def test_both_breaches_reported(self, config, wild_returns):
        equity = [100_000, 110_000, 90_000]
        verdict = RiskManager(config).check(equity, EQUAL, wild_returns)
        assert len(verdict.reasons) == 2
