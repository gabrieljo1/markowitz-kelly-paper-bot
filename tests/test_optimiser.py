"""Unit tests for the optimiser: Ledoit-Wolf shrinkage and max-Sharpe solve."""

import numpy as np
import pandas as pd
import pytest

from paperbot.optimiser import PortfolioOptimiser, ledoit_wolf_cov

TICKERS = ["AAPL", "MSFT", "JPM", "GLD", "TLT"]


@pytest.fixture
def config():
    return {
        "optimiser": {
            "return_window": 60,
            "max_weight": 0.30,
            "min_weight": 0.0,
            "risk_free_rate": 0.04,
            "trading_days_per_year": 252,
        }
    }


@pytest.fixture
def returns():
    """Synthetic 80-day daily returns with distinct means and correlations."""
    rng = np.random.default_rng(42)
    n = 80
    means = np.array([0.0010, 0.0008, 0.0006, 0.0002, -0.0001])
    cov = np.diag([0.02, 0.018, 0.015, 0.008, 0.006]) ** 2
    data = rng.multivariate_normal(means, cov, size=n)
    return pd.DataFrame(data, columns=TICKERS)


# ---------------------------------------------------------------- Ledoit-Wolf
class TestLedoitWolf:
    def test_output_shape_and_symmetry(self, returns):
        cov, shrinkage = ledoit_wolf_cov(returns.to_numpy())
        assert cov.shape == (5, 5)
        assert np.allclose(cov, cov.T)

    def test_shrinkage_in_unit_interval(self, returns):
        _, shrinkage = ledoit_wolf_cov(returns.to_numpy())
        assert 0.0 <= shrinkage <= 1.0

    def test_positive_definite(self, returns):
        cov, _ = ledoit_wolf_cov(returns.to_numpy())
        eigvals = np.linalg.eigvalsh(cov)
        assert np.all(eigvals > 0)

    def test_shrinks_toward_identity_target(self, returns):
        """Shrunk off-diagonals must not exceed sample off-diagonals."""
        X = returns.to_numpy()
        Xc = X - X.mean(axis=0)
        sample = Xc.T @ Xc / len(X)
        shrunk, shrinkage = ledoit_wolf_cov(X)
        off = ~np.eye(5, dtype=bool)
        assert np.allclose(shrunk[off], (1 - shrinkage) * sample[off])

    def test_few_observations_high_shrinkage(self):
        """With very few observations, shrinkage should be substantial."""
        rng = np.random.default_rng(0)
        X = rng.normal(0, 0.01, size=(8, 5))
        _, shrinkage = ledoit_wolf_cov(X)
        assert shrinkage > 0.1


# ----------------------------------------------------------------- Optimiser
class TestOptimiser:
    def test_weights_sum_to_one(self, config, returns):
        result = PortfolioOptimiser(config).optimise(returns)
        assert sum(result["weights"].values()) == pytest.approx(1.0, abs=1e-6)

    def test_long_only(self, config, returns):
        result = PortfolioOptimiser(config).optimise(returns)
        assert all(w >= -1e-9 for w in result["weights"].values())

    def test_max_weight_respected(self, config, returns):
        result = PortfolioOptimiser(config).optimise(returns)
        assert all(w <= 0.30 + 1e-6 for w in result["weights"].values())

    def test_uses_trailing_window_only(self, config, returns):
        """Prepending garbage rows outside the 60-day window must not
        change the result."""
        opt = PortfolioOptimiser(config)
        base = opt.optimise(returns)
        garbage = pd.DataFrame(np.full((20, 5), 0.5), columns=TICKERS)
        padded = pd.concat([garbage, returns], ignore_index=True)
        same = opt.optimise(padded)
        for t in TICKERS:
            assert base["weights"][t] == pytest.approx(same["weights"][t], abs=1e-4)

    def test_insufficient_history_raises(self, config, returns):
        with pytest.raises(ValueError, match="at least 60"):
            PortfolioOptimiser(config).optimise(returns.iloc[:30])

    def test_infeasible_cap_raises(self, config, returns):
        config["optimiser"]["max_weight"] = 0.10  # 5 * 0.10 < 1
        with pytest.raises(ValueError, match="infeasible"):
            PortfolioOptimiser(config).optimise(returns)

    def test_prefers_high_sharpe_asset(self, config):
        """One asset with clearly superior risk-adjusted returns should hit
        the 30% cap."""
        rng = np.random.default_rng(7)
        n = 70
        data = rng.normal(0.0, 0.01, size=(n, 5))
        data[:, 0] = rng.normal(0.004, 0.005, size=n)  # star asset
        rets = pd.DataFrame(data, columns=TICKERS)
        result = PortfolioOptimiser(config).optimise(rets)
        assert result["weights"]["AAPL"] == pytest.approx(0.30, abs=1e-3)

    def test_reported_sharpe_matches_weights(self, config, returns):
        opt = PortfolioOptimiser(config)
        result = opt.optimise(returns)
        mu, cov = opt.estimate(returns)
        w = np.array([result["weights"][t] for t in TICKERS])
        assert result["sharpe"] == pytest.approx(opt.sharpe(w, mu, cov), rel=1e-6)
