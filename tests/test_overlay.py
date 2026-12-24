"""Tests for the uncertainty-aware Kelly overlay.

Covers the limiting cases (theta -> 0 for the barrier probability,
nu -> 0 for the expected exit time), the closed-form Kelly fraction
against its first-order condition, the block bootstrap's preservation
of autocorrelation (vs i.i.d. resampling), the G_adj grid search, and
a Monte-Carlo cross-check of the barrier formulas.
"""

import numpy as np
import pandas as pd
import pytest

import paperbot.overlay as ko


# ----------------------------------------------------- theta -> 0 limit
class TestBarrierProbLimits:
    def test_theta_zero_exact_limit(self):
        a, b = 0.01, 0.02
        assert ko.barrier_prob(0.0, a, b) == pytest.approx(a / (a + b))

    def test_theta_tiny_uses_limit(self):
        a, b = 0.015, 0.005
        for theta in (1e-12, -1e-12, 1e-9, -1e-9):
            assert ko.barrier_prob(theta, a, b) == pytest.approx(a / (a + b), rel=1e-9)

    def test_continuity_across_switch(self):
        # Just above the switch threshold the exact formula must agree
        # with the analytic limit to first order.
        a, b = 0.01, 0.01
        theta = 2 * ko._LIMIT_EPS / (a + b)  # exact branch, near zero
        p_exact = float(ko.barrier_prob(theta, a, b))
        assert p_exact == pytest.approx(a / (a + b), rel=1e-4)

    def test_known_value_moderate_theta(self):
        # Direct evaluation with plain exp (safe at this scale).
        theta, a, b = 50.0, 0.01, 0.02
        expected = (np.exp(theta * a) - 1) / (np.exp(theta * a) - np.exp(-theta * b))
        assert ko.barrier_prob(theta, a, b) == pytest.approx(expected)

    def test_monotone_in_theta_and_bounded(self):
        a, b = 0.01, 0.02
        thetas = np.linspace(-300, 300, 121)
        p = ko.barrier_prob(thetas, a, b)
        assert np.all(p > 0) and np.all(p < 1)
        assert np.all(np.diff(p) >= 0)  # more drift -> more likely +b

    def test_extreme_theta_no_overflow(self):
        a, b = 0.05, 0.05
        assert ko.barrier_prob(1e6, a, b) == pytest.approx(1.0, abs=1e-12)
        assert ko.barrier_prob(-1e6, a, b) == pytest.approx(0.0, abs=1e-12)


# -------------------------------------------------------- nu -> 0 limit
class TestExpectedTauLimits:
    def test_nu_zero_exact_limit(self):
        # mu = sigma^2 / 2  <=>  nu = 0  =>  E[tau] = a*b / sigma^2.
        sigma2 = 4e-6
        a, b = 0.01, 0.02
        tau = ko.expected_tau(sigma2 / 2, sigma2, a, b)
        assert tau == pytest.approx(a * b / sigma2)

    def test_continuity_across_switch(self):
        sigma2 = 4e-6
        a, b = 0.01, 0.01
        # nu just above the switchover: exact and limit must agree.
        theta = 2 * ko._LIMIT_EPS / (a + b)
        nu = theta * sigma2 / 2
        tau_exact = float(ko.expected_tau(nu + sigma2 / 2, sigma2, a, b))
        assert tau_exact == pytest.approx(a * b / sigma2, rel=1e-3)

    def test_wald_identity_drifted(self):
        # By construction E[tau] = (b*p - (1-p)*a) / nu away from nu=0.
        mu, sigma2, a, b = 2e-4, 4e-6, 0.004, 0.004
        nu = mu - sigma2 / 2
        p = float(ko.barrier_prob(2 * nu / sigma2, a, b))
        tau = float(ko.expected_tau(mu, sigma2, a, b))
        assert tau == pytest.approx((b * p - (1 - p) * a) / nu)
        assert tau > 0

    def test_positive_for_either_drift_sign(self):
        sigma2, a, b = 4e-6, 0.01, 0.02
        for mu in (5e-4, -5e-4, 0.0, sigma2 / 2):
            assert float(ko.expected_tau(mu, sigma2, a, b)) > 0


# ----------------------------------------------- Monte-Carlo cross-check
class TestBarrierFormulasMonteCarlo:
    def test_p_and_tau_match_simulation(self):
        # Simulate drifted BM in fine steps; measure first-passage stats.
        mu, sigma = 2e-4, 2e-3  # per bar
        a, b = 0.004, 0.004
        dt, n_paths, n_steps = 0.01, 1500, 3000
        rng = np.random.default_rng(123)

        nu = mu - sigma**2 / 2
        inc = nu * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
        paths = np.cumsum(inc, axis=1)
        hit_up = paths >= b
        hit_dn = paths <= -a
        exited = hit_up | hit_dn
        assert exited.any(axis=1).all(), "increase n_steps"
        first = exited.argmax(axis=1)
        rows = np.arange(n_paths)
        p_hat = hit_up[rows, first].mean()
        tau_hat = (first + 1).mean() * dt  # in bars

        theta = 2 * nu / sigma**2
        p = float(ko.barrier_prob(theta, a, b))
        tau = float(ko.expected_tau(mu, sigma**2, a, b))
        assert p_hat == pytest.approx(p, abs=0.05)
        assert tau_hat == pytest.approx(tau, rel=0.10)


# ------------------------------------------------------- Kelly fraction
class TestKellyFraction:
    def test_satisfies_first_order_condition(self):
        p, a, b = 0.6, 0.02, 0.03
        f = float(ko.kelly_fraction(p, a, b))
        U = np.exp(b) - 1
        L = 1 - np.exp(-a)
        lhs = p * U / (1 + f * U)
        rhs = (1 - p) * L / (1 - f * L)
        assert lhs == pytest.approx(rhs)

    def test_maximises_log_growth(self):
        p, a, b = 0.55, 0.01, 0.015
        f = float(ko.kelly_fraction(p, a, b))
        g_star = float(ko.log_growth(f, p, a, b))
        for delta in (-1e-3, 1e-3):
            assert g_star >= float(ko.log_growth(f + delta, p, a, b))

    def test_negative_edge_gives_negative_fraction(self):
        # Fair barriers, low win prob -> f* < 0 (clamped to 0 upstream).
        assert float(ko.kelly_fraction(0.2, 0.01, 0.01)) < 0

    def test_sure_win_caps_below_one_over_L(self):
        a, b = 0.02, 0.02
        L = 1 - np.exp(-a)
        assert float(ko.kelly_fraction(1.0, a, b)) == pytest.approx(1 / L)


# ------------------------------------------------------ block bootstrap
def _lag1_autocorr(x: np.ndarray) -> float:
    x = x - x.mean()
    return float((x[:-1] * x[1:]).sum() / (x * x).sum())


class TestBlockBootstrap:
    def test_shape_and_membership(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=101)
        out = ko.block_bootstrap(x, 7, 10, rng)
        assert out.shape == (7, 101)
        assert np.isin(out, x).all()  # circular blocks of real samples

    def test_preserves_autocorrelation_vs_iid(self):
        # AR(1) with phi=0.8: block resampling must keep most of the
        # lag-1 autocorrelation; i.i.d. resampling destroys it.
        rng = np.random.default_rng(42)
        phi, t = 0.8, 500
        x = np.zeros(t)
        eps = rng.standard_normal(t)
        for i in range(1, t):
            x[i] = phi * x[i - 1] + eps[i]
        rho_orig = _lag1_autocorr(x)
        assert rho_orig > 0.7

        block = ko.block_bootstrap(x, 200, 50, np.random.default_rng(1))
        iid = ko.block_bootstrap(x, 200, 1, np.random.default_rng(2))
        rho_block = np.mean([_lag1_autocorr(s) for s in block])
        rho_iid = np.mean([_lag1_autocorr(s) for s in iid])

        assert rho_block > 0.6  # most structure kept
        assert abs(rho_iid) < 0.15  # structure destroyed
        assert rho_block > rho_iid + 0.4  # clear separation

    def test_block_len_clamped_to_series(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=20)
        out = ko.block_bootstrap(x, 5, 1000, rng)  # block longer than series
        assert out.shape == (5, 20)


# ------------------------------------------------------ G_adj grid search
class TestGridSearch:
    def _recompute_g_adj(self, x, a, b, n_boot, block_len, f_cap, seed):
        """Per-pair bootstrap stats from the same seeded sample matrix."""
        samples = ko.block_bootstrap(x, n_boot, block_len, np.random.default_rng(seed))
        mu, s2, theta = ko.drift_inputs(samples)
        p = ko.barrier_prob(theta, a, b)
        tau = ko.expected_tau(mu, s2, a, b, p)
        f = np.clip(ko.kelly_fraction(p, a, b), 0.0, f_cap)
        G = ko.log_growth(f, p, a, b) / tau
        return float(G.mean()), float(G.std(ddof=1)), float(f.mean())

    def test_picks_argmax_of_g_adj(self):
        rng = np.random.default_rng(11)
        x = rng.normal(3e-4, 2e-3, size=400)
        grid_a, grid_b = [0.005, 0.01, 0.02], [0.005, 0.01, 0.02, 0.03]
        lam, n_boot, block_len, seed = 1.0, 300, 35, 99

        res = ko.optimise_overlay(
            x, grid_a, grid_b, n_boot, block_len, lam, 1.0, np.random.default_rng(seed)
        )

        stats = {
            (a, b): self._recompute_g_adj(x, a, b, n_boot, block_len, 1.0, seed)
            for a in grid_a
            for b in grid_b
        }
        g_adj = {ab: m - lam * s for ab, (m, s, _) in stats.items()}
        best_ab = max(g_adj, key=g_adj.get)

        assert (res.a_star, res.b_star) == best_ab
        assert res.G_adj == pytest.approx(g_adj[best_ab])
        assert res.G_adj == pytest.approx(res.mean_G - lam * res.std_G)
        m, s, f_mean = stats[best_ab]
        assert res.mean_G == pytest.approx(m)
        assert res.std_G == pytest.approx(s)
        assert res.f_star == pytest.approx(min(f_mean, 1.0))

    def test_lambda_penalises_dispersion(self):
        rng = np.random.default_rng(5)
        x = rng.normal(3e-4, 2e-3, size=400)
        kw = dict(
            grid_a=[0.005, 0.02], grid_b=[0.005, 0.02], n_bootstrap=300, block_len=35, f_cap=1.0
        )
        r0 = ko.optimise_overlay(x, lam=0.0, rng=np.random.default_rng(7), **kw)
        r2 = ko.optimise_overlay(x, lam=2.0, rng=np.random.default_rng(7), **kw)
        # Same bootstrap draw, so the risk-adjusted objective can only fall.
        assert r2.G_adj <= r0.G_adj

    def test_negative_drift_goes_to_cash(self):
        rng = np.random.default_rng(8)
        x = rng.normal(-5e-4, 2e-3, size=400)
        res = ko.optimise_overlay(x, [0.01], [0.01], 300, 35, 1.0, 1.0, np.random.default_rng(9))
        assert res.f_star == pytest.approx(0.0, abs=1e-6)
        assert res.mean_G == pytest.approx(0.0, abs=1e-12)

    def test_f_star_respects_cap(self):
        # Strong, low-vol drift would want heavy leverage; cap binds.
        rng = np.random.default_rng(10)
        x = rng.normal(2e-3, 5e-4, size=400)
        res = ko.optimise_overlay(x, [0.005], [0.02], 200, 35, 0.0, 1.0, np.random.default_rng(12))
        assert res.f_star <= 1.0
        res_hi = ko.optimise_overlay(
            x, [0.005], [0.02], 200, 35, 0.0, 3.0, np.random.default_rng(12)
        )
        assert res_hi.f_star > 1.0  # cap was the binding constraint


# -------------------------------------------------- portfolio log-returns
class TestPortfolioLogReturns:
    def test_weighted_combination(self):
        closes = pd.DataFrame(
            {
                "AAA": [100.0, 101.0, 100.0],
                "BBB": [50.0, 50.0, 51.0],
            }
        )
        w = {"AAA": 0.6, "BBB": 0.4}
        out = ko.portfolio_log_returns(closes, w)
        r1 = 0.6 * (101 / 100 - 1) + 0.4 * 0.0
        r2 = 0.6 * (100 / 101 - 1) + 0.4 * (51 / 50 - 1)
        assert out == pytest.approx(np.log1p([r1, r2]))

    def test_missing_tickers_rejected(self):
        closes = pd.DataFrame({"AAA": [1.0, 2.0]})
        with pytest.raises(ValueError):
            ko.portfolio_log_returns(closes, {"ZZZ": 1.0})


# -------------------------------------------------- inputs from log-returns
class TestDriftInputs:
    def test_log_return_mean_is_the_log_price_drift(self):
        # The data are log-returns, so their mean already is nu. Subtracting
        # sigma^2/2 from it again would understate the drift.
        samples = np.random.default_rng(4).normal(2e-4, 5e-3, size=(20, 400))
        mu, s2, theta = ko.drift_inputs(samples)
        nu = samples.mean(axis=1)
        assert mu - s2 / 2 == pytest.approx(nu)
        assert theta == pytest.approx(2 * nu / s2)


class TestWhatTheOverlayReallyDoes:
    """Under a cap of 1, the barrier search has almost nothing to decide."""

    def test_capped_growth_is_the_same_for_every_barrier_pair(self):
        mu, s2 = 1.9e-4, 3.3e-3**2
        nu = mu - s2 / 2
        for a in (0.005, 0.01, 0.03):
            for b in (0.005, 0.02, 0.04):
                p = ko.barrier_prob(2 * nu / s2, a, b)
                assert ko.kelly_fraction(p, a, b) > 10  # so the cap binds
                growth = ko.log_growth(1.0, p, a, b) / ko.expected_tau(mu, s2, a, b, p)
                assert growth == pytest.approx(nu)

    def test_f_star_is_close_to_the_share_of_samples_with_positive_drift(self):
        x = np.random.default_rng(6).normal(1e-4, 3e-3, size=420)
        rng = np.random.default_rng
        res = ko.optimise_overlay(x, [0.005], [0.005], 1000, 35, 1.0, 1.0, rng(1))
        samples = ko.block_bootstrap(x, 1000, 35, rng(1))
        assert res.f_star == pytest.approx((samples.mean(axis=1) > 0).mean(), abs=0.03)
