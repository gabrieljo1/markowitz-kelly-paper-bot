"""Uncertainty-aware Kelly overlay (portfolio level).

The Markowitz engine keeps producing relative target weights w_i each
hour — that logic is untouched. This module decides, once per hour, how
much of the account to deploy (f*) and where the portfolio-level
barriers sit (a*, b*):

1. Reconstruct the portfolio's hourly log-returns over the trailing
   lookback window using the Markowitz-weighted combination of asset
   returns (portfolio as a whole, not individual assets).
2. Circular block bootstrap (B samples, blocks of ~5 trading days of
   hourly bars) the series to get a distribution over
   (mu_b, sigma_b, theta_b), theta = (2*mu - sigma^2) / sigma^2.
3. For each candidate barrier pair (a, b) — a = stop-loss distance,
   b = take-profit distance, both in log-return terms — compute per
   bootstrap sample:
     p_b      = P(hit +b before -a)   [-> a/(a+b) as theta -> 0]
     E[tau]_b = (b*p - (1-p)*a) / nu  [-> a*b/sigma^2 as nu -> 0]
     f*_b     = Kelly fraction for the (e^b - 1) / (1 - e^-a) bet,
                clamped to [0, f_cap] (long-only, no leverage)
     G_b      = g(f*_b) / E[tau]_b    (log-growth per hourly bar)
4. Choose the (a, b) maximising G_adj = mean(G_b) - lambda * std(G_b);
   f* is the mean of the per-sample clamped Kelly fractions there.

f* multiplies the Markowitz weights (capped — paper trading, never
above fully invested); (a*, b*) act as portfolio circuit breakers in
the scheduler. Paper trading only — no real money.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Below this |theta|*(a+b) the exact barrier formulas lose precision to
# cancellation; switch to their analytic limits (see tests for continuity).
_LIMIT_EPS = 1e-6
# Clip for exponents so exp() cannot overflow (e^500 ~ 7e216, still finite).
_EXP_CLIP = 500.0


# ---------------------------------------------------------------- inputs
def portfolio_log_returns(closes: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    """Hourly log-returns of the weights-combined portfolio.

    Combines simple asset returns with the (current) Markowitz weights,
    then takes log1p — the portfolio is rebalanced to fixed weights every
    bar in this approximation, which matches the hourly rebalance cadence.
    """
    cols = [t for t in weights if t in closes.columns]
    if not cols:
        raise ValueError("No weight tickers present in the close frame")
    w = np.array([weights[t] for t in cols], dtype=float)
    simple = closes[cols].pct_change().dropna().to_numpy()
    port = simple @ w
    if np.any(port <= -1.0):
        raise ValueError("Portfolio simple return <= -100% in input data")
    return np.log1p(port)


# ------------------------------------------------------------- bootstrap
def block_bootstrap(
    series: np.ndarray, n_samples: int, block_len: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Circular block bootstrap: (n_samples, len(series)) resample matrix.

    Whole blocks of consecutive observations are drawn (wrapping at the
    end of the series), preserving autocorrelation up to the block length
    — unlike i.i.d. resampling, which destroys it.
    """
    rng = rng or np.random.default_rng()
    x = np.asarray(series, dtype=float)
    t = len(x)
    if t < 2:
        raise ValueError(f"Need at least 2 observations, got {t}")
    block_len = max(1, min(block_len, t))
    n_blocks = int(np.ceil(t / block_len))
    starts = rng.integers(0, t, size=(n_samples, n_blocks))
    offsets = np.arange(block_len)
    idx = (starts[:, :, None] + offsets[None, None, :]) % t
    return x[idx.reshape(n_samples, -1)[:, :t]]


# --------------------------------------------------------- barrier maths
def barrier_prob(theta: np.ndarray | float, a: float, b: float) -> np.ndarray:
    """P(log-price hits +b before -a) for drifted BM, theta = 2*nu/sigma^2.

    p = (e^{theta*a} - 1) / (e^{theta*a} - e^{-theta*b}),
    with the theta -> 0 limit p = a / (a + b).
    """
    theta = np.asarray(theta, dtype=float)
    small = np.abs(theta) * (a + b) < _LIMIT_EPS
    th = np.where(small, 0.0, theta)
    num = np.expm1(np.clip(th * a, -_EXP_CLIP, _EXP_CLIP))
    den = num - np.expm1(np.clip(-th * b, -_EXP_CLIP, _EXP_CLIP))
    p = np.where(small, a / (a + b), num / np.where(small, 1.0, den))
    return p


def expected_tau(
    mu: np.ndarray | float,
    sigma2: np.ndarray | float,
    a: float,
    b: float,
    p: np.ndarray | float | None = None,
) -> np.ndarray:
    """Expected first-exit time (in bars) from the (-a, +b) corridor.

    E[tau] = (b*p - (1-p)*a) / nu with nu = mu - sigma^2/2 (Wald),
    with the nu -> 0 limit E[tau] = a*b / sigma^2.
    """
    mu = np.asarray(mu, dtype=float)
    sigma2 = np.asarray(sigma2, dtype=float)
    nu = mu - sigma2 / 2.0
    theta = 2.0 * nu / sigma2
    if p is None:
        p = barrier_prob(theta, a, b)
    small = np.abs(theta) * (a + b) < _LIMIT_EPS
    exact = (b * p - (1.0 - p) * a) / np.where(small, 1.0, nu)
    tau = np.where(small, a * b / sigma2, exact)
    # The true exit time is strictly positive; floor guards the switchover
    # region against losing sign to floating-point cancellation.
    return np.maximum(tau, 1e-12)


def kelly_fraction(p: np.ndarray | float, a: float, b: float) -> np.ndarray:
    """Kelly fraction for the two-outcome barrier bet.

    Solves  p*(e^b - 1)/(1 + f*(e^b - 1)) = (1-p)*(1 - e^-a)/(1 - f*(1 - e^-a))
    (the first-order condition g'(f) = 0) in closed form:
        f* = p/L - (1-p)/U,  U = e^b - 1 (win),  L = 1 - e^-a (loss).
    Unclamped — caller decides the admissible range.
    """
    p = np.asarray(p, dtype=float)
    U = np.expm1(b)
    L = -np.expm1(-a)
    return p / L - (1.0 - p) / U


def log_growth(f: np.ndarray | float, p: np.ndarray | float, a: float, b: float) -> np.ndarray:
    """Expected log-growth per barrier exit: g(f) = p*ln(1 + f*(e^b - 1))
    + (1-p)*ln(1 - f*(1 - e^-a)). Requires f < 1/(1 - e^-a)."""
    f = np.asarray(f, dtype=float)
    p = np.asarray(p, dtype=float)
    U = np.expm1(b)
    L = -np.expm1(-a)
    return p * np.log1p(f * U) + (1.0 - p) * np.log1p(-f * L)


# ------------------------------------------------------------ optimiser
@dataclass
class OverlayResult:
    a_star: float  # stop-loss distance (log-return terms)
    b_star: float  # take-profit distance (log-return terms)
    f_star: float  # leverage multiplier on Markowitz weights
    mean_G: float  # mean bootstrap growth rate at (a*, b*)
    std_G: float  # std of bootstrap growth rate at (a*, b*)
    G_adj: float  # mean_G - lambda * std_G
    lam: float  # lambda used
    mu_hat: float  # point estimate, hourly portfolio log-return
    sigma_hat: float  # point estimate, hourly portfolio vol
    n_obs: int  # length of the input return series


def optimise_overlay(
    log_rets: np.ndarray,
    grid_a: list[float],
    grid_b: list[float],
    n_bootstrap: int,
    block_len: int,
    lam: float,
    f_cap: float,
    rng: np.random.Generator | None = None,
) -> OverlayResult:
    """Grid-search (a, b) for max G_adj over the bootstrap distribution."""
    rng = rng or np.random.default_rng()
    x = np.asarray(log_rets, dtype=float)

    samples = block_bootstrap(x, n_bootstrap, block_len, rng)
    mu_b = samples.mean(axis=1)
    sigma2_b = np.maximum(samples.var(axis=1, ddof=1), 1e-12)
    theta_b = (2.0 * mu_b - sigma2_b) / sigma2_b

    best: dict | None = None
    for a in grid_a:
        for b in grid_b:
            p = barrier_prob(theta_b, a, b)
            tau = expected_tau(mu_b, sigma2_b, a, b, p)
            f = np.clip(kelly_fraction(p, a, b), 0.0, f_cap)
            G = log_growth(f, p, a, b) / tau
            g_adj = float(G.mean() - lam * G.std(ddof=1))
            if best is None or g_adj > best["G_adj"]:
                best = {
                    "a_star": float(a),
                    "b_star": float(b),
                    "f_star": float(min(f.mean(), f_cap)),
                    "mean_G": float(G.mean()),
                    "std_G": float(G.std(ddof=1)),
                    "G_adj": g_adj,
                }
    assert best is not None  # grids are validated non-empty by the caller

    return OverlayResult(
        **best,
        lam=lam,
        mu_hat=float(x.mean()),
        sigma_hat=float(x.std(ddof=1)),
        n_obs=len(x),
    )


# ------------------------------------------------------------- manager
_DEFAULTS = {
    "lookback_days": 60,  # calendar days of hourly bars
    "bars_per_day": 7,  # hourly bars in a 6.5h US session
    "n_bootstrap": 1000,
    "block_days": 5,  # trading days per bootstrap block
    "lambda": 1.0,  # risk aversion in G_adj = mean - lambda*std
    "f_cap": 1.0,  # never deploy more than 100% (paper only)
    "grid_a": [0.005, 0.01, 0.015, 0.02, 0.03],  # stop-loss
    "grid_b": [0.005, 0.01, 0.015, 0.02, 0.03, 0.04],  # take-profit
    "monitor_interval_minutes": 5,
    "overlay_log": "overlay_log.json",
    "seed": None,  # set for reproducible bootstraps
}


class KellyOverlay:
    """Config-driven wrapper: compute the hourly overlay and log it."""

    def __init__(self, config: dict):
        cfg = {**_DEFAULTS, **(config.get("overlay") or {})}
        self.lookback_days = int(cfg["lookback_days"])
        self.bars_per_day = int(cfg["bars_per_day"])
        self.n_bootstrap = int(cfg["n_bootstrap"])
        self.block_len = int(cfg["block_days"]) * self.bars_per_day
        self.lam = float(cfg["lambda"])
        self.f_cap = float(cfg["f_cap"])
        self.grid_a = [float(a) for a in cfg["grid_a"]]
        self.grid_b = [float(b) for b in cfg["grid_b"]]
        if not self.grid_a or not self.grid_b:
            raise ValueError("overlay grid_a / grid_b must be non-empty")
        self.monitor_interval_minutes = int(cfg["monitor_interval_minutes"])
        self.log_name = cfg["overlay_log"]
        self.rng = np.random.default_rng(cfg["seed"])

    def compute(self, hourly_closes: pd.DataFrame, weights: dict[str, float]) -> OverlayResult:
        log_rets = portfolio_log_returns(hourly_closes, weights)
        return optimise_overlay(
            log_rets,
            self.grid_a,
            self.grid_b,
            self.n_bootstrap,
            self.block_len,
            self.lam,
            self.f_cap,
            self.rng,
        )


# -------------------------------------------------------------- logging
def _append_json(path: Path | str, entry: dict) -> None:
    path = Path(path)
    log = []
    if path.exists():
        try:
            log = json.loads(path.read_text())
        except json.JSONDecodeError:
            log = []
    log.append(entry)
    path.write_text(json.dumps(log, indent=2))


def append_overlay_entry(
    path: Path | str, timestamp: datetime, result: OverlayResult, weights: dict[str, float]
) -> None:
    """Hourly overlay record, alongside the Markowitz weights it scales."""
    _append_json(
        path,
        {
            "timestamp": timestamp.isoformat(),
            "type": "hourly",
            "f_star": round(result.f_star, 6),
            "a_star": result.a_star,
            "b_star": result.b_star,
            "mean_G": result.mean_G,
            "std_G": result.std_G,
            "G_adj": result.G_adj,
            "lambda": result.lam,
            "mu_hat_hourly": result.mu_hat,
            "sigma_hat_hourly": result.sigma_hat,
            "n_obs": result.n_obs,
            "markowitz_weights": {t: round(w, 6) for t, w in weights.items()},
        },
    )


def append_breaker_event(
    path: Path | str,
    timestamp: datetime,
    cum_log_ret: float,
    a_star: float,
    b_star: float,
    value: float,
    side: str,
) -> None:
    """Circuit-breaker record: portfolio flattened to cash."""
    _append_json(
        path,
        {
            "timestamp": timestamp.isoformat(),
            "type": "circuit_breaker",
            "side": side,  # "take_profit" or "stop_loss"
            "cum_log_return_since_rebalance": round(cum_log_ret, 6),
            "a_star": a_star,
            "b_star": b_star,
            "portfolio_value": round(value, 2),
        },
    )


def load_overlay_log(path: Path | str) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return []
