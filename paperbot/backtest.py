"""Replay the bot's own decisions over history, against an equal-weight portfolio.

    python -m paperbot.backtest

At each bar the decision uses only prices from completed bars, and trades fill at the bar's open.
The barriers are checked at the bar's close, so moves that cross a barrier and come back within
the hour are missed. Two periods are run:

- hourly bars (about three years, all Yahoo serves): baseline and kelly, as the live bot runs.
  The overlay resamples at random, so kelly is repeated with several seeds. It is also run without
  its breakers, to separate the effect of the sizing from the effect of the barriers;
- daily bars from 2005: the baseline only, because the overlay is built on hourly returns.
"""

from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from paperbot.account import PaperAccount
from paperbot.config import ROOT, load_config
from paperbot.optimiser import PortfolioOptimiser
from paperbot.overlay import KellyOverlay, block_bootstrap
from paperbot.risk import RiskManager

DAYS = 252
STRATEGIES = ("equal", "baseline", "kelly", "kelly_no_breaker")
EXTRA_SEEDS = (1, 2, 3, 4)  # kelly itself uses seed 0


@dataclass(frozen=True)
class Bars:
    open: pd.DataFrame
    close: pd.DataFrame


@dataclass(frozen=True)
class Replay:
    equity: pd.Series  # marked at each bar's open, before trading
    costs: float
    turnover: float  # value traded each year, as a multiple of the average account
    invested: float  # average share of the account in the market
    blocked: int  # bars where the risk limits stopped a rebalance
    breaker_hits: int


def replay(
    bars: Bars, daily: pd.DataFrame, rates: pd.Series, config: dict, strategy: str
) -> Replay:
    """Run one strategy. ``daily`` holds closes and ``rates`` the daily return on cash."""
    tickers = list(bars.open.columns)
    optimiser, risk, overlay = PortfolioOptimiser(config), RiskManager(config), KellyOverlay(config)
    days = bars.open.index.normalize()
    past_days = daily.index.searchsorted(days)  # completed daily closes before each bar's day
    intraday = days.has_duplicates
    lookback = overlay.lookback_days * overlay.bars_per_day if intraday else 0
    enough = (past_days > optimiser.window) & (np.arange(len(days)) >= lookback)
    start = int(np.argmax(enough))
    if not enough[start]:
        raise ValueError("not enough history to start")

    cash_rate = rates.reindex(daily.index, method="ffill").fillna(0.0).to_numpy()
    opens, closes = bars.open.to_numpy(), bars.close.to_numpy()
    account = PaperAccount(config["execution"]["initial_capital"], config["execution"]["cost_bps"])
    equal = dict.fromkeys(tickers, 1.0 / len(tickers))
    peak, breaker, blocked, hits = 0.0, None, 0, 0
    equity, invested = [], []

    for i in range(start, len(days)):
        new_day = days[i] != days[i - 1]
        if i > start and new_day:
            account.cash *= 1.0 + cash_rate[past_days[i] - 1]
        prices = dict(zip(tickers, opens[i], strict=True))
        value = account.value(prices)
        equity.append(value)
        peak = max(peak, value)

        if strategy == "equal":
            account.rebalance(equal, prices)
        else:
            history = daily.iloc[past_days[i] - optimiser.window - 1 : past_days[i]]
            if not new_day:  # today's price so far, as the live bot sees it
                history = pd.concat([history, bars.close.iloc[[i - 1]]])
            returns = history.pct_change().iloc[1:]
            target = optimiser.optimise(returns)["weights"]
            if strategy.startswith("kelly"):
                sized = overlay.compute(bars.close.iloc[max(0, i - lookback) : i], target)
                target = {t: w * sized.f_star for t, w in target.items()}
            if risk.check([peak, value], np.array([target[t] for t in tickers]), returns):
                account.rebalance(target, prices)
                if strategy == "kelly":
                    breaker = (account.value(prices), sized.a_star, sized.b_star)
            else:
                blocked += 1
        invested.append(1.0 - account.cash / account.value(prices))

        if breaker:
            at_close = dict(zip(tickers, closes[i], strict=True))
            move = math.log(account.value(at_close) / breaker[0])
            if not -breaker[1] < move < breaker[2]:
                account.rebalance({}, at_close)
                breaker = None
                hits += 1

    series = pd.Series(equity, index=bars.open.index[start:])
    years = len(days[start:].unique()) / DAYS
    return Replay(
        equity=series,
        costs=account.costs,
        turnover=account.traded / series.mean() / years,
        invested=float(np.mean(invested)),
        blocked=blocked,
        breaker_hits=hits,
    )


def daily_returns(equity: pd.Series, rates: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(return, return above cash) from one point a day."""
    points = equity.groupby(equity.index.normalize()).last()
    returns = points.pct_change().dropna()
    return returns, returns - rates.reindex(returns.index, method="ffill").fillna(0.0)


def stats(equity: pd.Series, rates: pd.Series) -> dict:
    returns, excess = daily_returns(equity, rates)
    growth = (1.0 + returns).cumprod()
    peaks = growth.cummax().clip(lower=1.0)
    return {
        "annual_return": float(growth.iloc[-1] ** (DAYS / len(growth)) - 1.0),
        "volatility": float(returns.std() * DAYS**0.5),
        "sharpe": float(excess.mean() / returns.std() * DAYS**0.5),
        "max_drawdown": float((growth / peaks - 1.0).min()),
    }


def sharpe_gap(
    a: pd.Series, b: pd.Series, rates: pd.Series, n: int = 5000, block: int = 21, seed: int = 0
) -> dict:
    """Sharpe ratio of ``a`` minus ``b`` with a 95% interval, resampling both together."""
    pair = np.column_stack([daily_returns(x, rates)[1].to_numpy() for x in (a, b)])

    def gap(sample: np.ndarray) -> np.ndarray:
        ratio = sample.mean(axis=-2) / sample.std(axis=-2, ddof=1) * DAYS**0.5
        return ratio[..., 0] - ratio[..., 1]

    order = np.arange(len(pair), dtype=float)
    picks = block_bootstrap(order, n, block, np.random.default_rng(seed)).astype(int)
    gaps = np.concatenate([gap(pair[chunk]) for chunk in np.array_split(picks, 20)])
    low, high = np.percentile(gaps, [2.5, 97.5])
    return {"gap": float(gap(pair)), "low": float(low), "high": float(high)}


def _job(args: tuple) -> Replay:
    return replay(*args)


def run_all(config: dict) -> tuple[dict, dict[str, dict[str, pd.Series]]]:
    """Both periods, every strategy. Returns the numbers and the equity curves."""
    from paperbot.data import load_history

    tickers = config["universe"]["tickers"]

    def seeded(seed: int) -> dict:
        return {**config, "overlay": {**config["overlay"], "seed": seed}}

    h = load_history([*tickers, "SPY"], start="2004-11-18")
    rates = h["bill_yield"].iloc[:, 0] / 100 / DAYS
    daily = h["daily_close"][tickers]
    hourly = Bars(h["hourly_open"][tickers], h["hourly_close"][tickers])
    long = Bars(h["daily_open"][tickers], daily)
    runs = {("hourly", s): (hourly, daily, rates, seeded(0), s) for s in STRATEGIES}
    runs |= {("seeds", n): (hourly, daily, rates, seeded(n), "kelly") for n in EXTRA_SEEDS}
    runs |= {("daily", s): (long, daily, rates, seeded(0), s) for s in ("equal", "baseline")}
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as pool:
        done = dict(zip(runs, pool.map(_job, runs.values()), strict=True))

    report: dict = {"tickers": tickers, "cost_bps": config["execution"]["cost_bps"]}
    curves: dict[str, dict[str, pd.Series]] = {}
    for period in ("hourly", "daily"):
        group = {s: r for (p, s), r in done.items() if p == period}
        first = next(iter(group.values())).equity
        section: dict = {
            "start": str(first.index[0].date()),
            "end": str(first.index[-1].date()),
            "bars": len(first),
            "strategies": {},
        }
        for name, r in group.items():
            extra = {k: getattr(r, k) for k in ("turnover", "invested", "blocked", "breaker_hits")}
            section["strategies"][name] = stats(r.equity, rates) | extra
        spy = h["daily_open"]["SPY"].loc[first.index[0].normalize() : first.index[-1]]
        section["strategies"]["SPY"] = stats(spy, rates)
        equal, base = group["equal"].equity, group["baseline"].equity
        section["baseline_vs_equal"] = sharpe_gap(base, equal, rates)
        if "kelly" in group:
            kelly = group["kelly"].equity
            section["kelly_vs_baseline"] = sharpe_gap(kelly, base, rates)
            section["kelly_vs_equal"] = sharpe_gap(kelly, equal, rates)
            seeds = [kelly, *(done["seeds", n].equity for n in EXTRA_SEEDS)]
            section["kelly_sharpe_by_seed"] = [stats(e, rates)["sharpe"] for e in seeds]
        report[period] = section
        curves[period] = {name: r.equity for name, r in group.items()}
    return report, curves


def main() -> None:
    report, curves = run_all(load_config())
    out = ROOT / "results" / "backtest.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for period in ("hourly", "daily"):
        s = report[period]
        print(f"\n{period} bars, {s['start']} to {s['end']}")
        print(f"  {'':<16} {'a year':>7} {'vol':>6} {'Sharpe':>7} {'worst':>7}")
        for name, x in s["strategies"].items():
            print(
                f"  {name:<16} {x['annual_return']:>7.1%} {x['volatility']:>6.1%} "
                f"{x['sharpe']:>7.2f} {x['max_drawdown']:>7.1%}"
            )
        for key in ("baseline_vs_equal", "kelly_vs_baseline", "kelly_vs_equal"):
            if key in s:
                g = s[key]
                print(f"  {key}: {g['gap']:+.2f} Sharpe, 95% {g['low']:+.2f} to {g['high']:+.2f}")
    seeds = ", ".join(f"{x:.2f}" for x in report["hourly"]["kelly_sharpe_by_seed"])
    print(f"\nkelly Sharpe with five random seeds: {seeds}")
    try:
        from paperbot.plot import save_chart
    except ImportError:
        print("\nInstall the dev dependencies to redraw docs/backtest.png.")
    else:
        save_chart(curves, ROOT / "docs" / "backtest.png")


if __name__ == "__main__":
    main()
