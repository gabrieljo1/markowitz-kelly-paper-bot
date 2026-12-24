# Markowitz + Kelly paper bot

An hourly paper-trading bot that builds a maximum-Sharpe portfolio, then uses a bootstrap and
barrier-hitting probabilities to decide how much of it to hold. It ran live on paper, and a longer
backtest shows that the clever part made things worse.

> **Paper trading only.** There is no broker connection. Every trade is a line in a local file.

![Growth of $1 after costs: Markowitz against equal weight from 2005, and all three from 2024](docs/backtest.png)

## Results

The fair comparison is an **equal-weight portfolio of the same five assets** (AAPL, MSFT, JPM, GLD,
TLT). They were picked with hindsight, so beating SPY would prove nothing.

**Hourly rebalancing, as the bot runs** (25 April 2024 to 23 December 2026, 0.02% cost per trade):

| | Return a year | Volatility | Sharpe, above cash | Worst fall | Traded a year |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal weight | 17.2% | 13.4% | 0.94 | −13.1% | 5× |
| Markowitz (baseline) | 14.5% | 13.2% | 0.78 | −12.2% | 40× |
| Markowitz + Kelly | 6.5% | 11.0% | 0.25 | −9.9% | 154× |
| Markowitz + Kelly, no breakers | 10.9% | 11.1% | 0.61 | −9.7% | 52× |

**Daily rebalancing, baseline only** (16 February 2005 to 23 December 2026). The overlay needs hourly
prices, and Yahoo keeps only about three years of them.

| | Return a year | Volatility | Sharpe, above cash | Worst fall |
| --- | ---: | ---: | ---: | ---: |
| Equal weight | 16.5% | 15.0% | 0.98 | −31.3% |
| Markowitz (baseline) | 18.1% | 13.8% | 1.14 | −29.7% |

What this shows:

- **The Kelly overlay hurt.** Its Sharpe ratio was 0.52 below the baseline's, with a 95% interval of
  0.21 to 0.91 below. The overlay resamples at random, and five random seeds gave Sharpe ratios from
  0.25 to 0.40. The table shows the first seed, which was the lowest.
- **Most of the damage came from the breakers.** They sold everything 153 times and bought it back
  at the next hour, which cost money without avoiding losses.
- **Markowitz did not reliably beat equal weight.** The gap in Sharpe ratio was +0.17 over 21 years
  (95% interval −0.02 to 0.35) and −0.17 over the hourly period (−0.66 to 0.28).

What it does not show: how this would do on assets chosen without hindsight. All five did well.

To reproduce it, run `uv run python -m paperbot.backtest`. The numbers are saved in
[`results/backtest.json`](results/backtest.json). It uses current prices, so later runs will differ.

### The live run

Both versions ran unattended on a small cloud server in June 2026. The saved
[records](results/live-2026-06/) cover five trading days for the baseline bot (+2.5%) and three for
the Kelly bot (+2.0%, against +2.2% for the baseline account beside it). That shows the software
worked. A few days say nothing about the strategy.

## The problem

Mean-variance optimisation gives the best mix of assets but not how much of your money to put in it.
The Kelly criterion answers that, if you know the odds, and with 60 days of prices you barely do.
This project asks whether being explicit about that uncertainty helps.

## How it works

```mermaid
flowchart LR
    A[Prices] --> B[60-day means and<br/>Ledoit-Wolf covariance]
    B --> C[Maximum-Sharpe weights<br/>long only, 30% cap]
    C --> D{Risk limits}
    C --> E[Kelly overlay<br/>f*, a*, b*]
    E --> D
    D --> F[(Virtual accounts)]
    F --> G[Every 5 minutes: sell all<br/>if a barrier is crossed]
```

**The overlay.** Treat the portfolio's log price as a Brownian motion with drift ν and variance σ² per
hour. Set a stop-loss at −a and a take-profit at +b. With θ = 2ν/σ²:

- the chance of reaching +b first is p = (e^{θa} − 1) / (e^{θa} − e^{−θb});
- the expected time to reach either barrier is E[τ] = (bp − a(1 − p)) / ν;
- the Kelly fraction for that bet is f = p/L − (1 − p)/U, where U = e^b − 1 and L = 1 − e^{−a}.

ν and σ² are uncertain, so a circular block bootstrap of the last 60 days gives 1,000 versions of
them. The overlay picks the barriers with the best average growth rate, less one standard deviation,
and holds the average fraction f\*, limited to between 0 and 1.

**Why the barriers do so little.** Full Kelly is far above 1 for a portfolio like this (about 18 times
the account in the June run), so the limit of 1 nearly always applies. At f = 1 the growth per hour is
(bp − a(1 − p)) / E[τ], which is exactly ν for *every* pair of barriers. The search is then settled by
the few samples below the limit, and it chose the smallest barriers every hour of the live run. In
practice f\* is close to the share of bootstrap samples with positive drift. The tests check both facts.

## Tech stack

Python 3.11+, NumPy, SciPy, pandas, yfinance, pytest, ruff, uv and GitHub Actions. The covariance
shrinkage, bootstrap and barrier formulas are written from scratch.

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync
uv run python -m paperbot --mode kelly --once       # one cycle now, then exit
uv run python -m paperbot --mode kelly              # keep running in market hours
uv run python -m paperbot --mode baseline           # Markowitz only
uv run python -m paperbot --mode kelly --status     # the run so far
uv run python -m paperbot.backtest                  # the backtest above
```

No account or key is needed. Settings are in [`config.yaml`](config.yaml). A run is saved in `state/`
after every cycle, so it can be stopped and restarted.

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

## Limitations

- **The two safety rules can lock the account.** If a breaker sells everything while the account is
  more than 10% below its peak, the drawdown limit then blocks buying back in, and cash cannot climb
  out of a drawdown. In the backtest this lasted 82 trading hours in April 2025, and ended only because
  cash earns interest there. The live bot's cash earns nothing, so it would stay locked. The rule is
  kept as it ran, because changing it after seeing the results would be tuning.
- The drawdown limit also freezes the baseline's weights in long falls: it blocked 10% of the daily
  rebalances since 2005.
- The backtest checks barriers at the end of each hour, but the live bot checks every five minutes.
- The 0.02% cost is an assumption, and the original live runs had no costs at all.
- One day of hourly prices (30 January 2026) is mostly missing at Yahoo.
- The live version double-counted the volatility drag (σ²/2) in the overlay. This is fixed here. The
  effect on the drift in the June run was about 3%.

## Roadmap

- Decide how the drawdown limit should treat an account that is already in cash.
- Repeat the backtest on assets chosen by a rule, to remove the hindsight.

## Credits and licence

Built by Gabriel Singleton with help from AI coding tools. Prices come from Yahoo Finance.
[MIT licence](LICENSE). Nothing here is investment advice.
