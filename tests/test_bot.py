"""The live loop, driven by a fake market. No network."""

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from paperbot.bot import Bot, is_market_open
from paperbot.config import load_config

NOW = datetime(2026, 6, 10, 15, 0, tzinfo=UTC)  # a Wednesday, 11:00 in New York


class FakeMarket:
    def __init__(self, tickers, drift=0.0005, vol=0.006):
        rng = np.random.default_rng(3)

        def frame(n, freq, scale):
            r = rng.normal(drift * scale, vol * scale**0.5, size=(n, len(tickers)))
            idx = pd.date_range(end="2026-06-10", periods=n, freq=freq)
            return pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=tickers)

        self.daily = frame(90, "B", 1)
        self.hourly = frame(420, "h", 1 / 7)
        self.latest = self.daily.iloc[-1].to_dict()
        self.fail_hourly = False

    def daily_closes(self):
        return self.daily

    def hourly_closes(self):
        if self.fail_hourly:
            raise RuntimeError("no hourly data")
        return self.hourly

    def latest_prices(self):
        return self.latest

    def move(self, factor):
        self.latest = {t: p * factor for t, p in self.latest.items()}
        self.daily.iloc[-1] *= factor


@pytest.fixture
def config():
    cfg = load_config()
    cfg["overlay"].update(n_bootstrap=100, seed=1)
    return cfg


@pytest.fixture
def market(config):
    return FakeMarket(config["universe"]["tickers"])


def events(bot):
    return [json.loads(line) for line in bot.log_path.read_text(encoding="utf-8").splitlines()]


def test_baseline_mode_runs_one_account_without_the_overlay(config, market, tmp_path):
    market.fail_hourly = True  # baseline must not need hourly data
    bot = Bot(config, "baseline", tmp_path, market)
    bot.cycle(NOW)
    assert list(bot.accounts) == ["baseline"]
    invested = sum(bot.accounts["baseline"].weights(market.latest).values())
    assert invested == pytest.approx(1.0, abs=1e-3)
    assert bot.breaker is None


def test_kelly_mode_scales_the_same_weights_and_keeps_a_baseline(config, market, tmp_path):
    bot = Bot(config, "kelly", tmp_path, market)
    bot.cycle(NOW)
    event = events(bot)[0]
    f = event["overlay"]["f_star"]
    assert 0 < f <= 1
    kelly = bot.accounts["kelly"].weights(market.latest)
    base = bot.accounts["baseline"].weights(market.latest)
    for ticker, weight in event["weights"].items():
        if weight > 0:
            assert kelly[ticker] / base[ticker] == pytest.approx(f, rel=1e-3)
    assert bot.breaker["a"] > 0 and bot.breaker["b"] > 0


def test_a_failed_cycle_changes_nothing(config, market, tmp_path):
    bot = Bot(config, "kelly", tmp_path, market)
    market.fail_hourly = True
    with pytest.raises(RuntimeError):
        bot.cycle(NOW)
    assert bot.accounts["baseline"].positions == {}
    assert not bot.log_path.exists()
    assert bot.due(NOW)


def test_a_blocked_cycle_waits_for_the_next_hour(config, market, tmp_path):
    config["risk"]["max_volatility"] = 1e-6
    bot = Bot(config, "baseline", tmp_path, market)
    bot.cycle(NOW)
    assert bot.accounts["baseline"].positions == {}
    assert "vol" in events(bot)[0]["accounts"]["baseline"]["blocked"][0]
    assert not bot.due(NOW + timedelta(minutes=5))
    assert bot.due(NOW + timedelta(minutes=60))


@pytest.mark.parametrize(("factor", "side"), [(0.9, "stop_loss"), (1.1, "take_profit")])
def test_breaker_flattens_only_the_kelly_account(config, market, tmp_path, factor, side):
    bot = Bot(config, "kelly", tmp_path, market)
    bot.cycle(NOW)
    bot.monitor(NOW + timedelta(minutes=5))
    assert len(events(bot)) == 1  # no move, no action
    market.move(factor)
    bot.monitor(NOW + timedelta(minutes=10))
    bot.monitor(NOW + timedelta(minutes=15))
    assert bot.accounts["kelly"].positions == {}
    assert bot.accounts["baseline"].positions
    assert [e.get("side") for e in events(bot)] == [None, side]


def test_drawdown_guard_remembers_the_peak_across_a_restart(config, market, tmp_path):
    Bot(config, "baseline", tmp_path, market).cycle(NOW)
    market.move(0.85)
    bot = Bot(config, "baseline", tmp_path, market)
    assert bot.accounts["baseline"].positions
    bot.cycle(NOW + timedelta(hours=1))
    blocked = events(bot)[-1]["accounts"]["baseline"]["blocked"]
    assert any("drawdown" in reason for reason in blocked)


def test_a_state_folder_belongs_to_one_mode(config, market, tmp_path):
    Bot(config, "baseline", tmp_path, market).cycle(NOW)
    with pytest.raises(ValueError, match="baseline"):
        Bot(config, "kelly", tmp_path, market)


@pytest.mark.parametrize(
    ("when", "is_open"),
    [
        ("2026-06-10T13:29", False),  # 09:29 in New York
        ("2026-06-10T13:30", True),
        ("2026-06-10T20:00", False),  # 16:00
        ("2026-06-13T15:00", False),  # Saturday
        ("2026-01-07T14:00", False),  # winter time: 09:00
    ],
)
def test_market_hours(config, when, is_open):
    assert is_market_open(datetime.fromisoformat(when + "+00:00"), config) is is_open
