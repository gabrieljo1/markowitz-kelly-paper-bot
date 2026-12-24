"""Prices from Yahoo Finance, for the live bot and the backtest."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from paperbot.config import ROOT


def _download(tickers: list[str], **kwargs) -> pd.DataFrame:
    raw = yf.download(tickers, progress=False, group_by="column", **kwargs)
    if raw is None or raw.empty:
        raise RuntimeError(f"Yahoo returned no data for {', '.join(tickers)}")
    return raw


class YahooMarket:
    """The latest prices the live bot needs."""

    def __init__(self, config: dict):
        self.tickers = config["universe"]["tickers"]
        self.daily_days = config["data"]["daily_lookback_days"]
        self.hourly_days = config["overlay"]["lookback_days"]

    def _closes(self, days: int, interval: str) -> pd.DataFrame:
        raw = _download(self.tickers, period=f"{days}d", interval=interval, auto_adjust=True)
        closes = raw["Close"].reindex(columns=self.tickers).ffill().dropna()
        if closes.empty:
            raise RuntimeError(f"Yahoo has no complete {interval} prices")
        return closes

    def daily_closes(self) -> pd.DataFrame:
        """Daily closes. During the session the last row is today's price so far."""
        return self._closes(self.daily_days, "1d")

    def hourly_closes(self) -> pd.DataFrame:
        return self._closes(self.hourly_days, "1h")

    def latest_prices(self) -> dict[str, float]:
        return self._closes(1, "1m").iloc[-1].to_dict()


def load_history(tickers: list[str], start: str) -> dict[str, pd.DataFrame]:
    """Daily and hourly history for the backtest, up to yesterday, adjusted for dividends.

    Saved in ``.cache`` for the day. Yahoo serves about 730 sessions of hourly bars and does not
    adjust them for dividends, so each day's hourly prices are scaled by that day's daily factor.
    """
    today = datetime.now(ZoneInfo("America/New_York")).date()
    folder = ROOT / ".cache"
    names = ("daily_open", "daily_close", "hourly_open", "hourly_close", "bill_yield")
    paths = {n: Path(folder / f"{today}_{n}.parquet") for n in names}
    if all(p.exists() for p in paths.values()):
        return {n: pd.read_parquet(p) for n, p in paths.items()}

    daily = _download(tickers, start=start, end=str(today), auto_adjust=False)
    daily = daily.dropna()
    factor = daily["Adj Close"] / daily["Close"]
    hourly = _download(tickers, period="730d", interval="1h", auto_adjust=False)
    hourly.index = hourly.index.tz_convert("America/New_York").tz_localize(None)
    hourly = hourly[["Open", "Close"]].dropna()
    hourly = hourly[hourly.index.normalize().isin(daily.index)]
    scale = factor.reindex(hourly.index.normalize()).to_numpy()
    bills = _download(["^IRX"], start=start, end=str(today), auto_adjust=False)["Close"]

    order = factor.columns
    frames = {
        "daily_open": daily["Open"][order] * factor,
        "daily_close": daily["Adj Close"][order],
        "hourly_open": hourly["Open"][order] * scale,
        "hourly_close": hourly["Close"][order] * scale,
        "bill_yield": bills.dropna(),
    }
    folder.mkdir(exist_ok=True)
    for name, frame in frames.items():
        frame.to_parquet(paths[name])
    return frames
