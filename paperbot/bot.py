"""The hourly paper-trading loop. No broker, no real money.

Every hour while the US market is open: fetch prices, find the maximum-Sharpe weights, check the
risk limits, trade the virtual accounts. In ``kelly`` mode a second account holds the same weights
scaled by the overlay's f*, and is moved to cash if it crosses a barrier between cycles. The
untouched baseline always runs beside it for comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from paperbot.account import PaperAccount
from paperbot.config import ROOT, load_config
from paperbot.optimiser import PortfolioOptimiser
from paperbot.overlay import KellyOverlay
from paperbot.risk import RiskManager

MODES = ("baseline", "kelly")


def is_market_open(now: datetime, config: dict) -> bool:
    """Weekday market hours. Exchange holidays are not checked: prices then simply do not move."""
    sched = config["scheduler"]
    local = now.astimezone(ZoneInfo(sched["timezone"]))
    opens, closes = (dtime.fromisoformat(sched[k]) for k in ("market_open", "market_close"))
    return local.weekday() < 5 and opens <= local.time() < closes


class Bot:
    """Accounts, breaker and log for one run. Everything is restored from ``folder``."""

    def __init__(self, config: dict, mode: str, folder: Path, market):
        self.config, self.mode, self.market = config, mode, market
        self.optimiser = PortfolioOptimiser(config)
        self.risk = RiskManager(config)
        self.overlay = KellyOverlay(config)
        self.state_path = Path(folder) / "state.json"
        self.log_path = Path(folder) / "log.jsonl"

        costs, capital = config["execution"]["cost_bps"], config["execution"]["initial_capital"]
        names = ["baseline"] if mode == "baseline" else ["kelly", "baseline"]
        self.accounts = {name: PaperAccount(capital, costs) for name in names}
        self.peaks = dict.fromkeys(names, 0.0)
        self.breaker: dict | None = None  # {"value", "a", "b"} since the last kelly rebalance
        self.last_cycle: datetime | None = None
        if self.state_path.exists():
            self._restore(json.loads(self.state_path.read_text(encoding="utf-8")), costs)

    def _restore(self, state: dict, costs: float) -> None:
        if state["mode"] != self.mode:
            raise ValueError(
                f"{self.state_path.parent} holds a '{state['mode']}' run, not '{self.mode}'. "
                "Use another --state folder."
            )
        self.accounts = {n: PaperAccount.from_dict(a, costs) for n, a in state["accounts"].items()}
        self.peaks, self.breaker = state["peaks"], state["breaker"]
        self.last_cycle = datetime.fromisoformat(state["last_cycle"])

    def _save(self, event: dict) -> None:
        state = {
            "mode": self.mode,
            "last_cycle": self.last_cycle.isoformat(),
            "accounts": {name: a.to_dict() for name, a in self.accounts.items()},
            "peaks": self.peaks,
            "breaker": self.breaker,
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        draft = self.state_path.with_suffix(".tmp")
        draft.write_text(json.dumps(state, indent=2), encoding="utf-8")
        draft.replace(self.state_path)  # never leaves a half-written state behind
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(event) + "\n")

    def due(self, now: datetime) -> bool:
        every = timedelta(minutes=self.config["scheduler"]["interval_minutes"])
        return self.last_cycle is None or now - self.last_cycle >= every

    def cycle(self, now: datetime) -> dict:
        """One rebalance. Everything that can fail happens before any account is touched."""
        closes = self.market.daily_closes()
        returns = closes.pct_change().dropna()
        prices = closes.iloc[-1].to_dict()
        weights = {t: float(w) for t, w in self.optimiser.optimise(returns)["weights"].items()}
        targets = {"baseline": weights}
        event = {"time": now.isoformat(), "type": "cycle", "weights": weights, "accounts": {}}
        if self.mode == "kelly":
            sized = self.overlay.compute(self.market.hourly_closes(), weights)
            targets["kelly"] = {t: w * sized.f_star for t, w in weights.items()}
            event["overlay"] = {k: getattr(sized, k) for k in ("f_star", "a_star", "b_star")}

        for name, account in self.accounts.items():
            value = account.value(prices)
            self.peaks[name] = max(self.peaks[name], value)
            proposed = np.array([targets[name][t] for t in returns.columns])
            verdict = self.risk.check([self.peaks[name], value], proposed, returns)
            fills = account.rebalance(targets[name], prices) if verdict else []
            if name == "kelly" and verdict:
                after = account.value(prices)
                self.breaker = {"value": after, "a": sized.a_star, "b": sized.b_star}
            event["accounts"][name] = {
                "value": round(value, 2),
                "fills": fills,
                "blocked": verdict.reasons,
            }
        self.last_cycle = now
        self._save(event)
        return event

    def monitor(self, now: datetime) -> dict | None:
        """Between cycles: move the kelly account to cash if it has crossed a barrier."""
        if self.breaker is None:
            return None
        prices, account = self.market.latest_prices(), self.accounts["kelly"]
        move = math.log(account.value(prices) / self.breaker["value"])
        if -self.breaker["a"] < move < self.breaker["b"]:
            return None
        fills = account.rebalance({}, prices)
        event = {
            "time": now.isoformat(),
            "type": "breaker",
            "side": "take_profit" if move > 0 else "stop_loss",
            "log_return": move,
            "value": round(account.value(prices), 2),
            "fills": fills,
        }
        self.breaker = None
        self._save(event)
        return event

    def status(self) -> str:
        if not self.log_path.exists():
            return "No cycles yet."
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        log = [json.loads(line) for line in lines]
        cycles = [e for e in log if e["type"] == "cycle"]
        out = [f"{len(cycles)} cycles, {cycles[0]['time'][:16]} to {cycles[-1]['time'][:16]} UTC"]
        capital = self.config["execution"]["initial_capital"]
        for name, account in self.accounts.items():
            value = cycles[-1]["accounts"][name]["value"]
            change = value / capital - 1
            out.append(f"  {name:<9} ${value:>12,.2f}  {change:+.2%}  costs ${account.costs:,.2f}")
        if self.mode == "kelly":
            out.append(f"  breaker fired {len(log) - len(cycles)} times")
        return "\n".join(out)


def describe(event: dict) -> str:
    if event["type"] == "breaker":
        return f"{event['side']}: kelly account moved to cash at ${event['value']:,.2f}"
    parts = []
    for name, a in event["accounts"].items():
        note = (
            f"BLOCKED ({'; '.join(a['blocked'])})" if a["blocked"] else f"{len(a['fills'])} fills"
        )
        parts.append(f"{name} ${a['value']:,.2f} {note}")
    if "overlay" in event:
        parts.append("f*={f_star:.3f} a*={a_star} b*={b_star}".format(**event["overlay"]))
    return ", ".join(parts)


def run_forever(bot: Bot, days: float | None) -> None:
    stop = datetime.now(UTC) + timedelta(days=days) if days else None
    pause = 60 * bot.overlay.monitor_interval_minutes
    while stop is None or datetime.now(UTC) < stop:
        now = datetime.now(UTC)
        if is_market_open(now, bot.config):
            try:
                event = bot.cycle(now) if bot.due(now) else bot.monitor(now)
                if event:
                    print(f"[{now:%Y-%m-%d %H:%M}] {describe(event)}", flush=True)
            except Exception as exc:  # a data hiccup must not end the run; try again next time
                print(f"[{now:%Y-%m-%d %H:%M}] skipped: {exc}", flush=True)
        time.sleep(pause)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Paper-trading portfolio bot (no real money).")
    parser.add_argument("--mode", choices=MODES, default="kelly")
    parser.add_argument("--state", type=Path, help="folder for the run (default: state/<mode>)")
    parser.add_argument("--days", type=float, help="stop after this many days")
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--once", action="store_true", help="run one cycle now and exit")
    what.add_argument("--status", action="store_true", help="show the run so far and exit")
    args = parser.parse_args(argv)

    from paperbot.data import YahooMarket

    config = load_config()
    bot = Bot(config, args.mode, args.state or ROOT / "state" / args.mode, YahooMarket(config))
    if args.once:
        print(describe(bot.cycle(datetime.now(UTC))))
    elif not args.status:
        try:
            run_forever(bot, args.days)
        except KeyboardInterrupt:
            pass
    print(bot.status())
