"""The virtual account: fills, costs and restoring after a restart."""

import pytest

from paperbot.account import PaperAccount

PRICES = {"AAA": 100.0, "BBB": 50.0}


def test_rebalance_reaches_the_target_weights():
    account = PaperAccount(10_000)
    fills = account.rebalance({"AAA": 0.6, "BBB": 0.3}, PRICES)
    assert account.positions == {"AAA": pytest.approx(60), "BBB": pytest.approx(60)}
    assert account.cash == pytest.approx(1_000)
    assert [(f["ticker"], f["side"]) for f in fills] == [("AAA", "BUY"), ("BBB", "BUY")]


def test_selling_and_leaving_a_ticker_out_both_reduce_it():
    account = PaperAccount(10_000)
    account.rebalance({"AAA": 0.5, "BBB": 0.5}, PRICES)
    fills = account.rebalance({"AAA": 0.2}, PRICES)
    assert {f["side"] for f in fills} == {"SELL"}
    assert account.positions == {"AAA": pytest.approx(20)}


def test_costs_come_out_of_the_account_and_never_overdraw_it():
    account = PaperAccount(10_000, cost_bps=10)
    account.rebalance({"AAA": 1.0}, PRICES)
    assert account.value(PRICES) == pytest.approx(10_000 * (1 - 0.001), abs=0.1)
    assert account.cash >= -1e-9
    assert account.costs == pytest.approx(10, abs=0.1)


def test_an_unchanged_target_does_not_trade():
    account = PaperAccount(10_000, cost_bps=10)
    account.rebalance({"AAA": 0.5}, PRICES)
    weights = account.weights(PRICES)
    assert account.rebalance(weights, PRICES) == []


def test_state_survives_a_restart():
    account = PaperAccount(10_000, cost_bps=5)
    account.rebalance({"AAA": 0.5}, PRICES)
    copy = PaperAccount.from_dict(account.to_dict(), cost_bps=5)
    assert copy.to_dict() == account.to_dict()
