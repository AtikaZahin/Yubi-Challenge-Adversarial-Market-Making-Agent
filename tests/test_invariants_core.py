from __future__ import annotations

import math
from dataclasses import asdict

import pytest

from src.engine.order_book import OrderBook, Side
from src.engine.simulator import MarketSimulator, ScenarioConfig, run_scenario
from src.invariants import (
    InvariantError,
    RiskLimits,
    check_drawdown,
    check_finite_mapping,
    check_hard_inventory_ceiling,
    check_inventory_bounds,
    check_latency_bound,
    check_no_crossed_quotes,
    check_order_size,
    check_positive_integer_order,
    check_value_conservation,
    validate_snapshot,
)
from tests.invariant_utils import check_result_report_invariants, result_dict


def test_inv1_no_crossed_quotes_runtime_and_report() -> None:
    book = OrderBook()
    book.place_limit(order_id=1, agent_id="A", side=Side.BUY, price_ticks=100, qty=1, timestamp=1)
    book.place_limit(order_id=2, agent_id="B", side=Side.SELL, price_ticks=101, qty=1, timestamp=1)
    snap = book.snapshot(timestamp=2)
    validate_snapshot(snap)
    check_no_crossed_quotes(snap.best_bid, snap.best_ask)

    with pytest.raises(InvariantError):
        check_no_crossed_quotes(101, 101)


def test_inv2_hard_inventory_ceiling() -> None:
    # Pass cases
    check_hard_inventory_ceiling(inventory=10, open_bid_qty=0, open_ask_qty=5, max_inventory=10)
    check_hard_inventory_ceiling(inventory=-10, open_bid_qty=5, open_ask_qty=0, max_inventory=10)
    check_hard_inventory_ceiling(inventory=0, open_bid_qty=10, open_ask_qty=10, max_inventory=10)

    # abs(inventory) breach
    with pytest.raises(InvariantError):
        check_hard_inventory_ceiling(inventory=11, open_bid_qty=0, open_ask_qty=0, max_inventory=10)
    # directional exposure breach (long)
    with pytest.raises(InvariantError):
        check_hard_inventory_ceiling(inventory=8, open_bid_qty=3, open_ask_qty=0, max_inventory=10)
    # directional exposure breach (short)
    with pytest.raises(InvariantError):
        check_hard_inventory_ceiling(inventory=-8, open_bid_qty=0, open_ask_qty=3, max_inventory=10)


def test_inv3_positive_integer_lots_ticks_and_finite_signals() -> None:
    check_positive_integer_order(100, 1)
    check_positive_integer_order(None, 5)  # market order has no price

    for bad in [
        lambda: check_positive_integer_order(0, 1),
        lambda: check_positive_integer_order(100, 0),
        lambda: check_positive_integer_order(-1, 1),
        lambda: check_positive_integer_order(100.5, 1),  # type: ignore[arg-type]
        lambda: check_positive_integer_order(100, 1.0),  # type: ignore[arg-type]
    ]:
        with pytest.raises(InvariantError):
            bad()

    check_finite_mapping({"a": 1, "b": 2.0, "c": {"d": 0.0, "e": [1, 2.5]}})
    for payload in [
        {"x": float("nan")},
        {"x": float("inf")},
        {"x": float("-inf")},
        {"nested": {"y": float("nan")}},
        {"arr": [1.0, float("inf")]},
    ]:
        with pytest.raises(InvariantError):
            check_finite_mapping(payload)


def test_inv4_zero_sum_value_conservation() -> None:
    cash = {"A": -1000, "B": 700, "C": 300}
    inv = {"A": 10, "B": -7, "C": -3}
    total = check_value_conservation(
        cash_by_agent=cash,
        inventory_by_agent=inv,
        mark_price_ticks=100,
        initial_total_cash_ticks=0,
    )
    assert total == 0.0

    bad_inv = dict(inv)
    bad_inv["C"] = -2
    with pytest.raises(InvariantError):
        check_value_conservation(
            cash_by_agent=cash,
            inventory_by_agent=bad_inv,
            mark_price_ticks=100,
            initial_total_cash_ticks=0,
        )


def test_inv5_deterministic_reproducibility_trace() -> None:
    cfg = ScenarioConfig(
        name="toxic_informed",
        seed=123,
        steps=120,
        informed_enabled=True,
        informed_prob=0.3,
        spoof_enabled=False,
        check_runtime_invariants=True,
        capture_trace=True,
        max_inventory=40,
        max_order_qty=8,
    )
    # Use run_scenario wrapper by scenario name for the same config shape but we need trace;
    # run directly through MarketSimulator to honor capture_trace/check flags.
    from src.engine.simulator import MarketSimulator

    r1 = MarketSimulator(cfg).run(mode="stress")
    r2 = MarketSimulator(cfg).run(mode="stress")
    d1 = asdict(r1)
    d2 = asdict(r2)
    assert d1 == d2
    assert d1["trace"]["fills"] == d2["trace"]["fills"]
    assert d1["trace"]["inventory"] == d2["trace"]["inventory"]
    assert d1["trace"]["equity"] == d2["trace"]["equity"]


def test_inv6_latency_bound() -> None:
    check_latency_bound(1999.99, max_p99_us=2000.0)
    with pytest.raises(InvariantError):
        check_latency_bound(2000.0, max_p99_us=2000.0)
    with pytest.raises(InvariantError):
        check_latency_bound(float("nan"), max_p99_us=2000.0)
