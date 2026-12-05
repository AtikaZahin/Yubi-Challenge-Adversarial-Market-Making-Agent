from __future__ import annotations

import pytest

from src.engine.order_book import OrderBook, OrderStatus, Side
from src.execution.ledger import Ledger


def test_fifo_matching_same_price() -> None:
    book = OrderBook()
    # Two resting sells at same price, different times.
    o1, f1 = book.place_limit(order_id=1, agent_id="A", side=Side.SELL, price_ticks=101, qty=5, timestamp=1)
    o2, f2 = book.place_limit(order_id=2, agent_id="B", side=Side.SELL, price_ticks=101, qty=5, timestamp=2)
    assert o1.status == OrderStatus.OPEN
    assert o2.status == OrderStatus.OPEN
    assert f1 == []
    assert f2 == []

    taker, fills = book.place_limit(order_id=3, agent_id="C", side=Side.BUY, price_ticks=101, qty=7, timestamp=3)

    assert taker.status == OrderStatus.FILLED
    assert len(fills) == 2
    assert [(f.maker_order_id, f.qty, f.price_ticks) for f in fills] == [(1, 5, 101), (2, 2, 101)]
    # Remaining order 2 should stay at front with remaining 3.
    o2_after = book.get_order(2)
    assert o2_after is not None
    assert o2_after.remaining == 3
    assert o2_after.status == OrderStatus.PARTIALLY_FILLED
    assert book.best_ask() == 101


def test_cancel_and_amend() -> None:
    book = OrderBook()
    o1, _ = book.place_limit(order_id=1, agent_id="A", side=Side.BUY, price_ticks=99, qty=10, timestamp=1)
    assert o1.status == OrderStatus.OPEN

    # Amend down size keeps priority but updates remaining.
    amended, fills = book.amend(1, new_qty=6, timestamp=2)
    assert fills == []
    assert amended is not None
    assert amended.qty == 6
    assert amended.remaining == 6
    assert amended.status == OrderStatus.OPEN
    assert book.level_qty(Side.BUY, 99) == 6

    # Amend price loses priority (replace) and may cross.
    book.place_limit(order_id=2, agent_id="B", side=Side.SELL, price_ticks=101, qty=5, timestamp=3)
    amended2, fills2 = book.amend(1, new_price_ticks=101, timestamp=4)
    assert amended2 is not None
    assert len(fills2) == 1
    assert fills2[0].qty == 5
    assert amended2.status == OrderStatus.PARTIALLY_FILLED
    assert amended2.remaining == 1
    # Remaining rests on ask side? No, it's a buy that crossed; leftover becomes resting bid at 101? crossed would be bad.
    # Since it crossed at 101 and fully matched available ask at 101, remaining should rest at its limit price 101 as bid only if no asks remain.
    assert book.best_bid() == 101
    assert book.best_ask() is None

    canceled = book.cancel(1)
    assert canceled is not None
    assert canceled.status == OrderStatus.CANCELED
    assert book.get_order(1) is None
    assert book.best_bid() is None

    # Cancel missing order is safe.
    assert book.cancel(999) is None


def test_post_only_rejects_crossing() -> None:
    book = OrderBook()
    book.place_limit(order_id=1, agent_id="A", side=Side.SELL, price_ticks=100, qty=5, timestamp=1)

    rejected, fills = book.place_limit(
        order_id=2,
        agent_id="B",
        side=Side.BUY,
        price_ticks=100,
        qty=5,
        timestamp=2,
        post_only=True,
    )
    assert rejected.status == OrderStatus.REJECTED
    assert fills == []
    assert book.get_order(2) is None
    # Book unchanged.
    assert book.best_ask() == 100
    assert book.level_qty(Side.SELL, 100) == 5

    # Non-crossing post-only rests.
    ok, fills2 = book.place_limit(
        order_id=3,
        agent_id="B",
        side=Side.BUY,
        price_ticks=99,
        qty=5,
        timestamp=3,
        post_only=True,
    )
    assert ok.status == OrderStatus.OPEN
    assert fills2 == []
    assert book.best_bid() == 99


def test_self_trade_prevention_cancels_incoming() -> None:
    book = OrderBook()
    book.place_limit(order_id=1, agent_id="MM", side=Side.SELL, price_ticks=101, qty=10, timestamp=1)

    incoming, fills = book.place_limit(order_id=2, agent_id="MM", side=Side.BUY, price_ticks=105, qty=4, timestamp=2)
    assert fills == []
    # Incoming should be canceled/rejected from trading against self; no self-fill.
    assert incoming.status == OrderStatus.CANCELED
    assert incoming.remaining == 0
    # Resting order must remain intact.
    resting = book.get_order(1)
    assert resting is not None
    assert resting.remaining == 10
    assert resting.status == OrderStatus.OPEN


def test_empty_and_crossed_book_edge_cases() -> None:
    book = OrderBook()
    snap = book.snapshot(timestamp=0)
    assert snap.best_bid is None
    assert snap.best_ask is None
    assert snap.spread_ticks is None
    assert snap.mid_price_ticks is None
    assert snap.micro_price_ticks is None

    # Market order on empty book produces no fills and is canceled.
    mkt, fills = book.place_market(order_id=1, agent_id="A", side=Side.BUY, qty=5, timestamp=1)
    assert fills == []
    assert mkt.status == OrderStatus.CANCELED
    assert mkt.remaining == 5

    # Crossing limit becomes taker and matches best opposite prices.
    book.place_limit(order_id=2, agent_id="A", side=Side.SELL, price_ticks=101, qty=2, timestamp=2)
    book.place_limit(order_id=3, agent_id="A", side=Side.SELL, price_ticks=102, qty=2, timestamp=3)
    taker, fills2 = book.place_limit(order_id=4, agent_id="B", side=Side.BUY, price_ticks=103, qty=3, timestamp=4)
    assert taker.status == OrderStatus.FILLED
    assert [(f.price_ticks, f.qty) for f in fills2] == [(101, 2), (102, 1)]
    assert book.best_ask() == 102
    assert book.level_qty(Side.SELL, 102) == 1

    # Snapshot has no crossed book after matching.
    snap2 = book.snapshot(timestamp=5)
    assert snap2.best_bid is None
    assert snap2.best_ask == 102
    assert snap2.spread_ticks is None


def test_pnl_conservation_for_internal_match() -> None:
    book = OrderBook()
    ledger = Ledger()

    # Two agents cross: buyer pays 100*3, seller receives 100*3.
    buy, buy_fills = book.place_limit(order_id=1, agent_id="BUYER", side=Side.BUY, price_ticks=100, qty=3, timestamp=1)
    ledger.record_order_submission(timestamp=1, agent_id="BUYER", order=buy, quoted_spread_ticks=2)
    sell, sell_fills = book.place_limit(order_id=2, agent_id="SELLER", side=Side.SELL, price_ticks=100, qty=3, timestamp=2)
    ledger.record_order_submission(timestamp=2, agent_id="SELLER", order=sell, quoted_spread_ticks=2)

    assert buy_fills == []
    assert len(sell_fills) == 1
    fill = sell_fills[0]
    # For the resting buy, the taker is seller.
    ledger.on_fill(fill=fill, maker_order=buy, taker_order=sell, reference_mid_ticks=100.0)

    # Mark at trade price: unrealized should be zero, and total equity/cash conserved.
    ledger.set_mark("BUYER", 100)
    ledger.set_mark("SELLER", 100)

    b = ledger.snapshot("BUYER", 100)
    s = ledger.snapshot("SELLER", 100)

    assert b["position"] == 3
    assert s["position"] == -3
    assert b["cash_ticks"] == -300
    assert s["cash_ticks"] == 300
    assert b["unrealized_pnl_ticks"] == 0
    assert s["unrealized_pnl_ticks"] == 0
    assert b["equity_ticks"] == 0
    assert s["equity_ticks"] == 0
    # Conservation: total cash and total equity across both agents are zero.
    assert b["cash_ticks"] + s["cash_ticks"] == 0
    assert b["equity_ticks"] + s["equity_ticks"] == 0
    assert b["realized_pnl_ticks"] + s["realized_pnl_ticks"] == 0


def test_pnl_realized_on_round_trip() -> None:
    book = OrderBook()
    ledger = Ledger()

    # Agent MM buys then sells higher.
    b1, _ = book.place_limit(order_id=1, agent_id="MM", side=Side.BUY, price_ticks=100, qty=2, timestamp=1)
    ledger.record_order_submission(timestamp=1, agent_id="MM", order=b1)
    s1, fills1 = book.place_limit(order_id=2, agent_id="FLOW", side=Side.SELL, price_ticks=100, qty=2, timestamp=2)
    ledger.record_order_submission(timestamp=2, agent_id="FLOW", order=s1)
    assert len(fills1) == 1
    ledger.on_fill(fill=fills1[0], maker_order=b1, taker_order=s1, reference_mid_ticks=100.0)

    s2, _ = book.place_limit(order_id=3, agent_id="MM", side=Side.SELL, price_ticks=105, qty=2, timestamp=3)
    ledger.record_order_submission(timestamp=3, agent_id="MM", order=s2)
    b2, fills2 = book.place_limit(order_id=4, agent_id="FLOW", side=Side.BUY, price_ticks=105, qty=2, timestamp=4)
    ledger.record_order_submission(timestamp=4, agent_id="FLOW", order=b2)
    assert len(fills2) == 1
    ledger.on_fill(fill=fills2[0], maker_order=s2, taker_order=b2, reference_mid_ticks=105.0)

    ledger.set_mark("MM", 105)
    snap = ledger.snapshot("MM", 105)
    assert snap["position"] == 0
    assert snap["realized_pnl_ticks"] == 10  # (105-100)*2
    assert snap["unrealized_pnl_ticks"] == 0
    assert snap["equity_ticks"] == 10
    assert snap["cash_ticks"] == 10
