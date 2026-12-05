from __future__ import annotations

from src.engine.order_book import OrderBook, Side
from src.execution.ledger import Ledger


def _submit_limit(book: OrderBook, ledger: Ledger, *, order_id: int, agent_id: str, side: str, price: int, qty: int, ts: int):
    order, fills = book.place_limit(order_id=order_id, agent_id=agent_id, side=side, price_ticks=price, qty=qty, timestamp=ts)
    ledger.record_order_submission(timestamp=ts, agent_id=agent_id, order=order)
    return order, fills


def test_ledger_tracks_open_orders_and_latency_summary() -> None:
    book = OrderBook()
    ledger = Ledger()

    bid, _ = _submit_limit(book, ledger, order_id=1, agent_id="MM", side=Side.BUY, price=100, qty=5, ts=1)
    ask, _ = _submit_limit(book, ledger, order_id=2, agent_id="MM", side=Side.SELL, price=102, qty=4, ts=1)

    assert bid.status == "OPEN"
    assert ask.status == "OPEN"
    snap = ledger.snapshot("MM", 101)
    assert snap["open_bid_qty"] == 5
    assert snap["open_ask_qty"] == 4
    assert snap["pending_open_orders"] == 2
    open_orders = ledger.get_open_orders("MM")
    assert set(open_orders.keys()) == {1, 2}
    assert open_orders[1]["side"] == Side.BUY
    assert open_orders[2]["side"] == Side.SELL

    # Partial fill reduces resting exposure.
    taker_sell, fills = book.place_limit(order_id=3, agent_id="FLOW", side=Side.SELL, price_ticks=100, qty=2, timestamp=2)
    ledger.record_order_submission(timestamp=2, agent_id="FLOW", order=taker_sell)
    assert len(fills) == 1
    ledger.on_fill(fill=fills[0], maker_order=book.get_order(1) or bid, taker_order=taker_sell, reference_mid_ticks=101.0)

    snap2 = ledger.snapshot("MM", 101)
    assert snap2["open_bid_qty"] == 3
    assert snap2["open_ask_qty"] == 4
    assert snap2["pending_open_orders"] == 2
    assert snap2["inventory"] == 2
    assert snap2["maker_volume"] == 2
    assert snap2["total_volume"] == 2

    # Cancel remaining ask.
    canceled = book.cancel(2)
    assert canceled is not None
    ledger.record_cancel(timestamp=3, order=canceled)
    snap3 = ledger.snapshot("MM", 101)
    assert snap3["open_ask_qty"] == 0
    assert snap3["pending_open_orders"] == 1

    ledger.record_decision_latency("MM", 1_500)
    ledger.record_decision_latency("MM", 5_500)
    ledger.record_decision_latency("MM", 9_000)
    summary = ledger.summary("MM", mark_price_ticks=101)
    assert summary["latency_us"]["p50"] == 5.5
    assert summary["latency_us"]["p95"] == 9.0
    assert summary["latency_us"]["p99"] == 9.0
    assert summary["maker_fill_ratio"] == 1.0
    assert summary["pending_open_orders"] == 1


def test_pnl_conservation_across_counterparties_every_step() -> None:
    book = OrderBook()
    ledger = Ledger()
    agents = ["MM", "FLOW"]
    for a in agents:
        ledger.ensure_agent(a)

    # Step 0: flat book/marks.
    mark = 100
    for a in agents:
        ledger.record_step(a, mark_price_ticks=mark)
    assert ledger.global_cash_inventory_conservation(mark) == 0

    # Step 1: MM buys 3 @100 from FLOW.
    mm_bid, _ = _submit_limit(book, ledger, order_id=1, agent_id="MM", side=Side.BUY, price=100, qty=3, ts=1)
    flow_sell, fills = _submit_limit(book, ledger, order_id=2, agent_id="FLOW", side=Side.SELL, price=100, qty=3, ts=1)
    assert len(fills) == 1
    ledger.on_fill(fill=fills[0], maker_order=mm_bid, taker_order=flow_sell, reference_mid_ticks=100.0)
    for a in agents:
        ledger.record_step(a, mark_price_ticks=100)
    assert ledger.global_cash_inventory_conservation(100) == 0

    # Step 2: mark moves up; unrealized PnL shifts but conservation holds.
    for a in agents:
        ledger.record_step(a, mark_price_ticks=105)
    assert ledger.global_cash_inventory_conservation(105) == 0
    mm = ledger.snapshot("MM", 105)
    flow = ledger.snapshot("FLOW", 105)
    assert mm["unrealized_pnl_ticks"] == 15.0
    assert flow["unrealized_pnl_ticks"] == -15.0
    assert mm["total_pnl_ticks"] + flow["total_pnl_ticks"] == 0.0

    # Step 3: MM sells 1 @106 back to FLOW (partial close).
    mm_ask, _ = _submit_limit(book, ledger, order_id=3, agent_id="MM", side=Side.SELL, price=106, qty=1, ts=2)
    flow_buy, fills2 = _submit_limit(book, ledger, order_id=4, agent_id="FLOW", side=Side.BUY, price=106, qty=1, ts=2)
    assert len(fills2) == 1
    ledger.on_fill(fill=fills2[0], maker_order=mm_ask, taker_order=flow_buy, reference_mid_ticks=106.0)
    for a in agents:
        ledger.record_step(a, mark_price_ticks=106)
    assert ledger.global_cash_inventory_conservation(106) == 0
    mm2 = ledger.snapshot("MM", 106)
    flow2 = ledger.snapshot("FLOW", 106)
    assert mm2["realized_pnl_ticks"] == 6.0
    assert flow2["realized_pnl_ticks"] == -6.0
    assert mm2["inventory"] == 2
    assert flow2["inventory"] == -2


def test_realized_unrealized_pnl_long_and_short_round_trips() -> None:
    book = OrderBook()
    ledger = Ledger()

    # Long round trip: buy 2@100, mark 102 (+4 unreal), sell 2@103 (+6 realized).
    b1, _ = _submit_limit(book, ledger, order_id=1, agent_id="LONG", side=Side.BUY, price=100, qty=2, ts=1)
    s1, fills1 = _submit_limit(book, ledger, order_id=2, agent_id="MKT", side=Side.SELL, price=100, qty=2, ts=1)
    ledger.on_fill(fill=fills1[0], maker_order=b1, taker_order=s1, reference_mid_ticks=100.0)
    ledger.set_mark("LONG", 102)
    snap_mid = ledger.snapshot("LONG", 102)
    assert snap_mid["inventory"] == 2
    assert snap_mid["realized_pnl_ticks"] == 0.0
    assert snap_mid["unrealized_pnl_ticks"] == 4.0
    assert snap_mid["total_pnl_ticks"] == 4.0

    s2, _ = _submit_limit(book, ledger, order_id=3, agent_id="LONG", side=Side.SELL, price=103, qty=2, ts=2)
    b2, fills2 = _submit_limit(book, ledger, order_id=4, agent_id="MKT", side=Side.BUY, price=103, qty=2, ts=2)
    ledger.on_fill(fill=fills2[0], maker_order=s2, taker_order=b2, reference_mid_ticks=103.0)
    snap_done = ledger.snapshot("LONG", 103)
    assert snap_done["inventory"] == 0
    assert snap_done["realized_pnl_ticks"] == 6.0
    assert snap_done["unrealized_pnl_ticks"] == 0.0
    assert snap_done["total_pnl_ticks"] == 6.0

    # Short round trip: sell 2@200, mark 195 (+10 unreal), buy 2@190 (+20 realized).
    s3, _ = _submit_limit(book, ledger, order_id=5, agent_id="SHORT", side=Side.SELL, price=200, qty=2, ts=3)
    b3, fills3 = _submit_limit(book, ledger, order_id=6, agent_id="MKT", side=Side.BUY, price=200, qty=2, ts=3)
    ledger.on_fill(fill=fills3[0], maker_order=s3, taker_order=b3, reference_mid_ticks=200.0)
    ledger.set_mark("SHORT", 195)
    snap_short_mid = ledger.snapshot("SHORT", 195)
    assert snap_short_mid["inventory"] == -2
    assert snap_short_mid["realized_pnl_ticks"] == 0.0
    assert snap_short_mid["unrealized_pnl_ticks"] == 10.0

    b4, _ = _submit_limit(book, ledger, order_id=7, agent_id="SHORT", side=Side.BUY, price=190, qty=2, ts=4)
    s4, fills4 = _submit_limit(book, ledger, order_id=8, agent_id="MKT", side=Side.SELL, price=190, qty=2, ts=4)
    ledger.on_fill(fill=fills4[0], maker_order=b4, taker_order=s4, reference_mid_ticks=190.0)
    snap_short_done = ledger.snapshot("SHORT", 190)
    assert snap_short_done["inventory"] == 0
    assert snap_short_done["realized_pnl_ticks"] == 20.0
    assert snap_short_done["unrealized_pnl_ticks"] == 0.0
    assert snap_short_done["total_pnl_ticks"] == 20.0
