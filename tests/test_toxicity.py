from __future__ import annotations

import math

from src.engine.order_book import BookLevel, BookSnapshot, Side
from src.signals.features import FeatureConfig, StreamingMarketFeatures
from src.signals.toxicity import ToxicityEstimator


def make_snapshot(
    *,
    ts: int = 1,
    best_bid: int | None = 100,
    best_ask: int | None = 102,
    bid_qty: int = 10,
    ask_qty: int = 10,
) -> BookSnapshot:
    bids = [BookLevel(price_ticks=best_bid, qty=bid_qty, order_count=1)] if best_bid is not None else []
    asks = [BookLevel(price_ticks=best_ask, qty=ask_qty, order_count=1)] if best_ask is not None else []
    spread = (best_ask - best_bid) if (best_bid is not None and best_ask is not None) else None
    mid = ((best_bid + best_ask) / 2.0) if (best_bid is not None and best_ask is not None) else None
    micro = None
    if best_bid is not None and best_ask is not None:
        denom = bid_qty + ask_qty
        micro = ((best_ask * bid_qty) + (best_bid * ask_qty)) / denom if denom > 0 else mid
    return BookSnapshot(
        timestamp=ts,
        best_bid=best_bid,
        best_ask=best_ask,
        bid_qty=bid_qty if best_bid is not None else 0,
        ask_qty=ask_qty if best_ask is not None else 0,
        spread_ticks=spread,
        mid_price_ticks=mid,
        micro_price_ticks=micro,
        bids=bids,
        asks=asks,
    )


def assert_finite_number(x: float) -> None:
    assert isinstance(x, (int, float))
    assert math.isfinite(float(x))


def test_toxicity_cold_start_is_finite() -> None:
    features = StreamingMarketFeatures(FeatureConfig())
    tox = ToxicityEstimator()

    snap = BookSnapshot(
        timestamp=0,
        best_bid=None,
        best_ask=None,
        bid_qty=0,
        ask_qty=0,
        spread_ticks=None,
        mid_price_ticks=None,
        micro_price_ticks=None,
        bids=[],
        asks=[],
    )
    fs = features.update(snap, trade_count=0, trade_qty=0)
    out = tox.update(
        timestamp=0,
        mid_price_ticks=fs.mid_price_ticks,
        bid_qty=0,
        ask_qty=0,
        trade_count=0,
        trade_qty=0,
        aggressive_buy_qty=0,
        aggressive_sell_qty=0,
        cancellations=0,
        new_orders=0,
        return_shock_z=fs.return_zscore,
    )

    for v in [
        out.toxicity_score,
        out.flow_toxicity,
        out.sweep_intensity,
        out.cancel_trade_ratio_spike,
        out.adverse_markout,
        out.adverse_selection_premium_ticks,
        out.recommended_half_spread_widen_ticks,
        out.return_shock_z,
    ]:
        assert_finite_number(v)
    assert 0.0 <= out.toxicity_score <= 1.0
    assert out.regime in {"CALM", "VOLATILE", "TOXIC_FLOW"}


def test_toxicity_low_under_balanced_noise_flow() -> None:
    features = StreamingMarketFeatures()
    tox = ToxicityEstimator()
    mid = 1000

    last = None
    # Balanced two-sided small flow around stable mid.
    for ts in range(1, 61):
        side_bias = 2 if ts % 2 == 0 else -2
        best_bid = mid - 1
        best_ask = mid + 1
        snap = make_snapshot(ts=ts, best_bid=best_bid, best_ask=best_ask, bid_qty=20 + side_bias, ask_qty=20 - side_bias)
        fs = features.update(snap, trade_count=1, trade_qty=2)
        buy = 1 if ts % 2 == 0 else 1
        sell = 1 if ts % 2 == 0 else 1
        last = tox.update(
            timestamp=ts,
            mid_price_ticks=fs.mid_price_ticks,
            bid_qty=snap.bid_qty,
            ask_qty=snap.ask_qty,
            trade_count=1,
            trade_qty=2,
            aggressive_buy_qty=buy,
            aggressive_sell_qty=sell,
            cancellations=1,
            new_orders=2,
            return_shock_z=fs.return_zscore,
        )
        assert_finite_number(last.toxicity_score)
        assert 0.0 <= last.toxicity_score <= 1.0

    assert last is not None
    assert last.toxicity_score < 0.3
    assert last.regime in {"CALM", "VOLATILE"}


def test_toxicity_spikes_on_directional_sweeps_and_adverse_markout() -> None:
    features = StreamingMarketFeatures()
    tox = ToxicityEstimator()

    # Warm up in calm regime.
    for ts in range(1, 20):
        snap = make_snapshot(ts=ts, best_bid=1000 - 1, best_ask=1000 + 1, bid_qty=30, ask_qty=30)
        fs = features.update(snap, trade_count=1, trade_qty=1)
        tox.update(
            timestamp=ts,
            mid_price_ticks=fs.mid_price_ticks,
            bid_qty=snap.bid_qty,
            ask_qty=snap.ask_qty,
            trade_count=1,
            trade_qty=1,
            aggressive_buy_qty=0,
            aggressive_sell_qty=1,
            cancellations=1,
            new_orders=2,
            return_shock_z=fs.return_zscore,
        )

    # Our maker buy gets filled near 1000...
    tox.note_own_fill(timestamp=20, side=Side.BUY, fill_price_ticks=1000, qty=10, mid_price_ticks=1000.0)

    # ...then aggressive sell sweeps hit and mid drops (adverse markout for our buy).
    last = None
    max_score = 0.0
    # Sweep phase: large one-sided sells, depth depletion, cancellation bursts.
    for i, mid in enumerate([998, 996, 994, 992, 990, 989, 988, 987, 986, 985], start=21):
        snap = make_snapshot(ts=i, best_bid=mid - 1, best_ask=mid + 1, bid_qty=2, ask_qty=20)
        fs = features.update(snap, trade_count=12, trade_qty=60)
        last = tox.update(
            timestamp=i,
            mid_price_ticks=fs.mid_price_ticks,
            bid_qty=snap.bid_qty,
            ask_qty=snap.ask_qty,
            trade_count=12,
            trade_qty=60,
            aggressive_buy_qty=0,
            aggressive_sell_qty=60,
            cancellations=80,
            new_orders=10,
            return_shock_z=fs.return_zscore,
        )
        assert_finite_number(last.toxicity_score)
        max_score = max(max_score, last.toxicity_score)

    # Let markout horizons (1,5,20) elapse while adverse price persists.
    for ts in range(31, 45):
        snap = make_snapshot(ts=ts, best_bid=984, best_ask=986, bid_qty=2, ask_qty=20)
        fs = features.update(snap, trade_count=8, trade_qty=40)
        last = tox.update(
            timestamp=ts,
            mid_price_ticks=fs.mid_price_ticks,
            bid_qty=snap.bid_qty,
            ask_qty=snap.ask_qty,
            trade_count=8,
            trade_qty=40,
            aggressive_buy_qty=0,
            aggressive_sell_qty=40,
            cancellations=40,
            new_orders=5,
            return_shock_z=fs.return_zscore,
        )
        max_score = max(max_score, last.toxicity_score)

    assert last is not None
    assert last.flow_toxicity > 0.5
    assert last.sweep_intensity > 0.1
    assert last.adverse_markout > 0.1
    assert max_score > 0.7
    assert last.regime == "TOXIC_FLOW"
    assert last.adverse_selection_premium_ticks > 0.0
