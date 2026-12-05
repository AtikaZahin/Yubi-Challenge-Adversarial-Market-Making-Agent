from __future__ import annotations

import math

from src.engine.order_book import BookLevel, BookSnapshot, Side
from src.signals.features import FeatureConfig, StreamingFeatureEngine
from src.strategy.quoter import AvellanedaStoikovQuoter, QuoteConfig


def make_snapshot(
    *,
    ts: int = 1,
    best_bid: int | None = 99,
    best_ask: int | None = 101,
    bid_qty: int = 10,
    ask_qty: int = 10,
    bid_levels: list[BookLevel] | None = None,
    ask_levels: list[BookLevel] | None = None,
) -> BookSnapshot:
    if bid_levels is None and best_bid is not None:
        bid_levels = [BookLevel(price_ticks=best_bid, qty=bid_qty, order_count=1)]
    if ask_levels is None and best_ask is not None:
        ask_levels = [BookLevel(price_ticks=best_ask, qty=ask_qty, order_count=1)]
    bid_levels = bid_levels or []
    ask_levels = ask_levels or []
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
        bids=bid_levels,
        asks=ask_levels,
    )


def assert_finite_snapshot_features(fs) -> None:
    values = [
        fs.mid_price_ticks,
        fs.micro_price_ticks,
        fs.spread_ticks,
        fs.short_vol_ticks,
        fs.medium_vol_ticks,
        fs.top_imbalance,
        fs.depth_imbalance,
        fs.trade_arrival_rate,
    ]
    for v in values:
        assert isinstance(v, (int, float))
        assert math.isfinite(float(v))


def test_features_cold_start_no_nan_inf() -> None:
    engine = StreamingFeatureEngine(FeatureConfig())
    # Empty book cold start.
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
    fs = engine.update(snap, trade_count=0, trade_qty=0)
    assert_finite_snapshot_features(fs)
    assert fs.mid_price_ticks == 0.0
    assert fs.micro_price_ticks == 0.0
    assert fs.short_vol_ticks == 0.0
    assert fs.medium_vol_ticks == 0.0
    assert fs.trade_arrival_rate == 0.0
    assert fs.top_imbalance == 0.0
    assert fs.depth_imbalance == 0.0


def test_features_streaming_updates_are_causal_and_finite() -> None:
    engine = StreamingFeatureEngine(FeatureConfig(short_vol_alpha=0.5, medium_vol_alpha=0.2, trade_rate_alpha=0.5))
    # First observation establishes baseline.
    fs1 = engine.update(make_snapshot(ts=1, best_bid=100, best_ask=102, bid_qty=10, ask_qty=10), trade_count=0)
    assert_finite_snapshot_features(fs1)
    assert fs1.short_vol_ticks == 0.0  # no previous mid return yet

    # Price moves up: volatility should become positive.
    fs2 = engine.update(make_snapshot(ts=2, best_bid=103, best_ask=105, bid_qty=10, ask_qty=10), trade_count=2)
    assert_finite_snapshot_features(fs2)
    assert fs2.mid_price_ticks == 104.0
    assert fs2.short_vol_ticks > 0.0
    assert fs2.medium_vol_ticks > 0.0
    assert fs2.trade_arrival_rate > 0.0

    # Imbalance reflects top-of-book depth.
    fs3 = engine.update(make_snapshot(ts=3, best_bid=103, best_ask=105, bid_qty=30, ask_qty=10), trade_count=0)
    assert fs3.top_imbalance > 0.0
    assert fs3.depth_imbalance > 0.0
    assert_finite_snapshot_features(fs3)


def test_quoter_inventory_skew_mean_reversion() -> None:
    engine = StreamingFeatureEngine()
    features = engine.update(make_snapshot(ts=1, best_bid=100, best_ask=102, bid_qty=10, ask_qty=10), trade_count=0)
    quoter = AvellanedaStoikovQuoter(
        QuoteConfig(
            base_half_spread_ticks=2,
            gamma=0.2,
            horizon=1.0,
            max_inventory=10,
            max_quote_qty=5,
            min_quote_qty=1,
            price_hysteresis_ticks=0,
            size_hysteresis=0,
        )
    )

    flat = quoter.compute_quotes(timestamp=1, features=features, position=0)
    long = quoter.compute_quotes(timestamp=2, features=features, position=5)
    short = quoter.compute_quotes(timestamp=3, features=features, position=-5)

    # Long inventory -> reservation lower (encourage sells / discourage buys).
    assert long.reservation_price_ticks < flat.reservation_price_ticks
    # Short inventory -> reservation higher (encourage buys / discourage sells).
    assert short.reservation_price_ticks > flat.reservation_price_ticks

    # The skew should also move quotes in the same direction.
    assert long.target_bid_ticks <= flat.target_bid_ticks
    assert long.target_ask_ticks <= flat.target_ask_ticks
    assert short.target_bid_ticks >= flat.target_bid_ticks
    assert short.target_ask_ticks >= flat.target_ask_ticks


def test_quoter_emits_valid_two_sided_quotes() -> None:
    engine = StreamingFeatureEngine()
    features = engine.update(make_snapshot(ts=1, best_bid=1000, best_ask=1002, bid_qty=20, ask_qty=20), trade_count=1)
    quoter = AvellanedaStoikovQuoter(QuoteConfig(base_half_spread_ticks=2, max_inventory=20, max_quote_qty=8))

    decision = quoter.compute_quotes(timestamp=1, features=features, position=0)
    assert decision.bid is not None
    assert decision.ask is not None
    assert decision.bid.side == Side.BUY
    assert decision.ask.side == Side.SELL
    assert isinstance(decision.bid.price_ticks, int)
    assert isinstance(decision.ask.price_ticks, int)
    assert isinstance(decision.bid.qty, int)
    assert isinstance(decision.ask.qty, int)
    assert decision.bid.price_ticks < decision.ask.price_ticks
    assert decision.bid.qty > 0
    assert decision.ask.qty > 0


def test_quoter_hysteresis_reduces_churn() -> None:
    engine = StreamingFeatureEngine()
    features = engine.update(make_snapshot(ts=1, best_bid=500, best_ask=502, bid_qty=10, ask_qty=10), trade_count=0)
    quoter = AvellanedaStoikovQuoter(
        QuoteConfig(
            base_half_spread_ticks=3,
            price_hysteresis_ticks=2,
            size_hysteresis=1,
            max_quote_qty=5,
            max_inventory=50,
        )
    )

    d1 = quoter.compute_quotes(timestamp=1, features=features, position=0)
    assert d1.bid is not None and d1.ask is not None
    bid1, ask1 = d1.bid.price_ticks, d1.ask.price_ticks

    # Tiny inventory change should not churn quotes under hysteresis.
    d2 = quoter.compute_quotes(timestamp=2, features=features, position=1)
    assert d2.bid is not None and d2.ask is not None
    assert d2.bid.price_ticks == bid1
    assert d2.ask.price_ticks == ask1

    # Large inventory move should force quote adjustment.
    d3 = quoter.compute_quotes(timestamp=3, features=features, position=40)
    assert d3.bid is not None and d3.ask is not None
    assert (d3.bid.price_ticks != bid1) or (d3.ask.price_ticks != ask1)
    assert d3.bid.price_ticks < d3.ask.price_ticks
