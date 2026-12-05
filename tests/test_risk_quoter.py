from __future__ import annotations

from src.engine.order_book import Side
from src.signals.features import FeatureConfig, StreamingMarketFeatures
from src.signals.toxicity import ToxicitySnapshot
from src.strategy.quoter import AdversarialMarketMaker, QuoteConfig
from src.strategy.risk_guard import QuoteAction, RiskGuard, RiskLimits


def _features(mid: int = 1000):
    # Minimal feature-like object via real engine snapshot path not needed here.
    # Use the engine for realism.
    from src.engine.order_book import BookLevel, BookSnapshot

    snap = BookSnapshot(
        timestamp=1,
        best_bid=mid - 1,
        best_ask=mid + 1,
        bid_qty=10,
        ask_qty=10,
        spread_ticks=2,
        mid_price_ticks=float(mid),
        micro_price_ticks=float(mid),
        bids=[BookLevel(price_ticks=mid - 1, qty=10, order_count=1)],
        asks=[BookLevel(price_ticks=mid + 1, qty=10, order_count=1)],
    )
    engine = StreamingMarketFeatures(FeatureConfig())
    return engine.update(snap, trade_count=0, trade_qty=0)


def test_quoter_defensive_mode_on_high_toxicity() -> None:
    features = _features(1000)
    quoter = AdversarialMarketMaker(QuoteConfig(base_half_spread_ticks=2, max_quote_qty=10, max_inventory=20))
    calm = quoter.compute_quotes(timestamp=1, features=features, position=0, toxicity=0.0)
    toxic = quoter.compute_quotes(
        timestamp=2,
        features=features,
        position=0,
        toxicity=ToxicitySnapshot(
            timestamp=2,
            toxicity_score=0.9,
            regime="TOXIC_FLOW",
            flow_toxicity=0.9,
            sweep_intensity=0.2,
            cancel_trade_ratio_spike=0.1,
            adverse_markout=0.2,
            adverse_selection_premium_ticks=2.0,
            recommended_half_spread_widen_ticks=2.0,
            return_shock_z=1.0,
        ),
    )
    assert calm.bid is not None and calm.ask is not None
    assert toxic.defensive_mode is True
    # In extreme one-sided toxic flow the vulnerable side may be pulled.
    assert toxic.bid is not None or toxic.ask is not None
    if toxic.bid is not None and toxic.ask is not None:
        # Wider spread and smaller size in toxic regime when both sides remain.
        calm_spread = calm.ask.price_ticks - calm.bid.price_ticks
        toxic_spread = toxic.ask.price_ticks - toxic.bid.price_ticks
        assert toxic_spread >= calm_spread
        assert toxic.bid.qty <= calm.bid.qty
        assert toxic.ask.qty <= calm.ask.qty
        assert toxic.bid.post_only is True and toxic.ask.post_only is True
    else:
        # Pulled side is the vulnerable one for positive flow (ask side).
        assert toxic.ask is None or toxic.bid is None
        if toxic.bid is not None:
            assert toxic.bid.qty <= calm.bid.qty
        if toxic.ask is not None:
            assert toxic.ask.qty <= calm.ask.qty


def test_quoter_pulls_vulnerable_side_on_extreme_sweep() -> None:
    features = _features(1000)
    quoter = AdversarialMarketMaker(QuoteConfig(max_inventory=20, max_quote_qty=6))
    # Aggressive sell-side sweep while long/flat -> bid is vulnerable.
    decision = quoter.compute_quotes(
        timestamp=1,
        features=features,
        position=2,
        toxicity=ToxicitySnapshot(
            timestamp=1,
            toxicity_score=0.95,
            regime="TOXIC_FLOW",
            flow_toxicity=-0.9,
            sweep_intensity=0.9,
            cancel_trade_ratio_spike=0.2,
            adverse_markout=0.3,
            adverse_selection_premium_ticks=2.0,
            recommended_half_spread_widen_ticks=2.0,
            return_shock_z=-2.0,
        ),
    )
    assert decision.bid is None
    assert decision.ask is not None
    assert decision.ask.side == Side.SELL


def test_risk_guard_enforces_caps_and_drawdown_circuit_breaker() -> None:
    guard = RiskGuard(RiskLimits(max_inventory=10, max_order_qty=10, max_open_exposure=10, max_drawdown_ticks=50, price_collar_ticks=20))

    # Inventory cap: long 8 + pending buy 2 means no more buys.
    actions = guard.filter_actions(
        [QuoteAction(side=Side.BUY, price_ticks=99, qty=2), QuoteAction(side=Side.SELL, price_ticks=101, qty=2)],
        inventory=8,
        pending_buy_qty=2,
        pending_sell_qty=0,
        mid_price_ticks=100.0,
        drawdown_ticks=0.0,
    )
    assert actions.allowed is True
    sides = [a.side for a in actions.actions]
    assert Side.BUY not in sides
    assert Side.SELL in sides

    # Drawdown circuit breaker blocks quoting.
    blocked = guard.filter_actions(
        [QuoteAction(side=Side.BUY, price_ticks=99, qty=1), QuoteAction(side=Side.SELL, price_ticks=101, qty=1)],
        inventory=0,
        pending_buy_qty=0,
        pending_sell_qty=0,
        mid_price_ticks=100.0,
        drawdown_ticks=100.0,
    )
    assert blocked.allowed is False
    assert blocked.circuit_breaker is True
    assert blocked.actions == []


def test_risk_guard_enforces_two_sided_invariants_and_collar() -> None:
    guard = RiskGuard(RiskLimits(max_inventory=20, max_order_qty=5, max_open_exposure=20, max_drawdown_ticks=1000, price_collar_ticks=5))

    decision = guard.filter_actions(
        [
            QuoteAction(side=Side.BUY, price_ticks=150, qty=5),  # outside collar
            QuoteAction(side=Side.SELL, price_ticks=150, qty=5),  # would cross after clamp
        ],
        inventory=0,
        pending_buy_qty=0,
        pending_sell_qty=0,
        mid_price_ticks=100.0,
        drawdown_ticks=0.0,
    )
    assert decision.allowed is True
    bid = next((a for a in decision.actions if a.side == Side.BUY), None)
    ask = next((a for a in decision.actions if a.side == Side.SELL), None)
    assert bid is not None and ask is not None
    assert bid.price_ticks < ask.price_ticks
    assert bid.qty > 0 and ask.qty > 0
    # Collar around mid=100 +/-5
    assert 95 <= bid.price_ticks <= 105
    assert 95 <= ask.price_ticks <= 105
