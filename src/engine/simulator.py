from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Protocol
import math
import random

import numpy as np

from src.engine.order_book import OrderBook, Order, Side
from src.execution.ledger import Ledger
from src.invariants import (
    check_finite_mapping,
    check_hard_inventory_ceiling,
    check_latency_bound,
    check_no_crossed_quotes,
    check_positive_integer_order,
    check_value_conservation,
    validate_snapshot,
)
from src.signals.features import FeatureConfig, StreamingMarketFeatures
from src.signals.toxicity import ToxicityConfig, ToxicityEstimator
from src.strategy.quoter import AdversarialMarketMaker, QuoteConfig
from src.strategy.risk_guard import QuoteAction, RiskGuard, RiskLimits


@dataclass(slots=True)
class ScenarioConfig:
    name: str = "calm"
    seed: int = 7
    steps: int = 300
    initial_mid_ticks: int = 10_000
    tick_size: int = 1
    lot_size: int = 1
    # noise flow
    noise_arrival_rate: float = 1.2
    noise_market_prob: float = 0.25
    noise_limit_offset_min: int = 1
    noise_limit_offset_max: int = 6
    noise_size_min: int = 1
    noise_size_max: int = 4
    # informed toxic flow
    informed_enabled: bool = False
    informed_prob: float = 0.15
    informed_size_min: int = 2
    informed_size_max: int = 8
    informed_lookahead: int = 2
    informed_trigger_ticks: int = 2
    # spoof/sweep
    spoof_enabled: bool = False
    spoof_prob: float = 0.10
    spoof_size: int = 20
    spoof_depth: int = 2
    spoof_cancel_delay: int = 1
    # volatility / shocks
    vol_sigma_ticks: float = 1.0
    jump_prob: float = 0.01
    jump_size_min: int = 10
    jump_size_max: int = 40
    regime_shift_prob: float = 0.0
    liquidity_drought_prob: float = 0.0
    liquidity_drought_mult: float = 0.3
    # agents
    include_naive_mm: bool = True
    include_inventory_mm: bool = True
    include_adaptive_mm: bool = True
    # risk / quote defaults
    max_inventory: int = 40
    max_order_qty: int = 8
    quote_interval: int = 1
    # instrumentation
    check_runtime_invariants: bool = False
    capture_trace: bool = False
    max_p99_latency_us: float = 2000.0


@dataclass(slots=True)
class MarketState:
    ts: int
    fundamental_ticks: int
    regime: str = "normal"
    liquidity_mult: float = 1.0
    last_jump_ticks: int = 0
    drift_ticks: float = 0.0


@dataclass(slots=True)
class AgentReport:
    agent_id: str
    kind: str
    pnl_total_ticks: float
    pnl_realized_ticks: float
    pnl_unrealized_ticks: float
    inventory: int
    max_drawdown_ticks: float
    fill_ratio: float
    maker_fill_ratio: float
    total_volume: int
    adverse_fills_count: int
    latency_p50_us: float
    latency_p95_us: float
    latency_p99_us: float
    sharpe_per_step: float
    inventory_std: float


@dataclass(slots=True)
class SimulationResult:
    mode: str
    scenario: str
    seed: int
    steps: int
    final_mid_ticks: Optional[float]
    final_fundamental_ticks: int
    last_trade_price_ticks: Optional[int]
    book_snapshot: dict
    agents: List[Dict[str, object]]
    summary: Dict[str, object]
    trace: Optional[Dict[str, Any]] = None


class SimAgent:
    agent_id: str
    kind: str

    def step(self, sim: "MarketSimulator") -> None:
        raise NotImplementedError


def _clip_price(price: int, tick_size: int) -> int:
    return max(tick_size, int(price))


class NoiseFlowAgent(SimAgent):
    """Symmetric Poisson arrivals of limit and market orders around latent fundamental."""

    def __init__(self, agent_id: str, cfg: ScenarioConfig, rng: np.random.Generator) -> None:
        self.agent_id = agent_id
        self.kind = "noise_flow"
        self.cfg = cfg
        self.rng = rng

    def step(self, sim: "MarketSimulator") -> None:
        lam = max(0.0, float(self.cfg.noise_arrival_rate) * float(sim.state.liquidity_mult))
        n = int(self.rng.poisson(lam))
        for _ in range(n):
            side = Side.BUY if float(self.rng.random()) < 0.5 else Side.SELL
            qty = int(self.rng.integers(self.cfg.noise_size_min, self.cfg.noise_size_max + 1))
            qty = max(1, qty)
            is_market = float(self.rng.random()) < self.cfg.noise_market_prob
            if is_market:
                sim.submit_market(agent_id=self.agent_id, side=side, qty=qty)
            else:
                offset = int(self.rng.integers(self.cfg.noise_limit_offset_min, self.cfg.noise_limit_offset_max + 1))
                anchor = sim.state.fundamental_ticks
                # small symmetric noise around fundamental
                jitter = int(self.rng.integers(-1, 2))
                if side == Side.BUY:
                    price = anchor - offset * self.cfg.tick_size + jitter
                else:
                    price = anchor + offset * self.cfg.tick_size + jitter
                sim.submit_limit(agent_id=self.agent_id, side=side, price_ticks=_clip_price(price, self.cfg.tick_size), qty=qty)


class InformedToxicAgent(SimAgent):
    """Observes latent fundamental drift/jumps early and sweeps stale liquidity."""

    def __init__(self, agent_id: str, cfg: ScenarioConfig, rng: np.random.Generator) -> None:
        self.agent_id = agent_id
        self.kind = "informed_toxic"
        self.cfg = cfg
        self.rng = rng

    def step(self, sim: "MarketSimulator") -> None:
        if not self.cfg.informed_enabled:
            return
        if float(self.rng.random()) > self.cfg.informed_prob:
            return
        # Observe "future" fundamental with short lookahead to simulate informational edge.
        lookahead = max(1, int(self.cfg.informed_lookahead))
        future = sim.peek_fundamental(lookahead)
        snap = sim.book.snapshot(sim.state.ts, depth_levels=1)
        best_bid = snap.best_bid
        best_ask = snap.best_ask
        threshold = max(1, int(self.cfg.informed_trigger_ticks))
        qty = int(self.rng.integers(self.cfg.informed_size_min, self.cfg.informed_size_max + 1))
        qty = max(1, qty)

        if best_ask is not None and future >= best_ask + threshold:
            # Fundamental moving up: lift stale asks.
            sim.submit_market(agent_id=self.agent_id, side=Side.BUY, qty=qty)
        elif best_bid is not None and future <= best_bid - threshold:
            # Fundamental moving down: hit stale bids.
            sim.submit_market(agent_id=self.agent_id, side=Side.SELL, qty=qty)
        else:
            # Occasionally place aggressive crossing limit when edge is marginal.
            if best_ask is not None and future > best_ask and float(self.rng.random()) < 0.3:
                sim.submit_limit(agent_id=self.agent_id, side=Side.BUY, price_ticks=best_ask, qty=max(1, qty // 2))
            elif best_bid is not None and future < best_bid and float(self.rng.random()) < 0.3:
                sim.submit_limit(agent_id=self.agent_id, side=Side.SELL, price_ticks=best_bid, qty=max(1, qty // 2))


class SpooferSweeperAgent(SimAgent):
    """Places fleeting spoof layers to distort imbalance, then sweeps opposite side."""

    def __init__(self, agent_id: str, cfg: ScenarioConfig, rng: np.random.Generator) -> None:
        self.agent_id = agent_id
        self.kind = "spoofer_sweeper"
        self.cfg = cfg
        self.rng = rng
        self._spoof_order_ids: List[int] = []
        self._age: int = 0

    def step(self, sim: "MarketSimulator") -> None:
        if not self.cfg.spoof_enabled:
            return
        # Cancel stale spoof orders.
        self._age += 1
        if self._spoof_order_ids and self._age >= self.cfg.spoof_cancel_delay:
            for oid in list(self._spoof_order_ids):
                sim.cancel_order(agent_id=self.agent_id, order_id=oid)
            self._spoof_order_ids.clear()
            self._age = 0

        if float(self.rng.random()) > self.cfg.spoof_prob:
            return

        snap = sim.book.snapshot(sim.state.ts, depth_levels=1)
        mid = snap.mid_price_ticks
        if mid is None:
            mid = float(sim.state.fundamental_ticks)
        mid_i = int(round(mid))
        # Choose spoof side (fake pressure) and sweep side (true aggressive side).
        spoof_side = Side.BUY if float(self.rng.random()) < 0.5 else Side.SELL
        sweep_side = Side.opposite(spoof_side)

        # Place large fleeting layers on spoof side away from touch.
        for level in range(1, max(1, int(self.cfg.spoof_depth)) + 1):
            if spoof_side == Side.BUY:
                px = _clip_price(mid_i - (level + 1) * self.cfg.tick_size, self.cfg.tick_size)
            else:
                px = _clip_price(mid_i + (level + 1) * self.cfg.tick_size, self.cfg.tick_size)
            oid = sim.submit_limit(
                agent_id=self.agent_id,
                side=spoof_side,
                price_ticks=px,
                qty=max(1, int(self.cfg.spoof_size)),
                post_only=True,
            )
            if oid is not None:
                self._spoof_order_ids.append(oid)
        self._age = 0

        # Sweep opposite side with smaller aggressive order.
        sweep_qty = max(1, int(self.cfg.spoof_size // 4))
        sim.submit_market(agent_id=self.agent_id, side=sweep_side, qty=sweep_qty)
class MMState:
    def __init__(self) -> None:
        self.active: Dict[str, int] = {}  # side -> order_id
        self.last_quote_ts: int = -10**9


class NaiveSymmetricMM(SimAgent):
    """Fixed symmetric spread around mid-price without inventory/toxicity awareness."""

    def __init__(self, agent_id: str, cfg: ScenarioConfig) -> None:
        self.agent_id = agent_id
        self.kind = "naive_symmetric"
        self.cfg = cfg
        self.state = MMState()
        self.half_spread = 2

    def step(self, sim: "MarketSimulator") -> None:
        if (sim.state.ts - self.state.last_quote_ts) < self.cfg.quote_interval:
            return
        snap = sim.book.snapshot(sim.state.ts, depth_levels=3)
        mid = snap.mid_price_ticks
        if mid is None:
            mid = float(sim.state.fundamental_ticks)
        mid_i = int(round(mid))
        bid = _clip_price(mid_i - self.half_spread * self.cfg.tick_size, self.cfg.tick_size)
        ask = _clip_price(mid_i + self.half_spread * self.cfg.tick_size, self.cfg.tick_size)
        if ask <= bid:
            ask = bid + self.cfg.tick_size
        sim.replace_quote(self.agent_id, self.state, Side.BUY, bid, max(1, self.cfg.lot_size), post_only=True)
        sim.replace_quote(self.agent_id, self.state, Side.SELL, ask, max(1, self.cfg.lot_size), post_only=True)
        self.state.last_quote_ts = sim.state.ts


class InventoryOnlyMM(SimAgent):
    """Inventory-skewed quoting without toxicity detection (ablation baseline)."""

    def __init__(self, agent_id: str, cfg: ScenarioConfig) -> None:
        self.agent_id = agent_id
        self.kind = "inventory_only"
        self.cfg = cfg
        self.state = MMState()
        self.base_half_spread = 2
        self.skew_ticks_per_unit = 0.15

    def step(self, sim: "MarketSimulator") -> None:
        if (sim.state.ts - self.state.last_quote_ts) < self.cfg.quote_interval:
            return
        snap = sim.book.snapshot(sim.state.ts, depth_levels=3)
        mid = snap.mid_price_ticks
        if mid is None:
            mid = float(sim.state.fundamental_ticks)
        mid_i = int(round(mid))
        inv = sim.ledger.ensure_agent(self.agent_id).inventory
        inv_norm = max(-1.0, min(1.0, inv / max(1.0, float(self.cfg.max_inventory))))
        skew = inv_norm * self.skew_ticks_per_unit * self.cfg.max_inventory
        reservation = mid_i - skew
        half = self.base_half_spread * self.cfg.tick_size
        bid = _clip_price(int(math.floor(reservation - half)), self.cfg.tick_size)
        ask = _clip_price(int(math.ceil(reservation + half)), self.cfg.tick_size)
        if ask <= bid:
            ask = bid + self.cfg.tick_size

        max_q = max(1, min(self.cfg.max_order_qty, 5))
        bid_qty = max(1, int(round(max_q * max(0.2, 1.0 - max(0.0, inv_norm)))))
        ask_qty = max(1, int(round(max_q * max(0.2, 1.0 - max(0.0, -inv_norm)))))
        if inv >= self.cfg.max_inventory:
            bid_qty = 0
        if inv <= -self.cfg.max_inventory:
            ask_qty = 0

        if bid_qty > 0:
            sim.replace_quote(self.agent_id, self.state, Side.BUY, bid, bid_qty, post_only=True)
        else:
            sim.cancel_quote_side(self.agent_id, self.state, Side.BUY)
        if ask_qty > 0:
            sim.replace_quote(self.agent_id, self.state, Side.SELL, ask, ask_qty, post_only=True)
        else:
            sim.cancel_quote_side(self.agent_id, self.state, Side.SELL)
        self.state.last_quote_ts = sim.state.ts


class AdaptiveMM(SimAgent):
    """AdversarialMarketMaker + toxicity + risk guard (full agent)."""

    def __init__(self, agent_id: str, cfg: ScenarioConfig) -> None:
        self.agent_id = agent_id
        self.kind = "adaptive_mm"
        self.cfg = cfg
        self.state = MMState()
        self.features = StreamingMarketFeatures(FeatureConfig())
        self.toxicity = ToxicityEstimator(ToxicityConfig())
        self.quoter = AdversarialMarketMaker(
            QuoteConfig(
                base_half_spread_ticks=1,
                min_half_spread_ticks=1,
                max_half_spread_ticks=max(20, 40 * self.cfg.tick_size),
                gamma=0.08,
                gamma_toxicity_scale=1.2,
                horizon=1.0,
                vol_floor_ticks=0.0,  # adaptive structural floor in quoter
                k_vol=0.6,
                k_tox=1.2,
                spread_scale=4.0,
                min_quote_qty=1,
                max_quote_qty=max(1, self.cfg.max_order_qty),
                max_inventory=max(1, self.cfg.max_inventory),
                price_hysteresis_ticks=1,
                size_hysteresis=1,
                tick_size=self.cfg.tick_size,
                post_only=True,
            )
        )
        self.risk = RiskGuard(
            RiskLimits(
                max_inventory=max(1, self.cfg.max_inventory),
                max_order_qty=max(1, self.cfg.max_order_qty),
                max_open_exposure=max(1, self.cfg.max_inventory),
                max_drawdown_ticks=10_000.0,
                price_collar_ticks=max(20, 50 * self.cfg.tick_size),
                min_price_ticks=self.cfg.tick_size,
            )
        )

    def observe_fill(self, *, ts: int, side: str, price_ticks: int, qty: int, mid_price_ticks: float) -> None:
        self.toxicity.note_own_fill(timestamp=ts, side=side, fill_price_ticks=price_ticks, qty=qty, mid_price_ticks=mid_price_ticks)

    def step(self, sim: "MarketSimulator") -> None:
        if (sim.state.ts - self.state.last_quote_ts) < self.cfg.quote_interval:
            return
        t0 = sim.perf_now_ns()
        snap = sim.book.snapshot(sim.state.ts, depth_levels=5)
        trade_count, trade_qty, buy_qty, sell_qty = sim.recent_trade_stats()
        fs = self.features.update(snap, trade_count=trade_count, trade_qty=trade_qty)
        tox = self.toxicity.update(
            timestamp=sim.state.ts,
            mid_price_ticks=fs.mid_price_ticks,
            bid_qty=snap.bid_qty,
            ask_qty=snap.ask_qty,
            trade_count=trade_count,
            trade_qty=trade_qty,
            aggressive_buy_qty=buy_qty,
            aggressive_sell_qty=sell_qty,
            cancellations=sim.recent_cancellations(),
            new_orders=sim.recent_new_orders(),
            return_shock_z=fs.return_zscore,
        )

        inv = sim.ledger.ensure_agent(self.agent_id).inventory
        decision = self.quoter.compute_quotes(timestamp=sim.state.ts, features=fs, position=inv, toxicity=tox)
        actions: List[QuoteAction] = []
        if decision.bid is not None:
            actions.append(QuoteAction(side=Side.BUY, price_ticks=decision.bid.price_ticks, qty=decision.bid.qty, post_only=decision.bid.post_only))
        if decision.ask is not None:
            actions.append(QuoteAction(side=Side.SELL, price_ticks=decision.ask.price_ticks, qty=decision.ask.qty, post_only=decision.ask.post_only))

        pending_buy = sim.ledger.ensure_agent(self.agent_id).open_bid_qty
        pending_sell = sim.ledger.ensure_agent(self.agent_id).open_ask_qty
        drawdown = sim.ledger.ensure_agent(self.agent_id).max_drawdown_ticks
        risk = self.risk.filter_actions(
            actions,
            inventory=inv,
            pending_buy_qty=pending_buy,
            pending_sell_qty=pending_sell,
            mid_price_ticks=fs.mid_price_ticks,
            drawdown_ticks=drawdown,
            toxicity_score=float(getattr(tox, "toxicity_score", 0.0)),
            adverse_markout=float(getattr(tox, "adverse_markout", 0.0)),
            markout_ewma_ticks=float(getattr(tox, "markout_ewma_ticks", 0.0)),
        )
        allowed = {a.side: a for a in risk.actions}
        if Side.BUY in allowed:
            a = allowed[Side.BUY]
            sim.replace_quote(self.agent_id, self.state, Side.BUY, a.price_ticks, a.qty, post_only=a.post_only)
        else:
            sim.cancel_quote_side(self.agent_id, self.state, Side.BUY)
        if Side.SELL in allowed:
            a = allowed[Side.SELL]
            sim.replace_quote(self.agent_id, self.state, Side.SELL, a.price_ticks, a.qty, post_only=a.post_only)
        else:
            sim.cancel_quote_side(self.agent_id, self.state, Side.SELL)

        sim.ledger.record_decision_latency(self.agent_id, max(0, sim.perf_now_ns() - t0))
        self.state.last_quote_ts = sim.state.ts
class MarketSimulator:
    """Deterministic event-driven simulator for stress and tournament modes."""

    def __init__(self, config: ScenarioConfig) -> None:
        self.cfg = config
        self.rng = np.random.default_rng(int(config.seed))
        self.book = OrderBook()
        self.ledger = Ledger()
        self.state = MarketState(ts=0, fundamental_ticks=int(config.initial_mid_ticks), regime="normal", liquidity_mult=1.0)
        self._vol_driver = VolatilityShockDriver(config, self.rng)
        self._next_order_id = 1
        self._step_trades: List[tuple[int, str, int]] = []  # (qty, taker_side, price)
        self._step_cancellations = 0
        self._step_new_orders = 0
        self._last_mid: float = float(config.initial_mid_ticks)
        self._cancel_index: Dict[int, str] = {}  # order_id -> owner
        self.agents: List[SimAgent] = []
        self._mm_agents: Dict[str, AdaptiveMM] = {}
        self._logical_ns: int = 0
        self._trace: Dict[str, Any] = {
            "fills": [],
            "inventory": {},  # agent_id -> [inventory per recorded step]
            "marks": [],
            "equity": {},  # agent_id -> [equity per recorded step]
        }

    def perf_now_ns(self) -> int:
        # Deterministic logical clock for latency telemetry.
        self._logical_ns += 1000
        return self._logical_ns

    def _alloc_order_id(self) -> int:
        oid = self._next_order_id
        self._next_order_id += 1
        return oid

    def _record_order(self, agent_id: str, order: Order, *, quoted_spread_ticks: Optional[int] = None) -> None:
        self._step_new_orders += 1
        if quoted_spread_ticks is None:
            s = self.book.spread_ticks()
            quoted_spread_ticks = int(s) if s is not None else None
        self.ledger.record_order_submission(timestamp=self.state.ts, agent_id=agent_id, order=order, quoted_spread_ticks=quoted_spread_ticks)
        if order.status in ("OPEN", "PARTIALLY_FILLED"):
            self._cancel_index[order.order_id] = agent_id

    def _handle_fills(self, fills) -> None:
        for fill in fills:
            self._step_trades.append((int(fill.qty), fill.taker_side, int(fill.price_ticks)))
            maker_order = self.book.get_order(fill.maker_order_id)
            taker_order = self.book.get_order(fill.taker_order_id)
            ref_mid = self.book.mid_price_ticks()
            self.ledger.on_fill(fill=fill, maker_order=maker_order, taker_order=taker_order, reference_mid_ticks=ref_mid)
            if self.cfg.capture_trace:
                self._trace["fills"].append(
                    {
                        "ts": self.state.ts,
                        "trade_id": int(fill.trade_id),
                        "price_ticks": int(fill.price_ticks),
                        "qty": int(fill.qty),
                        "maker_agent_id": fill.maker_agent_id,
                        "taker_agent_id": fill.taker_agent_id,
                        "taker_side": fill.taker_side,
                        "maker_order_id": int(fill.maker_order_id),
                        "taker_order_id": int(fill.taker_order_id),
                    }
                )
            # Notify adaptive MM for markout tracking.
            mm = self._mm_agents.get(fill.maker_agent_id)
            if mm is not None and ref_mid is not None:
                maker_side = Side.SELL if fill.taker_side == Side.BUY else Side.BUY
                mm.observe_fill(ts=self.state.ts, side=maker_side, price_ticks=fill.price_ticks, qty=fill.qty, mid_price_ticks=float(ref_mid))
            if maker_order is None:
                self._cancel_index.pop(fill.maker_order_id, None)
            if taker_order is None:
                self._cancel_index.pop(fill.taker_order_id, None)

    def _update_fundamental(self) -> None:
        self._vol_driver.step(self.state)

    def submit_limit(self, *, agent_id: str, side: str, price_ticks: int, qty: int, post_only: bool = False) -> Optional[int]:
        oid = self._alloc_order_id()
        order, fills = self.book.place_limit(
            order_id=oid,
            agent_id=agent_id,
            side=side,
            price_ticks=_clip_price(int(price_ticks), self.cfg.tick_size),
            qty=max(1, int(qty)),
            timestamp=self.state.ts,
            post_only=post_only,
        )
        self._check_order_invariants(order)
        self._record_order(agent_id, order)
        self._handle_fills(fills)
        if order.status in ("OPEN", "PARTIALLY_FILLED"):
            return oid
        self._cancel_index.pop(oid, None)
        return None

    def submit_market(self, *, agent_id: str, side: str, qty: int) -> None:
        oid = self._alloc_order_id()
        order, fills = self.book.place_market(
            order_id=oid,
            agent_id=agent_id,
            side=side,
            qty=max(1, int(qty)),
            timestamp=self.state.ts,
        )
        self._check_order_invariants(order)
        self._record_order(agent_id, order)
        self._handle_fills(fills)

    def cancel_order(self, *, agent_id: str, order_id: int) -> None:
        order = self.book.cancel(order_id)
        if order is None:
            return
        self.ledger.record_cancel(timestamp=self.state.ts, order=order)
        self._cancel_index.pop(order_id, None)
        self._step_cancellations += 1

    def cancel_quote_side(self, agent_id: str, mm_state: MMState, side: str) -> None:
        oid = mm_state.active.get(side)
        if oid is None:
            return
        self.cancel_order(agent_id=agent_id, order_id=oid)
        mm_state.active.pop(side, None)

    def replace_quote(self, agent_id: str, mm_state: MMState, side: str, price_ticks: int, qty: int, *, post_only: bool = True) -> None:
        qty = max(1, int(qty))
        price_ticks = int(price_ticks)
        if self.cfg.check_runtime_invariants:
            check_positive_integer_order(price_ticks, qty, context=f"quote:{agent_id}:{side}")
        existing_id = mm_state.active.get(side)
        existing = None
        if existing_id is not None:
            existing = self.book.get_order(existing_id)
            if existing is None or existing.status not in ("OPEN", "PARTIALLY_FILLED"):
                mm_state.active.pop(side, None)
                existing = None
                existing_id = None

        # Enforce hard inventory/exposure ceiling for all quoting agents.
        st = self.ledger.ensure_agent(agent_id)
        pending_same = st.open_bid_qty if side == Side.BUY else st.open_ask_qty
        existing_remaining = existing.remaining if (existing is not None and existing.side == side) else 0
        pending_other_side = pending_same - existing_remaining
        if pending_other_side < 0:
            pending_other_side = 0
        if side == Side.BUY:
            projected = st.inventory + pending_other_side + qty
        else:
            projected = (-st.inventory) + pending_other_side + qty
        if projected > self.cfg.max_inventory:
            allowed = self.cfg.max_inventory - (st.inventory + pending_other_side if side == Side.BUY else (-st.inventory) + pending_other_side)
            if allowed <= 0:
                if existing_id is not None:
                    self.cancel_order(agent_id=agent_id, order_id=existing_id)
                    mm_state.active.pop(side, None)
                return
            qty = int(allowed)

        if existing_id is not None and existing is not None:
            # Hysteresis already decided by strategy; only replace when changed.
            if existing.price_ticks == price_ticks and existing.remaining == qty and existing.post_only == bool(post_only):
                return
            already_filled = existing.qty - existing.remaining
            desired_total = already_filled + qty  # keep fills, target `qty` remaining
            # Replace on price/post_only change or when total size must increase (loses priority).
            # Amend in place only for same-price/flag size decrease.
            if (
                existing.price_ticks != price_ticks
                or bool(existing.post_only) != bool(post_only)
                or desired_total > existing.qty
            ):
                self.cancel_order(agent_id=agent_id, order_id=existing_id)
                mm_state.active.pop(side, None)
            else:
                amended, fills = self.book.amend(existing_id, new_qty=desired_total, timestamp=self.state.ts)
                if amended is not None:
                    if self.cfg.check_runtime_invariants:
                        check_positive_integer_order(amended.price_ticks, amended.qty, context=f"amend:{agent_id}:{side}")
                    self.ledger.record_order_update(timestamp=self.state.ts, order=amended)
                    self._handle_fills(fills)
                    if amended.status in ("OPEN", "PARTIALLY_FILLED"):
                        mm_state.active[side] = amended.order_id
                        return
                mm_state.active.pop(side, None)

        new_id = self.submit_limit(agent_id=agent_id, side=side, price_ticks=price_ticks, qty=qty, post_only=post_only)
        if new_id is not None:
            mm_state.active[side] = new_id

    def recent_trade_stats(self) -> tuple[int, int, int, int]:
        count = len(self._step_trades)
        qty = sum(t[0] for t in self._step_trades)
        buy_qty = sum(t[0] for t in self._step_trades if t[1] == Side.BUY)
        sell_qty = sum(t[0] for t in self._step_trades if t[1] == Side.SELL)
        return count, qty, buy_qty, sell_qty

    def recent_cancellations(self) -> int:
        return self._step_cancellations

    def recent_new_orders(self) -> int:
        return self._step_new_orders

    def _sample_jump(self) -> int:
        if float(self.rng.random()) >= self.cfg.jump_prob:
            return 0
        mag = int(self.rng.integers(self.cfg.jump_size_min, self.cfg.jump_size_max + 1))
        sign = -1 if float(self.rng.random()) < 0.5 else 1
        return sign * mag

    def peek_fundamental(self, horizon: int) -> int:
        # Causal approximation for informed agent: expected drift over horizon plus no random jump.
        # This gives an informational edge without looking at realized future random draws.
        drift = self.state.drift_ticks * horizon
        return int(round(self.state.fundamental_ticks + drift))

    def _record_step_metrics(self, mark_i: int) -> None:
        for aid in list(self.ledger.agents.keys()):
            self.ledger.set_mark(aid, mark_i)
            snap = self.ledger.record_step(aid, mark_price_ticks=mark_i)
            if self.cfg.capture_trace:
                self._trace["inventory"].setdefault(aid, []).append(int(snap["inventory"]))
                self._trace["equity"].setdefault(aid, []).append(float(snap["equity_ticks"]))
        if self.cfg.capture_trace:
            self._trace["marks"].append(int(mark_i))

    def _check_runtime_invariants(self, *, mark_i: int) -> None:
        # INV-1: no crossed top-of-book.
        snap = self.book.snapshot(self.state.ts, depth_levels=5)
        validate_snapshot(snap)
        check_no_crossed_quotes(snap.best_bid, snap.best_ask, context=f"ts={self.state.ts}")

        # INV-2: hard inventory ceiling for all MM agents.
        for agent in self.agents:
            if agent.kind not in {"naive_symmetric", "inventory_only", "adaptive_mm"}:
                continue
            st = self.ledger.ensure_agent(agent.agent_id)
            check_hard_inventory_ceiling(
                inventory=st.inventory,
                open_bid_qty=st.open_bid_qty,
                open_ask_qty=st.open_ask_qty,
                max_inventory=self.cfg.max_inventory,
                context=f"ts={self.state.ts} agent={agent.agent_id}",
            )

        # INV-3: no NaN/Inf in ledger-visible agent state.
        for aid, st in self.ledger.agents.items():
            check_finite_mapping(
                {
                    "cash_ticks": st.cash_ticks,
                    "inventory": st.inventory,
                    "realized_pnl_ticks": st.realized_pnl_ticks,
                    "unrealized_pnl_ticks": st.unrealized_pnl_ticks,
                    "total_pnl_ticks": st.total_pnl_ticks,
                    "peak_pnl_ticks": st.peak_pnl_ticks,
                    "max_drawdown_ticks": st.max_drawdown_ticks,
                    "open_bid_qty": st.open_bid_qty,
                    "open_ask_qty": st.open_ask_qty,
                    "pending_open_orders": st.pending_open_orders,
                },
                context=f"ledger.{aid}",
            )

        # INV-4: zero-sum conservation across all agents (internal exchange only).
        cash = {aid: st.cash_ticks for aid, st in self.ledger.agents.items()}
        inv = {aid: st.inventory for aid, st in self.ledger.agents.items()}
        check_value_conservation(
            cash_by_agent=cash,
            inventory_by_agent=inv,
            mark_price_ticks=mark_i,
            initial_total_cash_ticks=0,
            context=f"ts={self.state.ts}",
        )

    def _check_order_invariants(self, order: Order) -> None:
        if self.cfg.check_runtime_invariants:
            check_positive_integer_order(order.price_ticks, order.qty, context=f"order:{order.order_id}")


    def _seed_book(self) -> None:
        mid = self.state.fundamental_ticks
        for i in range(1, 6):
            self.submit_limit(agent_id="seed", side=Side.BUY, price_ticks=mid - i * self.cfg.tick_size, qty=max(1, self.cfg.lot_size))
            self.submit_limit(agent_id="seed", side=Side.SELL, price_ticks=mid + i * self.cfg.tick_size, qty=max(1, self.cfg.lot_size))

    def _build_agents(self) -> None:
        self.agents = []
        self.agents.append(NoiseFlowAgent("noise", self.cfg, self.rng))
        if self.cfg.informed_enabled:
            self.agents.append(InformedToxicAgent("informed", self.cfg, self.rng))
        if self.cfg.spoof_enabled:
            self.agents.append(SpooferSweeperAgent("spoofer", self.cfg, self.rng))
        if self.cfg.include_naive_mm:
            self.agents.append(NaiveSymmetricMM("mm_naive", self.cfg))
        if self.cfg.include_inventory_mm:
            self.agents.append(InventoryOnlyMM("mm_inventory", self.cfg))
        if self.cfg.include_adaptive_mm:
            adaptive = AdaptiveMM("mm_adaptive", self.cfg)
            self.agents.append(adaptive)
            self._mm_agents[adaptive.agent_id] = adaptive
        # Ensure ledger accounts exist.
        for a in ["seed", "noise", "informed", "spoofer", "mm_naive", "mm_inventory", "mm_adaptive"]:
            self.ledger.ensure_agent(a)

    def run(self, *, mode: str) -> SimulationResult:
        self._build_agents()
        self._seed_book()
        # Initial marks.
        mark = self.book.mid_price_ticks() or float(self.state.fundamental_ticks)
        mark_i = int(round(mark))
        self._record_step_metrics(mark_i)
        if self.cfg.check_runtime_invariants:
            self._check_runtime_invariants(mark_i=mark_i)

        for _ in range(self.cfg.steps):
            self.state.ts += 1
            self._step_trades.clear()
            self._step_cancellations = 0
            self._step_new_orders = 0
            self._update_fundamental()
            # Event order is deterministic by agent list order.
            for agent in self.agents:
                agent.step(self)

            snap = self.book.snapshot(self.state.ts, depth_levels=5)
            validate_snapshot(snap)
            mid = snap.mid_price_ticks if snap.mid_price_ticks is not None else self._last_mid
            self._last_mid = float(mid)
            mark_i = int(round(float(mid)))
            self._record_step_metrics(mark_i)
            if self.cfg.check_runtime_invariants:
                self._check_runtime_invariants(mark_i=mark_i)

        final_snap = self.book.snapshot(self.state.ts, depth_levels=5)
        validate_snapshot(final_snap)
        final_mid = final_snap.mid_price_ticks
        final_mark = int(round(final_mid)) if final_mid is not None else self.state.fundamental_ticks
        agents_out: List[Dict[str, object]] = []
        mm_ids = [a.agent_id for a in self.agents if a.kind in {"naive_symmetric", "inventory_only", "adaptive_mm"}]
        for aid in mm_ids:
            s = self.ledger.snapshot(aid, final_mark)
            summary = self.ledger.summary(aid, mark_price_ticks=final_mark)
            if self.cfg.check_runtime_invariants:
                check_finite_mapping(s, context=f"snapshot.{aid}")
                check_finite_mapping(summary, context=f"summary.{aid}")
                check_latency_bound(float(summary["latency_us"]["p99"]), max_p99_us=self.cfg.max_p99_latency_us, context=aid)
            agents_out.append(
                {
                    "agent_id": aid,
                    "kind": next((a.kind for a in self.agents if a.agent_id == aid), "unknown"),
                    "pnl_total_ticks": float(s["total_pnl_ticks"]),
                    "pnl_realized_ticks": float(s["realized_pnl_ticks"]),
                    "pnl_unrealized_ticks": float(s["unrealized_pnl_ticks"]),
                    "inventory": int(s["inventory"]),
                    "max_drawdown_ticks": float(s["max_drawdown_ticks"]),
                    "fill_ratio": float(s["fill_ratio"]),
                    "maker_fill_ratio": float(s["maker_fill_ratio"]),
                    "total_volume": int(s["total_volume"]),
                    "adverse_fills_count": int(s["adverse_fills_count"]),
                    "avg_realized_spread_ticks": float(s["avg_realized_spread_ticks"]) if s.get("avg_realized_spread_ticks") is not None else 0.0,
                    "avg_quoted_spread_ticks": float(s["avg_quoted_spread_ticks"]) if s.get("avg_quoted_spread_ticks") is not None else 0.0,
                    "avg_post_fill_adverse_markout_ticks": float(s["avg_post_fill_adverse_markout_ticks"]) if s.get("avg_post_fill_adverse_markout_ticks") is not None else 0.0,
                    "latency_p50_us": float(summary["latency_us"]["p50"]),
                    "latency_p95_us": float(summary["latency_us"]["p95"]),
                    "latency_p99_us": float(summary["latency_us"]["p99"]),
                    "sharpe_per_step": float(summary["sharpe_ratio"]),
                    "inventory_std": float(summary["inventory_std"]),
                }
            )

        # Deterministic summary
        best = max(agents_out, key=lambda x: (x["pnl_total_ticks"], -x["max_drawdown_ticks"])) if agents_out else None
        summary = {
            "scenario": self.cfg.name,
            "seed": self.cfg.seed,
            "steps": self.cfg.steps,
            "mm_agents": [a["agent_id"] for a in agents_out],
            "winner": best["agent_id"] if best else None,
            "winner_pnl_total_ticks": best["pnl_total_ticks"] if best else None,
        }
        trace = self._trace if self.cfg.capture_trace else None
        result = SimulationResult(
            mode=mode,
            scenario=self.cfg.name,
            seed=self.cfg.seed,
            steps=self.cfg.steps,
            final_mid_ticks=final_mid,
            final_fundamental_ticks=self.state.fundamental_ticks,
            last_trade_price_ticks=self.book.last_trade_price_ticks,
            book_snapshot={
                "best_bid": final_snap.best_bid,
                "best_ask": final_snap.best_ask,
                "spread_ticks": final_snap.spread_ticks,
                "mid_price_ticks": final_snap.mid_price_ticks,
                "micro_price_ticks": final_snap.micro_price_ticks,
            },
            agents=agents_out,
            summary=summary,
            trace=trace,
        )
        if self.cfg.check_runtime_invariants:
            check_finite_mapping(asdict(result), context="simulation_result")
        return result


def scenario_config(name: str, *, seed: int = 7, steps: Optional[int] = None) -> ScenarioConfig:
    name = name.lower()
    base = ScenarioConfig(name=name, seed=seed)
    if name == "calm":
        base.steps = 400 if steps is None else steps
        base.vol_sigma_ticks = 0.5
        base.jump_prob = 0.002
        base.noise_arrival_rate = 1.0
    elif name == "high_vol":
        base.steps = 600 if steps is None else steps
        base.vol_sigma_ticks = 2.5
        base.jump_prob = 0.02
        base.jump_size_min = 5
        base.jump_size_max = 20
        base.noise_arrival_rate = 1.2
        base.regime_shift_prob = 0.01
    elif name == "toxic_informed":
        base.steps = 600 if steps is None else steps
        base.vol_sigma_ticks = 1.2
        base.jump_prob = 0.01
        base.informed_enabled = True
        base.informed_prob = 0.35
        base.informed_lookahead = 2
        base.informed_trigger_ticks = 1
        base.noise_arrival_rate = 1.0
    elif name == "spoof_and_sweep":
        base.steps = 600 if steps is None else steps
        base.vol_sigma_ticks = 1.4
        base.jump_prob = 0.015
        base.jump_size_min = 8
        base.jump_size_max = 30
        base.spoof_enabled = True
        base.spoof_prob = 0.30
        base.spoof_size = 30
        base.spoof_depth = 3
        base.informed_enabled = True
        base.informed_prob = 0.20
        base.informed_lookahead = 2
        base.informed_trigger_ticks = 1
        base.noise_arrival_rate = 0.9
    elif name == "flash_crash":
        base.steps = 800 if steps is None else steps
        base.vol_sigma_ticks = 2.0
        base.jump_prob = 0.03
        base.jump_size_min = 15
        base.jump_size_max = 60
        base.regime_shift_prob = 0.02
        base.liquidity_drought_prob = 0.05
        base.liquidity_drought_mult = 0.2
        base.informed_enabled = True
        base.informed_prob = 0.25
        base.noise_arrival_rate = 0.8
    elif name == "tournament_mixed":
        base.steps = 800 if steps is None else steps
        base.vol_sigma_ticks = 1.5
        base.jump_prob = 0.015
        base.regime_shift_prob = 0.015
        base.liquidity_drought_prob = 0.03
        base.informed_enabled = True
        base.informed_prob = 0.20
        base.spoof_enabled = True
        base.spoof_prob = 0.12
        base.noise_arrival_rate = 1.1
    else:
        raise ValueError(f"unknown scenario: {name}")
    if steps is not None:
        base.steps = int(steps)
    return base


def run_scenario(name: str, *, seed: int = 7, steps: Optional[int] = None, mode: Optional[str] = None) -> SimulationResult:
    cfg = scenario_config(name, seed=seed, steps=steps)
    sim = MarketSimulator(cfg)
    return sim.run(mode=mode or name)


def run_benchmark(*, seed: int = 7, steps: Optional[int] = None) -> Dict[str, object]:
    scenarios = ["calm", "high_vol", "toxic_informed", "spoof_and_sweep"]
    results = []
    for s in scenarios:
        res = run_scenario(s, seed=seed, steps=steps, mode="benchmark")
        results.append(asdict(res))
    # Aggregate winner counts by agent
    wins: Dict[str, int] = {}
    for r in results:
        w = r["summary"]["winner"]
        if w:
            wins[w] = wins.get(w, 0) + 1
    return {
        "mode": "benchmark",
        "seed": seed,
        "scenarios": results,
        "winner_counts": wins,
    }


# Backward-compatible simple API used by earlier smoke tests.
def run_synthetic_sim(config) -> SimulationResult:  # type: ignore[no-untyped-def]
    name = getattr(config, "name", "calm")
    seed = int(getattr(config, "seed", 7))
    steps = int(getattr(config, "steps", 200))
    return run_scenario(name, seed=seed, steps=steps, mode="sample")

class VolatilityShockDriver:
    """Injects regime shifts, liquidity droughts, and jump-diffusion bursts.

    The driver mutates MarketState deterministically given the simulator RNG.
    """

    def __init__(self, cfg: ScenarioConfig, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng

    def step(self, state: MarketState) -> None:
        # Regime shifts alter drift/volatility/liquidity.
        if float(self.rng.random()) < self.cfg.regime_shift_prob:
            state.regime = str(self.rng.choice(["normal", "volatile", "drift_up", "drift_down", "drought"]))

        if state.regime == "volatile":
            vol = self.cfg.vol_sigma_ticks * 2.5
            drift = 0.0
            state.liquidity_mult = 0.7
        elif state.regime == "drift_up":
            vol = self.cfg.vol_sigma_ticks
            drift = 0.4
            state.liquidity_mult = 0.9
        elif state.regime == "drift_down":
            vol = self.cfg.vol_sigma_ticks
            drift = -0.4
            state.liquidity_mult = 0.9
        elif state.regime == "drought":
            vol = self.cfg.vol_sigma_ticks * 0.5
            drift = 0.0
            state.liquidity_mult = self.cfg.liquidity_drought_mult
        else:
            vol = self.cfg.vol_sigma_ticks
            drift = 0.0
            state.liquidity_mult = 1.0

        if float(self.rng.random()) < self.cfg.liquidity_drought_prob:
            state.liquidity_mult *= self.cfg.liquidity_drought_mult

        jump = 0
        if float(self.rng.random()) < self.cfg.jump_prob:
            mag = int(self.rng.integers(self.cfg.jump_size_min, self.cfg.jump_size_max + 1))
            sign = -1 if float(self.rng.random()) < 0.5 else 1
            jump = sign * mag

        noise = float(self.rng.normal(loc=drift, scale=max(0.0, vol)))
        delta = int(round(noise)) + int(jump)
        state.last_jump_ticks = int(jump)
        state.drift_ticks = float(drift)
        state.fundamental_ticks = _clip_price(state.fundamental_ticks + delta, self.cfg.tick_size)
