from __future__ import annotations

from dataclasses import dataclass, field
from typing import Deque, Dict, Literal, Optional
from collections import deque
import math

from src.engine.order_book import Side


ToxicityRegime = Literal["CALM", "VOLATILE", "TOXIC_FLOW"]


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _safe(value: float, default: float = 0.0) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return default
    return float(value)


@dataclass(slots=True)
class ToxicityConfig:
    flow_alpha: float = 0.10
    sweep_alpha: float = 0.15
    cancel_alpha: float = 0.10
    markout_alpha: float = 0.20
    baseline_alpha: float = 0.05
    vol_alpha: float = 0.05
    markout_horizons: tuple[int, ...] = (1, 5, 20)
    toxic_threshold: float = 0.70
    volatile_threshold: float = 0.45
    eps: float = 1e-12

    def __post_init__(self) -> None:
        for name in ("flow_alpha", "sweep_alpha", "cancel_alpha", "markout_alpha", "baseline_alpha", "vol_alpha"):
            v = float(getattr(self, name))
            if not (0.0 < v <= 1.0):
                raise ValueError(f"{name} must be in (0, 1]")
        if not self.markout_horizons or any(int(h) <= 0 for h in self.markout_horizons):
            raise ValueError("markout_horizons must contain positive ints")
        if not (0.0 < self.volatile_threshold < self.toxic_threshold <= 1.0):
            raise ValueError("invalid toxicity thresholds")
        if self.eps <= 0:
            raise ValueError("eps must be positive")


@dataclass(slots=True)
class ToxicitySnapshot:
    timestamp: int
    toxicity_score: float
    regime: ToxicityRegime
    flow_toxicity: float
    sweep_intensity: float
    cancel_trade_ratio_spike: float
    adverse_markout: float
    adverse_selection_premium_ticks: float
    recommended_half_spread_widen_ticks: float
    return_shock_z: float
    realized_spread_ewma_ticks: float = 0.0
    fill_realized_spread_ewma_ticks: float = 0.0
    markout_ewma_ticks: float = 0.0
    depth_depletion: float = 0.0


@dataclass(slots=True)
class _PendingMarkout:
    ts: int
    side: str
    fill_mid: float
    fill_price: float
    qty: int
    horizons: tuple[int, ...]
    remaining: set[int]


class ToxicityEstimator:
    """Causal toxicity/adverse-selection estimator.

    Produces a continuous score in [0, 1] from:
    - signed order-flow imbalance burst (VPIN-style rolling imbalance),
    - sweep intensity (aggressive volume vs baseline depth),
    - cancellation/trade ratio spike,
    - post-fill adverse markout (mid drift after our fills).
    """

    def __init__(self, config: ToxicityConfig | None = None) -> None:
        self.config = config or ToxicityConfig()
        self._flow_imb_ewma: float = 0.0
        self._sweep_ewma: float = 0.0
        self._cancel_ratio_ewma: float = 0.0
        self._cancel_ratio_var_ewma: float = 0.0
        self._adverse_markout_ewma: float = 0.0
        self._depth_baseline: Optional[float] = None
        self._trade_qty_baseline: Optional[float] = None
        self._ret_var_ewma: float = 0.0
        self._last_mid: float = 0.0
        self._pending: Deque[_PendingMarkout] = deque()
        self._realized_spread_ewma: float = 0.0
        self._fill_realized_spread_ewma: float = 0.0
        self._markout_ewma_ticks: float = 0.0
        self._depth_depletion_ewma: float = 0.0
        self._last: Optional[ToxicitySnapshot] = None

    @property
    def last(self) -> Optional[ToxicitySnapshot]:
        return self._last

    def reset(self) -> None:
        self._flow_imb_ewma = 0.0
        self._sweep_ewma = 0.0
        self._cancel_ratio_ewma = 0.0
        self._cancel_ratio_var_ewma = 0.0
        self._adverse_markout_ewma = 0.0
        self._depth_baseline = None
        self._trade_qty_baseline = None
        self._ret_var_ewma = 0.0
        self._last_mid = 0.0
        self._pending.clear()
        self._realized_spread_ewma = 0.0
        self._fill_realized_spread_ewma = 0.0
        self._markout_ewma_ticks = 0.0
        self._depth_depletion_ewma = 0.0
        self._last = None

    def note_own_fill(self, *, timestamp: int, side: str, fill_price_ticks: int, qty: int, mid_price_ticks: float) -> None:
        if qty <= 0:
            return
        if side not in (Side.BUY, Side.SELL):
            raise ValueError(f"invalid side: {side}")
        mid = _safe(mid_price_ticks, default=float(fill_price_ticks))
        if mid <= 0:
            mid = float(fill_price_ticks)
        # Immediate realized spread from MM perspective (ticks): positive means captured edge at fill.
        if side == Side.BUY:
            immediate = float(mid - float(fill_price_ticks))
        else:
            immediate = float(float(fill_price_ticks) - mid)
        immediate = _clip(immediate, -20.0, 20.0)
        a = self.config.markout_alpha
        alpha_fill = a if immediate < self._fill_realized_spread_ewma else (a * 0.35)
        self._fill_realized_spread_ewma = (1.0 - alpha_fill) * self._fill_realized_spread_ewma + alpha_fill * immediate
        self._pending.append(
            _PendingMarkout(
                ts=int(timestamp),
                side=side,
                fill_mid=float(mid),
                fill_price=float(fill_price_ticks),
                qty=int(qty),
                horizons=tuple(int(h) for h in self.config.markout_horizons),
                remaining=set(int(h) for h in self.config.markout_horizons),
            )
        )

    def _update_markouts(self, *, timestamp: int, mid_price_ticks: float) -> float:
        if not self._pending:
            # Decay stale adverse memory.
            a = self.config.markout_alpha
            self._adverse_markout_ewma = (1.0 - a) * self._adverse_markout_ewma
            self._realized_spread_ewma = (1.0 - a * 0.25) * self._realized_spread_ewma
            self._markout_ewma_ticks = (1.0 - a * 0.25) * self._markout_ewma_ticks
            self._fill_realized_spread_ewma = (1.0 - a * 0.25) * self._fill_realized_spread_ewma
            return self._adverse_markout_ewma
        mid = _safe(mid_price_ticks, self._last_mid)
        if mid <= 0:
            return self._adverse_markout_ewma
        a = self.config.markout_alpha
        eps = self.config.eps
        new_q: Deque[_PendingMarkout] = deque()
        weighted = 0.0
        weight_sum = 0.0
        realized_w = 0.0
        realized_sum = 0.0
        markout_sum = 0.0
        markout_w = 0.0
        for item in self._pending:
            age = int(timestamp) - item.ts
            max_h = max(item.horizons) if item.horizons else 1
            if age <= 0:
                new_q.append(item)
                continue
            # Positive = adverse for the maker after fill.
            if item.side == Side.BUY:
                adverse = (item.fill_mid - mid) / max(abs(item.fill_mid), eps)
            else:
                adverse = (mid - item.fill_mid) / max(abs(item.fill_mid), eps)
            # Scale-free normalization: 10 bps adverse move is a strong signal.
            adverse = _clip(adverse / 0.001, -1.0, 1.0)
            qty_w = max(1.0, float(item.qty))
            weighted += adverse * qty_w
            weight_sum += qty_w
            # Realized spread net of short-horizon markout (ticks): capture minus adverse move.
            if item.side == Side.BUY:
                captured = float(item.fill_mid - item.fill_price)
                adverse_ticks = float(item.fill_mid - mid)
            else:
                captured = float(item.fill_price - item.fill_mid)
                adverse_ticks = float(mid - item.fill_mid)
            markout_sum += adverse_ticks * qty_w
            markout_w += qty_w
            realized_net = (2.0 * captured) - adverse_ticks
            realized_sum += realized_net * qty_w
            realized_w += qty_w
            if age < max_h:
                new_q.append(item)
            # else: horizon elapsed, drop
        self._pending = new_q
        if weight_sum > 0:
            obs = _clip(weighted / weight_sum, -1.0, 1.0)
            # Track adverse side; favorable drift decays the signal.
            target = max(0.0, obs)
            # Fast rise on adverse markout, slower decay.
            alpha = a if target >= self._adverse_markout_ewma else (a * 0.35)
            self._adverse_markout_ewma = (1.0 - alpha) * self._adverse_markout_ewma + alpha * target
        else:
            self._adverse_markout_ewma = (1.0 - a * 0.35) * self._adverse_markout_ewma
        if markout_w > 0:
            obs_markout = _clip(markout_sum / markout_w, -20.0, 20.0)
            alpha_m = a if obs_markout > self._markout_ewma_ticks else (a * 0.35)
            self._markout_ewma_ticks = (1.0 - alpha_m) * self._markout_ewma_ticks + alpha_m * obs_markout
        else:
            self._markout_ewma_ticks = (1.0 - a * 0.25) * self._markout_ewma_ticks
        if realized_w > 0:
            obs_spread = _clip(realized_sum / realized_w, -20.0, 20.0)
            alpha_rs = a if obs_spread < self._realized_spread_ewma else (a * 0.35)
            self._realized_spread_ewma = (1.0 - alpha_rs) * self._realized_spread_ewma + alpha_rs * obs_spread
        else:
            self._realized_spread_ewma = (1.0 - a * 0.25) * self._realized_spread_ewma
        return self._adverse_markout_ewma

    def update(
        self,
        *,
        timestamp: int,
        mid_price_ticks: float,
        bid_qty: int,
        ask_qty: int,
        trade_count: int = 0,
        trade_qty: int = 0,
        aggressive_buy_qty: int = 0,
        aggressive_sell_qty: int = 0,
        cancellations: int = 0,
        new_orders: int = 0,
        return_shock_z: float = 0.0,
    ) -> ToxicitySnapshot:
        if min(trade_count, trade_qty, aggressive_buy_qty, aggressive_sell_qty, cancellations, new_orders) < 0:
            raise ValueError("event counts/quantities must be non-negative")

        mid = _safe(mid_price_ticks, self._last_mid)
        if mid <= 0:
            mid = max(1.0, self._last_mid)

        # Internal causal shock estimate from mid returns (scale-free), blended with provided z-score.
        ret = 0.0
        if self._last_mid > 0 and mid > 0:
            ret = (mid - self._last_mid) / max(self._last_mid, self.config.eps)
        a_v = self.config.vol_alpha
        self._ret_var_ewma = max(0.0, (1.0 - a_v) * self._ret_var_ewma + a_v * (ret * ret))
        ret_std = math.sqrt(self._ret_var_ewma)
        internal_z = abs(ret) / max(ret_std, self.config.eps) if ret_std > 0 else 0.0
        shock = _clip(max(abs(_safe(return_shock_z, 0.0)) / 5.0, internal_z / 5.0), 0.0, 1.0)
        self._last_mid = mid

        # (a) Signed order-flow imbalance burst (VPIN-style rolling imbalance).
        signed_flow = float(aggressive_buy_qty - aggressive_sell_qty)
        flow_denom = float(max(aggressive_buy_qty + aggressive_sell_qty, trade_qty, 1))
        flow_imb = _clip(signed_flow / flow_denom, -1.0, 1.0)
        a_flow = self.config.flow_alpha
        self._flow_imb_ewma = (1.0 - a_flow) * self._flow_imb_ewma + a_flow * flow_imb
        # Use instantaneous burst too so first toxic sweep is not missed.
        flow_toxicity = _clip(max(abs(self._flow_imb_ewma), abs(flow_imb) * 0.85), 0.0, 1.0)

        # (b) Sweep intensity: aggressive traded qty relative to available top depth baseline.
        depth = float(max(0, bid_qty) + max(0, ask_qty))
        if depth > 0:
            b = self.config.baseline_alpha
            self._depth_baseline = depth if self._depth_baseline is None else max(1.0, (1.0 - b) * self._depth_baseline + b * depth)
        if trade_qty > 0:
            b = self.config.baseline_alpha
            self._trade_qty_baseline = (
                float(trade_qty)
                if self._trade_qty_baseline is None
                else max(1.0, (1.0 - b) * self._trade_qty_baseline + b * float(trade_qty))
            )
        depth_base = self._depth_baseline if self._depth_baseline is not None else max(depth, 1.0)
        trade_base = self._trade_qty_baseline if self._trade_qty_baseline is not None else max(float(trade_qty), 1.0)
        sweep_ratio = float(trade_qty) / max(depth_base, 1.0)
        burst_ratio = float(trade_qty) / max(trade_base, 1.0)
        # One-sided sweep is more toxic than balanced turnover.
        one_sided = abs(signed_flow) / max(float(trade_qty), 1.0) if trade_qty > 0 else 0.0
        sweep_signal = 0.5 * sweep_ratio + 0.3 * max(0.0, burst_ratio - 1.0) + 0.4 * sweep_ratio * one_sided
        sweep_signal = _clip(sweep_signal, 0.0, 2.0) / 2.0
        a_sweep = self.config.sweep_alpha
        self._sweep_ewma = (1.0 - a_sweep) * self._sweep_ewma + a_sweep * sweep_signal
        sweep_intensity = _clip(max(self._sweep_ewma, sweep_signal * 0.9), 0.0, 1.0)
        depth_depletion = _clip(max(0.0, 1.0 - (depth / max(depth_base, 1.0))), 0.0, 1.0)
        self._depth_depletion_ewma = (1.0 - a_sweep) * self._depth_depletion_ewma + a_sweep * depth_depletion
        depth_depletion = _clip(max(self._depth_depletion_ewma, depth_depletion), 0.0, 1.0)

        # (c) Cancellation-to-trade ratio spike.
        ct_ratio = float(cancellations) / float(max(1, trade_count))
        a_c = self.config.cancel_alpha
        delta = ct_ratio - self._cancel_ratio_ewma
        self._cancel_ratio_ewma = (1.0 - a_c) * self._cancel_ratio_ewma + a_c * ct_ratio
        self._cancel_ratio_var_ewma = max(0.0, (1.0 - a_c) * self._cancel_ratio_var_ewma + a_c * (delta * delta))
        std = math.sqrt(self._cancel_ratio_var_ewma)
        z = delta / max(std, self.config.eps)
        # Normalize positive spikes only; calm/normal churn stays near 0.
        cancel_spike = _clip(max(0.0, z) / 4.0, 0.0, 1.0)
        # Also react to absolute extreme ratios (scale-free fallback).
        abs_ratio_signal = _clip(ct_ratio / 8.0, 0.0, 1.0)
        cancel_trade_ratio_spike = _clip(0.5 * cancel_spike + 0.5 * abs_ratio_signal, 0.0, 1.0)

        # (d) Post-fill adverse markout (uses only current/past mids).
        adverse_markout = self._update_markouts(timestamp=timestamp, mid_price_ticks=mid)
        adverse_component = _clip(max(0.0, adverse_markout), 0.0, 1.0)

        toxicity = (
            0.22 * flow_toxicity
            + 0.22 * sweep_intensity
            + 0.10 * cancel_trade_ratio_spike
            + 0.30 * adverse_component
            + 0.16 * shock
        )
        # Nonlinear boost when multiple independent toxicity channels agree.
        confluence = flow_toxicity * (0.5 * adverse_component + 0.35 * sweep_intensity + 0.15 * cancel_trade_ratio_spike)
        toxicity = _clip(toxicity + 0.30 * confluence + 0.10 * depth_depletion * flow_toxicity, 0.0, 1.0)
        # Fast path: strong one-sided sweep is treated as toxic immediately.
        if sweep_intensity > 0.55 and flow_toxicity > 0.65:
            toxicity = max(toxicity, _clip(0.65 + 0.35 * sweep_intensity * flow_toxicity, 0.0, 1.0))

        regime: ToxicityRegime
        if toxicity >= self.config.toxic_threshold or (adverse_component > 0.15 and flow_toxicity > 0.45) or (sweep_intensity > 0.60 and flow_toxicity > 0.60):
            regime = "TOXIC_FLOW"
        elif toxicity >= self.config.volatile_threshold or shock >= 0.35:
            regime = "VOLATILE"
        else:
            regime = "CALM"

        # Dynamic adverse-selection premium in ticks (used by quoter/risk layer).
        premium = max(0.0, toxicity * 4.0 + adverse_component * 3.0 + sweep_intensity * 2.0 + depth_depletion * 1.5)
        widen = max(0.0, premium)

        snap = ToxicitySnapshot(
            timestamp=int(timestamp),
            toxicity_score=_safe(toxicity, 0.0),
            regime=regime,
            flow_toxicity=_safe(flow_toxicity, 0.0),
            sweep_intensity=_safe(sweep_intensity, 0.0),
            cancel_trade_ratio_spike=_safe(cancel_trade_ratio_spike, 0.0),
            adverse_markout=_safe(adverse_component, 0.0),
            adverse_selection_premium_ticks=_safe(premium, 0.0),
            recommended_half_spread_widen_ticks=_safe(widen, 0.0),
            return_shock_z=_safe(_clip(_safe(return_shock_z, 0.0), -20.0, 20.0), 0.0),
            realized_spread_ewma_ticks=_safe(self._realized_spread_ewma, 0.0),
            fill_realized_spread_ewma_ticks=_safe(self._fill_realized_spread_ewma, 0.0),
            markout_ewma_ticks=_safe(self._markout_ewma_ticks, 0.0),
            depth_depletion=_safe(depth_depletion, 0.0),
        )
        self._last = snap
        return snap
